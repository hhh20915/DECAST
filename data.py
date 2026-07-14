"""Minimal data pipeline for the DECAST manuscript code.

The pipeline reads CODE IONEX global ionospheric maps and OMNI drivers, builds
the F10.7-scaled climatology, and returns anomaly targets for the model.
"""

from __future__ import annotations

import datetime as dt
import gzip
import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger(__name__)

H_LAT = 71
W_LON = 73
MAPS_PER_DAY = 12
MAP_STEP_HOURS = 2
LAT_GRID = np.linspace(-87.5, 87.5, H_LAT).astype(np.float32)
LON_GRID = np.linspace(-180.0, 180.0, W_LON).astype(np.float32)

TRAIN_YEARS = list(range(2003, 2017))
VAL_YEARS = [2017, 2018]
TEST_YEARS = list(range(2019, 2025))

OMNI_NORM = {
    "Dst": 200.0,
    "Kp": 9.0,
    "BzIMF": 20.0,
    "F107": 300.0,
    "vsw": 800.0,
    "Nsw": 20.0,
}

OMNI_DEFAULTS = {
    "Dst": -20.0,
    "Kp": 2.0,
    "BzIMF": 0.0,
    "F107": 100.0,
    "vsw": 400.0,
    "Nsw": 5.0,
}
OMNI_SHORT_GAP_HOURS = 6

HELD_OUT_TRAIN_STORMS = [
    ("Halloween 2003", "2003-10-28", "2003-11-05"),
    ("November 2004", "2004-11-07", "2004-11-13"),
    ("St. Patrick 2015", "2015-03-16", "2015-03-23"),
]


class VTECNormalizer:
    """Latitude-row standardization for anomaly maps."""

    def __init__(self):
        self.lat_means: np.ndarray | None = None
        self.lat_stds: np.ndarray | None = None

    def fit(self, maps: np.ndarray) -> "VTECNormalizer":
        self.lat_means = maps.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.lat_stds = (maps.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
        return self

    def transform(self, maps: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return ((maps - self.lat_means) / self.lat_stds).astype(np.float32)

    def inverse_transform_torch(self, maps: torch.Tensor) -> torch.Tensor:
        self._check_fitted()
        mean = torch.as_tensor(self.lat_means, device=maps.device, dtype=maps.dtype)
        std = torch.as_tensor(self.lat_stds, device=maps.device, dtype=maps.dtype)
        return maps * std + mean

    def state_dict(self) -> dict:
        self._check_fitted()
        return {"lat_means": self.lat_means, "lat_stds": self.lat_stds}

    @classmethod
    def from_state_dict(cls, state: dict) -> "VTECNormalizer":
        normalizer = cls()
        normalizer.lat_means = np.asarray(state["lat_means"], dtype=np.float32)
        normalizer.lat_stds = np.asarray(state["lat_stds"], dtype=np.float32)
        return normalizer

    def _check_fitted(self) -> None:
        if self.lat_means is None or self.lat_stds is None:
            raise ValueError("VTECNormalizer is not fitted")


def _decompress_if_needed(path: Path) -> Path:
    if path.suffix == ".gz":
        out = path.with_suffix("")
        if not out.exists():
            with gzip.open(path, "rb") as src, out.open("wb") as dst:
                dst.write(src.read())
        return out
    if path.suffix == ".Z":
        out = path.with_suffix("")
        if not out.exists():
            _decompress_z(path, out)
        return out
    return path


def _decompress_z(z_path: Path, out_path: Path) -> None:
    data = z_path.read_bytes()
    if len(data) < 3 or data[0] != 0x1F or data[1] != 0x9D:
        raise ValueError(f"Not a valid .Z file: {z_path}")

    max_bits = data[2] & 0x1F
    if max_bits < 9 or max_bits > 16:
        raise ValueError(f"Invalid .Z max_bits={max_bits}")

    table = {i: bytes([i]) for i in range(256)}
    next_code = 257
    n_bits = 9
    bit_buffer = 0
    bits_in_buffer = 0
    pos = 3
    previous = None
    out = bytearray()

    while pos < len(data):
        while bits_in_buffer < n_bits and pos < len(data):
            bit_buffer |= data[pos] << bits_in_buffer
            bits_in_buffer += 8
            pos += 1
        if bits_in_buffer < n_bits:
            break
        code = bit_buffer & ((1 << n_bits) - 1)
        bit_buffer >>= n_bits
        bits_in_buffer -= n_bits

        if code == 256:
            table = {i: bytes([i]) for i in range(256)}
            next_code = 257
            n_bits = 9
            previous = None
            continue
        if code in table:
            entry = table[code]
        elif code == next_code and previous is not None:
            entry = previous + previous[:1]
        else:
            break
        out.extend(entry)
        if previous is not None and next_code < (1 << max_bits):
            table[next_code] = previous + entry[:1]
            next_code += 1
            if next_code > (1 << n_bits) and n_bits < max_bits:
                n_bits += 1
        previous = entry

    out_path.write_bytes(out)


def parse_ionex(path: str | Path, scale: float = 0.1) -> dict:
    """Parse one IONEX TEC file into VTEC maps in TECU."""

    real_path = _decompress_if_needed(Path(path))
    lines = real_path.read_text(errors="replace").splitlines()
    maps: list[list[list[float]]] = []
    epochs: list[str] = []
    lat_grid = None
    lon_grid = None

    i = 0
    while i < len(lines):
        line = lines[i]
        if "LAT1 / LAT2 / DLAT" in line:
            parts = line.split()
            lat1, lat2, dlat = float(parts[0]), float(parts[1]), float(parts[2])
            n_lat = int(round(abs(lat2 - lat1) / abs(dlat))) + 1
            lat_grid = np.linspace(lat1, lat2, n_lat).astype(np.float32)
        elif "LON1 / LON2 / DLON" in line:
            parts = line.split()
            lon1, lon2, dlon = float(parts[0]), float(parts[1]), float(parts[2])
            n_lon = int(round(abs(lon2 - lon1) / abs(dlon))) + 1
            lon_grid = np.linspace(lon1, lon2, n_lon).astype(np.float32)
        elif "START OF TEC MAP" in line:
            band_rows, epoch, end_i = _parse_one_tec_map(lines, i)
            if band_rows:
                maps.append(band_rows)
                epochs.append(epoch or "")
            i = end_i
        i += 1

    if lat_grid is None:
        lat_grid = LAT_GRID
    if lon_grid is None:
        lon_grid = LON_GRID
    if not maps:
        return {"vtec": np.empty((0, len(lat_grid), len(lon_grid)), dtype=np.float32), "epochs": []}

    vtec_list = []
    for rows in maps:
        arr = np.full((len(lat_grid), len(lon_grid)), np.nan, dtype=np.float32)
        for row_idx, row in enumerate(rows[: len(lat_grid)]):
            n_copy = min(len(row), len(lon_grid))
            arr[row_idx, :n_copy] = row[:n_copy]
        arr[arr >= 9999] = np.nan
        vtec_list.append((arr * scale).astype(np.float32))
    return {"vtec": np.stack(vtec_list), "epochs": epochs, "lat_grid": lat_grid, "lon_grid": lon_grid}


def _parse_one_tec_map(lines: list[str], start_i: int) -> tuple[list[list[float]], str | None, int]:
    rows: list[list[float]] = []
    epoch = None
    i = start_i + 1
    while i < len(lines):
        line = lines[i]
        if "END OF TEC MAP" in line:
            return rows, epoch, i
        if "EPOCH OF CURRENT MAP" in line:
            epoch = " ".join(line.split()[:6])
        elif "LAT/LON1/LON2/DLON/H" in line:
            row_values: list[float] = []
            i += 1
            while i < len(lines):
                data_line = lines[i]
                if (
                    "LAT/LON" in data_line
                    or "END OF TEC MAP" in data_line
                    or "START OF" in data_line
                    or "EPOCH OF" in data_line
                ):
                    i -= 1
                    break
                row_values.extend(float(value) for value in data_line.split())
                i += 1
            rows.append(row_values)
        i += 1
    return rows, epoch, i


def _parse_epoch(epoch: str | None) -> pd.Timestamp | None:
    if not epoch:
        return None
    parts = epoch.split()
    if len(parts) < 6:
        return None
    try:
        year, month, day, hour, minute, second = [int(float(value)) for value in parts[:6]]
        return pd.Timestamp(year=year, month=month, day=day) + pd.Timedelta(
            hours=hour, minutes=minute, seconds=second
        )
    except Exception:
        return None


def _storm_windows(buffer_days: int = 3) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    windows = []
    for _, start, end in HELD_OUT_TRAIN_STORMS:
        windows.append(
            (
                pd.Timestamp(start) - pd.Timedelta(days=buffer_days),
                pd.Timestamp(f"{end} 23:00:00") + pd.Timedelta(days=buffer_days),
            )
        )
    return windows


def _outside_windows(ts: pd.Timestamp, windows: Iterable[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    return all(ts < start or ts > end for start, end in windows)


def _climatology_for_timestamps(climatology: np.ndarray, timestamps: list[pd.Timestamp]) -> np.ndarray:
    months = np.asarray([ts.month for ts in timestamps], dtype=np.int64) - 1
    epoch_idx = np.asarray([ts.hour // MAP_STEP_HOURS for ts in timestamps], dtype=np.int64)
    return np.asarray(climatology, dtype=np.float32)[months, epoch_idx]


class IonexOmniDataset(Dataset):
    """CODE IONEX plus OMNI driver dataset for DECAST."""

    def __init__(
        self,
        ionex_root: str | Path,
        omni_csv: str | Path,
        years: list[int],
        split: str,
        normalizer: VTECNormalizer | None = None,
        climatology: np.ndarray | None = None,
        climatology_f107_ref: float | None = None,
        history_len: int = 12,
        pred_steps: int = 12,
        step_hours: int = 2,
        stride_hours: int = 2,
        product: str = "codg",
    ):
        self.ionex_root = Path(ionex_root)
        self.omni_csv = Path(omni_csv)
        self.years = list(years)
        self.split = split
        self.history_len = history_len
        self.pred_steps = pred_steps
        self.step_hours = step_hours
        self.stride_hours = stride_hours
        self.product = product.lower()

        self.omni_raw = pd.read_csv(self.omni_csv, parse_dates=["datetime"]).set_index("datetime").sort_index()
        missing_columns = sorted(set(OMNI_DEFAULTS) - set(self.omni_raw.columns))
        if missing_columns:
            raise ValueError(f"OMNI CSV is missing required columns: {', '.join(missing_columns)}")

        # This global view supports causal F10.7 rolling statistics. Forward
        # filling preserves causality at every timestamp; sample-specific
        # interpolation is performed on data truncated at initialization.
        self.omni_df = self.omni_raw.replace([np.inf, -np.inf], np.nan).ffill()
        self.omni_df = self.omni_df.fillna(OMNI_DEFAULTS)
        self.f107_smooth = self.omni_df["F107"].rolling("81D", min_periods=1).mean()

        self.vtec_series, self.vtec_datetimes = self._load_vtec_series()
        if len(self.vtec_series) == 0:
            raise RuntimeError(f"No IONEX maps loaded for years={self.years} under {self.ionex_root}")
        self.time_to_idx = {ts: idx for idx, ts in enumerate(self.vtec_datetimes)}

        if split == "train":
            self.stats_mask = self._build_stats_mask()
            self.climatology = self._build_climatology(self.stats_mask)
            self.climatology_f107_ref = self._compute_train_f107_ref()
            anomaly_series = self._model_input_series()
            self.normalizer = normalizer or VTECNormalizer().fit(anomaly_series[self.stats_mask])
        else:
            if normalizer is None or climatology is None or climatology_f107_ref is None:
                raise ValueError("Validation/test datasets require train normalizer, climatology, and F10.7 reference")
            self.normalizer = normalizer
            self.climatology = np.asarray(climatology, dtype=np.float32)
            self.climatology_f107_ref = float(climatology_f107_ref)

        self.vtec_normed = self.normalizer.transform(self._model_input_series())
        self.indices = self._build_sample_indices()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        start_idx = self.indices[idx]
        hist_times, target_times = self._sample_times(self.vtec_datetimes[start_idx])
        hist_idx = [self.time_to_idx[ts] for ts in hist_times]
        target_idx = [self.time_to_idx[ts] for ts in target_times]
        hist_end = hist_times[-1]

        history = self.vtec_normed[hist_idx][:, None]
        target_raw = self.vtec_series[target_idx]
        target_climatology = self._climatology_at(target_times, f107_time=hist_end)
        target_anomaly = target_raw - target_climatology
        target = self.normalizer.transform(target_anomaly)

        omni_hist = self._omni_available_through(hist_times, hist_end, lookback_days=3).loc[hist_times]
        dst_seq = omni_hist["Dst"].to_numpy(dtype=np.float32)
        kp_seq = omni_hist["Kp"].to_numpy(dtype=np.float32)
        bz_seq = omni_hist["BzIMF"].to_numpy(dtype=np.float32)
        geo_seq = np.stack(
            [
                dst_seq / OMNI_NORM["Dst"],
                kp_seq / OMNI_NORM["Kp"],
                bz_seq / OMNI_NORM["BzIMF"],
            ],
            axis=-1,
        )

        omni_now = omni_hist.loc[hist_end]
        f107 = float(omni_now["F107"])
        vsw = float(omni_now["vsw"])
        density = float(omni_now["Nsw"])
        solar_feats = np.asarray(
            [
                f107 / OMNI_NORM["F107"],
                vsw / OMNI_NORM["vsw"],
                density / OMNI_NORM["Nsw"],
                np.sin(2 * np.pi * hist_end.hour / 24.0),
                np.cos(2 * np.pi * hist_end.hour / 24.0),
                np.sin(2 * np.pi * hist_end.dayofyear / 365.0),
                np.cos(2 * np.pi * hist_end.dayofyear / 365.0),
            ],
            dtype=np.float32,
        )

        return {
            "vtec_maps": torch.from_numpy(history.astype(np.float32)),
            "target": torch.from_numpy(target.astype(np.float32)),
            "target_raw": torch.from_numpy(target_raw.astype(np.float32)),
            "target_climatology": torch.from_numpy(target_climatology.astype(np.float32)),
            "geo_seq": torch.from_numpy(geo_seq.astype(np.float32)),
            "solar_feats": torch.from_numpy(solar_feats),
            "Dst": torch.tensor([float(dst_seq[-1])], dtype=torch.float32),
            "history_months": torch.tensor([ts.month for ts in hist_times], dtype=torch.long),
            "history_hours": torch.tensor([ts.hour for ts in hist_times], dtype=torch.long),
            "target_months": torch.tensor([ts.month for ts in target_times], dtype=torch.long),
            "target_hours": torch.tensor([ts.hour for ts in target_times], dtype=torch.long),
        }

    def get_normalizer(self) -> VTECNormalizer:
        return self.normalizer

    def get_climatology(self) -> np.ndarray:
        return self.climatology

    def get_climatology_f107_ref(self) -> float:
        return float(self.climatology_f107_ref)

    def _omni_available_through(
        self,
        required_times: list[pd.Timestamp],
        available_through: pd.Timestamp,
        lookback_days: int,
    ) -> pd.DataFrame:
        """Fill OMNI values without accessing epochs after forecast initialization."""

        required_index = pd.DatetimeIndex(required_times)
        if len(required_index) == 0:
            raise ValueError("required_times must not be empty")
        if required_index.max() > available_through:
            raise ValueError("OMNI requests may not extend beyond the forecast initialization epoch")

        start = min(required_index.min(), available_through - pd.Timedelta(days=lookback_days))
        frame = self.omni_raw.loc[start:available_through].copy()
        frame = frame.reindex(frame.index.union(required_index).union(pd.DatetimeIndex([available_through]))).sort_index()
        frame = frame.replace([np.inf, -np.inf], np.nan)
        frame = frame.interpolate(
            method="time",
            limit=OMNI_SHORT_GAP_HOURS,
            limit_area="inside",
        )
        # Both directions remain causal because the frame has already been
        # truncated at available_through.
        frame = frame.ffill().bfill().fillna(OMNI_DEFAULTS)
        return frame

    def _f107a_at_initialization(self, initialization: pd.Timestamp) -> float:
        frame = self._omni_available_through([initialization], initialization, lookback_days=82)
        smooth = frame["F107"].rolling("81D", min_periods=1).mean()
        value = float(smooth.loc[initialization])
        return value if np.isfinite(value) else float(self.climatology_f107_ref)

    def _load_vtec_series(self) -> tuple[np.ndarray, list[pd.Timestamp]]:
        maps = []
        timestamps = []
        for year in self.years:
            year_dir = self.ionex_root / str(year)
            if not year_dir.exists():
                LOGGER.warning("IONEX year directory not found: %s", year_dir)
                continue
            yy = str(year)[2:]
            for path in self._glob_product_files(year_dir, self.product, yy):
                try:
                    parsed = parse_ionex(path)
                except Exception as exc:
                    LOGGER.warning("Failed to parse %s: %s", path, exc)
                    continue
                day_timestamps = [_parse_epoch(epoch) for epoch in parsed["epochs"]]
                if len(day_timestamps) != parsed["vtec"].shape[0] or any(ts is None for ts in day_timestamps):
                    doy = int(path.name[4:7])
                    base = pd.Timestamp(dt.date(year, 1, 1) + dt.timedelta(days=doy - 1))
                    day_timestamps = [base + pd.Timedelta(hours=h) for h in range(parsed["vtec"].shape[0])]
                for vtec_map, ts in zip(parsed["vtec"], day_timestamps):
                    if ts is not None:
                        maps.append(vtec_map)
                        timestamps.append(ts)
        if not maps:
            return np.empty((0, H_LAT, W_LON), dtype=np.float32), []
        order = np.argsort(timestamps)
        sorted_times = [timestamps[i] for i in order]
        sorted_maps = [maps[i] for i in order]
        dedup_times = []
        dedup_maps = []
        for ts, vtec_map in zip(sorted_times, sorted_maps):
            if not dedup_times or ts != dedup_times[-1]:
                dedup_times.append(ts)
                dedup_maps.append(vtec_map)
        return np.stack(dedup_maps).astype(np.float32), dedup_times

    @staticmethod
    def _glob_product_files(year_dir: Path, product: str, yy: str) -> list[Path]:
        patterns = [f"{product}*0.{yy}i", f"{product}*0.{yy}i.gz", f"{product}*0.{yy}i.Z"]
        files = {}
        for pattern in patterns:
            for path in year_dir.glob(pattern):
                files[path.name] = path
        return [files[name] for name in sorted(files)]

    def _build_stats_mask(self) -> np.ndarray:
        windows = _storm_windows(buffer_days=3)
        return np.asarray([_outside_windows(ts, windows) for ts in self.vtec_datetimes], dtype=bool)

    def _build_climatology(self, mask: np.ndarray) -> np.ndarray:
        series = self.vtec_series[mask]
        timestamps = [ts for ts, keep in zip(self.vtec_datetimes, mask) if keep]
        climatology = np.zeros((12, MAPS_PER_DAY, H_LAT, W_LON), dtype=np.float64)
        counts = np.zeros((12, MAPS_PER_DAY), dtype=np.int32)
        for vtec_map, ts in zip(series, timestamps):
            month = ts.month - 1
            epoch_idx = ts.hour // MAP_STEP_HOURS
            climatology[month, epoch_idx] += vtec_map
            counts[month, epoch_idx] += 1

        global_mean = series.mean(axis=0)
        monthly_mean = np.repeat(global_mean[None], 12, axis=0)
        for month in range(12):
            month_mask = np.asarray([ts.month == month + 1 for ts in timestamps], dtype=bool)
            if month_mask.any():
                monthly_mean[month] = series[month_mask].mean(axis=0)
        for month in range(12):
            for epoch_idx in range(MAPS_PER_DAY):
                if counts[month, epoch_idx] > 0:
                    climatology[month, epoch_idx] /= counts[month, epoch_idx]
                else:
                    climatology[month, epoch_idx] = monthly_mean[month]
        return climatology.astype(np.float32)

    def _sample_times(self, start: pd.Timestamp) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
        history = [start + pd.Timedelta(hours=k * self.step_hours) for k in range(self.history_len)]
        target = [
            start + pd.Timedelta(hours=(self.history_len + k) * self.step_hours)
            for k in range(self.pred_steps)
        ]
        return history, target

    def _build_sample_indices(self) -> list[int]:
        indices = []
        omni_index = self.omni_raw.index
        train_windows = _storm_windows(buffer_days=3)
        for i, hist_start in enumerate(self.vtec_datetimes):
            if hist_start.hour % self.stride_hours != 0:
                continue
            hist_times, target_times = self._sample_times(hist_start)
            if not all(ts in self.time_to_idx for ts in hist_times + target_times):
                continue
            if not all(ts in omni_index for ts in hist_times):
                continue
            if self.split == "train" and not all(_outside_windows(ts, train_windows) for ts in hist_times + target_times):
                continue
            indices.append(i)
        return indices

    def _f107a_at(self, times: list[pd.Timestamp]) -> np.ndarray:
        requested = pd.DatetimeIndex(times)
        index = self.f107_smooth.index.union(requested).sort_values()
        f107 = self.f107_smooth.reindex(index).ffill().fillna(OMNI_DEFAULTS["F107"])
        return f107.reindex(requested).to_numpy(dtype=np.float32)

    def _compute_train_f107_ref(self) -> float:
        ref = float(np.nanmean(self._f107a_at(self.vtec_datetimes)))
        return ref if np.isfinite(ref) and ref > 1.0 else 100.0

    def _solar_scale(self, times: list[pd.Timestamp], f107_time: pd.Timestamp | None = None) -> np.ndarray:
        if f107_time is None:
            f107a = self._f107a_at(times)
        else:
            f107a = np.repeat(self._f107a_at_initialization(f107_time), len(times))
        f107a = np.nan_to_num(f107a, nan=float(self.climatology_f107_ref))
        ratio = f107a / float(self.climatology_f107_ref)
        return np.clip(ratio, 0.4, 2.5).astype(np.float32)

    def _climatology_at(self, times: list[pd.Timestamp], f107_time: pd.Timestamp | None = None) -> np.ndarray:
        base = _climatology_for_timestamps(self.climatology, times)
        scale = self._solar_scale(times, f107_time=f107_time)
        return (base * scale[:, None, None]).astype(np.float32)

    def _model_input_series(self) -> np.ndarray:
        return (self.vtec_series - self._climatology_at(self.vtec_datetimes)).astype(np.float32)


def build_train_val_loaders(
    ionex_root: str | Path,
    omni_csv: str | Path,
    batch_size: int = 16,
    num_workers: int = 0,
    train_years: list[int] | None = None,
    val_years: list[int] | None = None,
    history_len: int = 12,
    pred_steps: int = 12,
    step_hours: int = 2,
    stride_hours: int = 2,
) -> tuple[DataLoader, DataLoader]:
    train_ds = IonexOmniDataset(
        ionex_root,
        omni_csv,
        years=train_years or TRAIN_YEARS,
        split="train",
        history_len=history_len,
        pred_steps=pred_steps,
        step_hours=step_hours,
        stride_hours=stride_hours,
    )
    val_ds = IonexOmniDataset(
        ionex_root,
        omni_csv,
        years=val_years or VAL_YEARS,
        split="val",
        normalizer=train_ds.get_normalizer(),
        climatology=train_ds.get_climatology(),
        climatology_f107_ref=train_ds.get_climatology_f107_ref(),
        history_len=history_len,
        pred_steps=pred_steps,
        step_hours=step_hours,
        stride_hours=stride_hours,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    return train_loader, val_loader
