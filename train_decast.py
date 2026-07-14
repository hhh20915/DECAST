"""Train the base DECAST model described in the Space Weather manuscript.

This script intentionally contains only the foundational training path:
CODE final GIM anomalies, F10.7-scaled climatology, the full DECAST model,
raw-TECU weighted MSE, EMA model selection on 2017-2018, and checkpoint saving.
It does not include baselines, ablations, test-set reporting, or figure scripts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

try:
    from .data import LAT_GRID, TRAIN_YEARS, VAL_YEARS, VTECNormalizer, build_train_val_loaders
    from .decast_model import DECAST, DECASTConfig
except ImportError:
    from data import LAT_GRID, TRAIN_YEARS, VAL_YEARS, VTECNormalizer, build_train_val_loaders
    from decast_model import DECAST, DECASTConfig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the manuscript DECAST base model.")
    parser.add_argument("--ionex-root", required=True, help="Root directory containing yearly CODE IONEX folders.")
    parser.add_argument("--omni-csv", required=True, help="OMNI CSV with datetime, Dst, Kp, BzIMF, F107, vsw, Nsw.")
    parser.add_argument("--output-dir", default="paper2/code/runs/decast", help="Directory for checkpoints and metrics.")
    parser.add_argument("--device", default=None, help="cpu, cuda, mps, or omit for automatic selection.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-years", type=int, nargs="*", default=TRAIN_YEARS)
    parser.add_argument("--val-years", type=int, nargs="*", default=VAL_YEARS)
    return parser.parse_args()


def _choose_device(requested: str | None) -> torch.device:
    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if requested == "mps" and not torch.backends.mps.is_available():
            return torch.device("cpu")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class EMAModel:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for key, value in model.state_dict().items():
            shadow = self.shadow[key]
            if shadow.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(value.detach().to(shadow.dtype), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {key: value.clone() for key, value in self.shadow.items()}

    def swap_into(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        return backup

    @staticmethod
    def restore(model: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        model.load_state_dict(backup)


def _normalizer_lat_stds(normalizer: VTECNormalizer, reference: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(normalizer.lat_stds, device=reference.device, dtype=reference.dtype)


def _dst_loss_weights(dst: torch.Tensor) -> torch.Tensor:
    weights = torch.ones_like(dst, dtype=torch.float32)
    weights = torch.where((dst < -30.0) & (dst >= -50.0), torch.full_like(weights, 1.2), weights)
    weights = torch.where((dst < -50.0) & (dst >= -100.0), torch.full_like(weights, 1.5), weights)
    weights = torch.where(dst < -100.0, torch.full_like(weights, 1.8), weights)
    return weights


def _lat_loss_weights(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = np.where(np.abs(LAT_GRID) < 20.0, 1.3, 1.0).astype(np.float32)
    return torch.as_tensor(weights, device=device, dtype=dtype).view(1, 1, -1, 1)


def raw_space_weighted_mse(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    dst: torch.Tensor,
    normalizer: VTECNormalizer,
) -> torch.Tensor:
    std = _normalizer_lat_stds(normalizer, pred_norm)
    err_raw = (pred_norm.float() - target_norm.float()) * std
    loss = err_raw.pow(2) / std.mean().pow(2).clamp_min(1e-12)
    dst_weight = _dst_loss_weights(dst.to(device=pred_norm.device, dtype=pred_norm.dtype)).view(-1, 1, 1, 1)
    lat_weight = _lat_loss_weights(pred_norm.device, pred_norm.dtype)
    return (loss * dst_weight * lat_weight).mean()


def prediction_to_raw(pred_norm: torch.Tensor, batch: dict, normalizer: VTECNormalizer) -> torch.Tensor:
    pred_anom = normalizer.inverse_transform_torch(pred_norm.float())
    climatology = batch["target_climatology"].to(device=pred_anom.device, dtype=pred_anom.dtype)
    return pred_anom + climatology


@torch.no_grad()
def evaluate_rmse(model: DECAST, loader, device: torch.device, normalizer: VTECNormalizer, use_amp: bool) -> dict:
    model.eval()
    sum_sq = 0.0
    sum_abs = 0.0
    sum_pred = 0.0
    sum_target = 0.0
    sum_pred_sq = 0.0
    sum_target_sq = 0.0
    sum_cross = 0.0
    n = 0

    for batch in loader:
        batch = _to_device(batch, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred_norm = model(batch)
        pred_raw = prediction_to_raw(pred_norm, batch, normalizer)
        target_raw = batch["target_raw"].to(device=device, dtype=pred_raw.dtype)
        err = pred_raw - target_raw
        sum_sq += float(err.pow(2).sum().item())
        sum_abs += float(err.abs().sum().item())
        n += int(err.numel())
        pred_flat = pred_raw.detach().float()
        target_flat = target_raw.detach().float()
        sum_pred += float(pred_flat.sum().item())
        sum_target += float(target_flat.sum().item())
        sum_pred_sq += float(pred_flat.pow(2).sum().item())
        sum_target_sq += float(target_flat.pow(2).sum().item())
        sum_cross += float((pred_flat * target_flat).sum().item())

    if n == 0:
        raise RuntimeError("Validation loader produced no batches.")

    cov = sum_cross - (sum_pred * sum_target / n)
    var_pred = sum_pred_sq - (sum_pred * sum_pred / n)
    var_target = sum_target_sq - (sum_target * sum_target / n)
    denom = np.sqrt(max(var_pred, 0.0) * max(var_target, 0.0))
    corr = float(cov / denom) if denom > 0.0 else float("nan")
    return {
        "rmse": float(np.sqrt(sum_sq / n)),
        "mae": float(sum_abs / n),
        "corr": corr,
    }


def _save_checkpoint(
    path: Path,
    model_state: dict[str, torch.Tensor],
    model_config: DECASTConfig,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict,
    train_loader,
    weights_source: str,
) -> None:
    train_ds = train_loader.dataset
    torch.save(
        {
            "model": model_state,
            "model_config": asdict(model_config),
            "train_args": vars(args),
            "epoch": epoch,
            "val_metrics": metrics,
            "normalizer": train_ds.get_normalizer().state_dict(),
            "climatology": train_ds.get_climatology(),
            "climatology_f107_ref": train_ds.get_climatology_f107_ref(),
            "weights_source": weights_source,
        },
        path,
    )


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _choose_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    model_config = DECASTConfig()
    train_loader, val_loader = build_train_val_loaders(
        args.ionex_root,
        args.omni_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_years=args.train_years,
        val_years=args.val_years,
        history_len=model_config.history_len,
        pred_steps=model_config.pred_steps,
    )
    if len(train_loader) == 0:
        raise RuntimeError("Training DataLoader is empty.")
    if len(val_loader) == 0:
        raise RuntimeError("Validation DataLoader is empty.")

    train_ds = train_loader.dataset
    normalizer = train_ds.get_normalizer()
    model = DECAST(model_config).to(device)
    param_count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(
        json.dumps(
            {
                "device": str(device),
                "amp": use_amp,
                "train_samples": len(train_loader.dataset),
                "val_samples": len(val_loader.dataset),
                "trainable_parameters": param_count,
                "climatology_f107_ref": train_ds.get_climatology_f107_ref(),
            },
            indent=2,
        )
    )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = _make_grad_scaler(device, enabled=use_amp)
    warmup_scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: min(1.0, (step + 1) / max(args.warmup_steps, 1)),
    )
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs - 1, 1), eta_min=args.lr * 0.01)
    ema = EMAModel(model, args.ema_decay)

    best_rmse = float("inf")
    final_metrics: dict | None = None
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred_norm = model(batch)
                if pred_norm.shape != batch["target"].shape:
                    raise RuntimeError(f"Prediction shape {tuple(pred_norm.shape)} != target {tuple(batch['target'].shape)}")
                loss = raw_space_weighted_mse(pred_norm, batch["target"], batch["Dst"], normalizer)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if global_step < args.warmup_steps:
                warmup_scheduler.step()
            ema.update(model)
            global_step += 1
            losses.append(float(loss.detach().item()))

        if not losses:
            raise RuntimeError("No training batches were processed.")
        if global_step >= args.warmup_steps:
            cosine_scheduler.step()

        backup = ema.swap_into(model)
        try:
            final_metrics = evaluate_rmse(model, val_loader, device, normalizer, use_amp)
        finally:
            EMAModel.restore(model, backup)

        train_loss = float(np.mean(losses))
        val_rmse = float(final_metrics["rmse"])
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "epochs": args.epochs,
                    "train_loss": train_loss,
                    "val_rmse": val_rmse,
                    "val_mae": final_metrics["mae"],
                    "val_corr": final_metrics["corr"],
                    "lr": optimizer.param_groups[0]["lr"],
                },
                indent=2,
            )
        )

        if np.isfinite(val_rmse) and val_rmse < best_rmse:
            best_rmse = val_rmse
            _save_checkpoint(
                output_dir / "best_model.pt",
                ema.state_dict(),
                model_config,
                args,
                epoch,
                final_metrics,
                train_loader,
                weights_source="ema",
            )

    if final_metrics is None:
        raise RuntimeError("Training ended before validation was run.")

    _save_checkpoint(
        output_dir / "final_model.pt",
        ema.state_dict(),
        model_config,
        args,
        args.epochs - 1,
        final_metrics,
        train_loader,
        weights_source="ema",
    )
    with (output_dir / "validation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable({"best_val_rmse": best_rmse, "final_val_metrics": final_metrics}), f, indent=2)


if __name__ == "__main__":
    main()
