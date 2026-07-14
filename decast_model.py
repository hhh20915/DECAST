"""Core DECAST model used in the Space Weather manuscript.

This file keeps only the full model described in the paper:
F10.7-scaled climatology is handled by the dataset/training code, and this
network predicts the normalized anomaly field. No baseline or ablation switches
are included here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DECASTConfig:
    d_model: int = 256
    n_heads: int = 8
    n_enc_layers: int = 4
    n_dec_layers: int = 2
    patch_size: int = 4
    history_len: int = 12
    pred_steps: int = 12
    height: int = 71
    width: int = 73
    dropout: float = 0.15
    drop_path: float = 0.2


def _hours_or_zeros(
    hours: torch.Tensor | None,
    batch_size: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if hours is None:
        return torch.zeros(batch_size, steps, device=device, dtype=dtype)
    hours = hours.to(device=device, dtype=dtype)
    if hours.ndim == 1:
        hours = hours.unsqueeze(0).expand(batch_size, -1)
    if hours.shape != (batch_size, steps):
        raise ValueError(f"hour metadata shape {tuple(hours.shape)} does not match {(batch_size, steps)}")
    return hours


def _cyclic_features(
    values: torch.Tensor | None,
    period: float,
    batch_size: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
    offset: float = 0.0,
) -> torch.Tensor:
    if values is None:
        return torch.zeros(batch_size, steps, 2, device=device, dtype=dtype)
    values = values.to(device=device, dtype=dtype)
    if values.ndim == 1:
        values = values.unsqueeze(0).expand(batch_size, -1)
    if values.shape != (batch_size, steps):
        raise ValueError(f"cyclic metadata shape {tuple(values.shape)} does not match {(batch_size, steps)}")
    phase = 2.0 * math.pi * (values + offset) / period
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def _local_solar_time_features(
    hours: torch.Tensor | None,
    lon_degrees: torch.Tensor,
    batch_size: int,
    steps: int,
    height: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    utc_hour = _hours_or_zeros(hours, batch_size, steps, device, dtype)
    lon_hour_offset = lon_degrees.to(device=device, dtype=dtype).view(1, 1, 1, -1) / 15.0
    local_time = torch.remainder(utc_hour.view(batch_size, steps, 1, 1) + lon_hour_offset, 24.0)
    phase = 2.0 * math.pi * local_time / 24.0
    features = torch.stack([torch.sin(phase), torch.cos(phase)], dim=2)
    return features.expand(-1, -1, -1, height, -1)


def _pool_to_patches(
    features: torch.Tensor,
    n_h: int,
    n_w: int,
    patch_size: int,
    pad_h_top: int,
    pad_h_bot: int,
    pad_w: int,
) -> torch.Tensor:
    batch_size, steps, channels, _, _ = features.shape
    x = features.reshape(batch_size * steps, channels, features.shape[-2], features.shape[-1])
    if pad_h_top > 0 or pad_h_bot > 0:
        x = F.pad(x, (0, 0, pad_h_top, pad_h_bot), mode="constant", value=0)
    if pad_w > 0:
        left = pad_w // 2
        right = pad_w - left
        x = F.pad(x, (left, right, 0, 0), mode="circular")
    x = F.avg_pool2d(x, kernel_size=patch_size, stride=patch_size)
    x = x[:, :, :n_h, :n_w]
    return x.flatten(2).transpose(1, 2).reshape(batch_size, steps, n_h * n_w, channels)


class CircularLonConv2d(nn.Module):
    """2-D convolution with circular longitude padding and zero latitude padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0, bias: bool = True):
        super().__init__()
        self.pad_h = padding
        self.pad_w = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_h > 0:
            x = F.pad(x, (0, 0, self.pad_h, self.pad_h))
        if self.pad_w > 0:
            x = F.pad(x, (self.pad_w, self.pad_w, 0, 0), mode="circular")
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            CircularLonConv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            CircularLonConv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0):
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, *([1] * (x.ndim - 2)), device=x.device, dtype=x.dtype)
        keep = keep > self.probability
        return x * keep / (1.0 - self.probability)


class StormAdaptiveLayerNorm(nn.Module):
    """LayerNorm with driver-conditioned scale, shift, and residual gate."""

    def __init__(self, d_model: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.modulator = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3 * d_model),
        )
        last = self.modulator[-1]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            bias = torch.zeros(3 * d_model)
            bias[2 * d_model:] = 4.0
            last.bias.copy_(bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta, gate = self.modulator(cond.to(device=x.device, dtype=x.dtype)).chunk(3, dim=-1)
        gamma = 0.1 * torch.tanh(gamma)
        beta = 0.1 * torch.tanh(beta)
        gate = torch.sigmoid(gate)
        return self.norm(x) * (1.0 + gamma) + beta, gate


class DriverConditionBuilder(nn.Module):
    """Build token-wise conditions for adaptive normalization."""

    def __init__(self, d_model: int, pred_steps: int):
        super().__init__()
        self.pred_steps = pred_steps
        self.encoder_mlp = nn.Sequential(nn.Linear(16, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.decoder_mlp = nn.Sequential(nn.Linear(16, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def encoder(self, batch: dict, local_time_patches: torch.Tensor, n_patches: int) -> torch.Tensor:
        geo = batch["geo_seq"]
        batch_size, steps, _ = geo.shape
        device, dtype = geo.device, geo.dtype
        solar = batch["solar_feats"].to(device=device, dtype=dtype)[:, None, :].expand(batch_size, steps, -1)
        month = _cyclic_features(batch.get("history_months"), 12.0, batch_size, steps, device, dtype, offset=-1.0)
        lead = torch.zeros(batch_size, steps, 2, device=device, dtype=dtype)
        global_cond = torch.cat([geo, solar, month, lead], dim=-1).unsqueeze(2).expand(-1, -1, n_patches, -1)
        cond = torch.cat([global_cond, local_time_patches.to(device=device, dtype=dtype)], dim=-1)
        return self.encoder_mlp(cond)

    def decoder(self, batch: dict, local_time_patches: torch.Tensor, n_patches: int) -> torch.Tensor:
        geo_hist = batch["geo_seq"]
        batch_size = geo_hist.shape[0]
        steps = self.pred_steps
        device, dtype = geo_hist.device, geo_hist.dtype
        geo = geo_hist[:, -1, :].unsqueeze(1).expand(batch_size, steps, -1)
        solar = batch["solar_feats"].to(device=device, dtype=dtype)[:, None, :].expand(batch_size, steps, -1)
        month = _cyclic_features(batch.get("target_months"), 12.0, batch_size, steps, device, dtype, offset=-1.0)
        lead_values = torch.arange(1, steps + 1, device=device, dtype=dtype).view(1, steps).expand(batch_size, -1)
        lead = _cyclic_features(lead_values, float(max(steps, 1)), batch_size, steps, device, dtype)
        global_cond = torch.cat([geo, solar, month, lead], dim=-1).unsqueeze(2).expand(-1, -1, n_patches, -1)
        cond = torch.cat([global_cond, local_time_patches.to(device=device, dtype=dtype)], dim=-1)
        return self.decoder_mlp(cond)


class SpatialPatchEncoder(nn.Module):
    def __init__(self, config: DECASTConfig):
        super().__init__()
        self.d_model = config.d_model
        self.patch_size = config.patch_size
        self.height = config.height
        self.width = config.width
        pad_h_total = (config.patch_size - config.height % config.patch_size) % config.patch_size
        pad_w_total = (config.patch_size - config.width % config.patch_size) % config.patch_size
        self.pad_h_top = pad_h_total // 2
        self.pad_h_bot = pad_h_total - self.pad_h_top
        self.pad_w = pad_w_total
        self.n_h = (config.height + pad_h_total) // config.patch_size
        self.n_w = (config.width + pad_w_total) // config.patch_size
        self.n_patches = self.n_h * self.n_w

        lat_norm = torch.linspace(-1.0, 1.0, config.height).view(1, 1, config.height, 1).expand(
            1, 1, config.height, config.width
        )
        lon_norm = torch.linspace(-1.0, 1.0, config.width).view(1, 1, 1, config.width).expand(
            1, 1, config.height, config.width
        )
        coords = torch.cat([lat_norm, torch.sin(torch.pi * lat_norm), lon_norm, torch.sin(torch.pi * lon_norm)], dim=1)
        self.register_buffer("coords", coords)
        self.register_buffer("lon_degrees", torch.linspace(-180.0, 180.0, config.width))

        self.patch_embed = nn.Sequential(
            CircularLonConv2d(7, config.d_model // 2, 3, padding=1, bias=False),
            nn.GroupNorm(8, config.d_model // 2),
            nn.GELU(),
            nn.Conv2d(config.d_model // 2, config.d_model, kernel_size=config.patch_size, stride=config.patch_size, bias=False),
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.spatial_pos = nn.Parameter(torch.zeros(1, self.n_patches, config.d_model))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)

    def local_time_features(
        self,
        hours: torch.Tensor | None,
        batch_size: int,
        steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return _local_solar_time_features(hours, self.lon_degrees, batch_size, steps, self.height, device, dtype)

    def local_time_patch_features(
        self,
        hours: torch.Tensor | None,
        batch_size: int,
        steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        features = self.local_time_features(hours, batch_size, steps, device, dtype)
        return _pool_to_patches(
            features,
            self.n_h,
            self.n_w,
            self.patch_size,
            self.pad_h_top,
            self.pad_h_bot,
            self.pad_w,
        )

    def forward(self, x: torch.Tensor, history_hours: torch.Tensor | None) -> torch.Tensor:
        batch_size, steps, channels, height, width = x.shape
        x = x.reshape(batch_size * steps, channels, height, width)
        coords = self.coords.expand(batch_size * steps, -1, -1, -1)
        local_time = self.local_time_features(history_hours, batch_size, steps, x.device, x.dtype)
        local_time = local_time.reshape(batch_size * steps, 2, height, width)
        x = torch.cat([x, coords, local_time], dim=1)

        if self.pad_h_top > 0 or self.pad_h_bot > 0:
            x = F.pad(x, (0, 0, self.pad_h_top, self.pad_h_bot), mode="constant", value=0)
        if self.pad_w > 0:
            left = self.pad_w // 2
            right = self.pad_w - left
            x = F.pad(x, (left, right, 0, 0), mode="circular")

        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x) + self.spatial_pos
        return x.reshape(batch_size, steps, self.n_patches, self.d_model)


class DriverFiLM(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.geo_film = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model))
        self.solar_film = nn.Sequential(nn.Linear(7, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.geo_film[-1].weight)
        nn.init.zeros_(self.geo_film[-1].bias)
        nn.init.zeros_(self.solar_film[-1].weight)
        nn.init.zeros_(self.solar_film[-1].bias)

    def forward(self, patch_tokens: torch.Tensor, geo_seq: torch.Tensor, solar_feats: torch.Tensor) -> torch.Tensor:
        gamma_g, beta_g = self.geo_film(geo_seq).chunk(2, dim=-1)
        gamma_s, beta_s = self.solar_film(solar_feats).chunk(2, dim=-1)
        gamma_g = torch.tanh(gamma_g).unsqueeze(2)
        beta_g = beta_g.unsqueeze(2)
        gamma_s = torch.tanh(gamma_s)[:, None, None, :]
        beta_s = beta_s[:, None, None, :]
        return patch_tokens * (1.0 + gamma_g + gamma_s) + beta_g + beta_s


class FactorizedSTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, drop_path: float):
        super().__init__()
        self.norm_s = StormAdaptiveLayerNorm(d_model, d_model)
        self.attn_s = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_s = DropPath(drop_path)
        self.norm_t = StormAdaptiveLayerNorm(d_model, d_model)
        self.attn_t = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_t = DropPath(drop_path)
        self.norm_ff = StormAdaptiveLayerNorm(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop_ff = DropPath(drop_path)

    def forward(self, x: torch.Tensor, temporal_pos: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        batch_size, steps, n_patches, d_model = x.shape
        x_norm, gate = self.norm_s(x, cond)
        x_attn = x_norm.reshape(batch_size * steps, n_patches, d_model)
        x_attn, _ = self.attn_s(x_attn, x_attn, x_attn)
        x = x + gate * self.drop_s(x_attn.reshape(batch_size, steps, n_patches, d_model))

        x_norm, gate = self.norm_t(x, cond)
        x_attn = (x_norm + temporal_pos).permute(0, 2, 1, 3).reshape(batch_size * n_patches, steps, d_model)
        x_attn, _ = self.attn_t(x_attn, x_attn, x_attn)
        x = x + gate * self.drop_t(x_attn.reshape(batch_size, n_patches, steps, d_model).permute(0, 2, 1, 3))

        x_norm, gate = self.norm_ff(x, cond)
        return x + gate * self.drop_ff(self.ffn(x_norm))


class FactorizedSTEncoder(nn.Module):
    def __init__(self, config: DECASTConfig):
        super().__init__()
        rates = [config.drop_path * i / max(config.n_enc_layers - 1, 1) for i in range(config.n_enc_layers)]
        self.blocks = nn.ModuleList(
            [FactorizedSTBlock(config.d_model, config.n_heads, config.dropout, rate) for rate in rates]
        )
        max_steps = max(config.history_len, config.pred_steps) + 8
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_steps, 1, config.d_model))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        temporal_pos = self.temporal_pos[:, : x.shape[1], :, :]
        for block in self.blocks:
            x = block(x, temporal_pos, cond)
        return self.norm(x)


class HorizonDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_query = StormAdaptiveLayerNorm(d_model, d_model)
        self.norm_memory = StormAdaptiveLayerNorm(d_model, d_model)
        self.cross_attn_t = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_s = StormAdaptiveLayerNorm(d_model, d_model)
        self.attn_s = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = StormAdaptiveLayerNorm(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        query_cond: torch.Tensor,
        memory_cond: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, pred_steps, n_patches, d_model = queries.shape
        hist_steps = memory.shape[1]

        q_norm, gate = self.norm_query(queries, query_cond)
        m_norm, _ = self.norm_memory(memory, memory_cond)
        q = q_norm.permute(0, 2, 1, 3).reshape(batch_size * n_patches, pred_steps, d_model)
        m = m_norm.permute(0, 2, 1, 3).reshape(batch_size * n_patches, hist_steps, d_model)
        x, _ = self.cross_attn_t(q, m, m)
        queries = queries + gate * x.reshape(batch_size, n_patches, pred_steps, d_model).permute(0, 2, 1, 3)

        q_norm, gate = self.norm_s(queries, query_cond)
        x = q_norm.reshape(batch_size * pred_steps, n_patches, d_model)
        x, _ = self.attn_s(x, x, x)
        queries = queries + gate * x.reshape(batch_size, pred_steps, n_patches, d_model)

        q_norm, gate = self.norm_ff(queries, query_cond)
        return queries + gate * self.ffn(q_norm)


class HorizonDecoder(nn.Module):
    def __init__(self, config: DECASTConfig, n_patches: int, n_h: int, n_w: int):
        super().__init__()
        self.config = config
        self.n_patches = n_patches
        self.n_h = n_h
        self.n_w = n_w
        pad_h_total = n_h * config.patch_size - config.height
        pad_w_total = n_w * config.patch_size - config.width
        self.pad_h_top = pad_h_total // 2
        self.pad_h_bot = pad_h_total - self.pad_h_top
        self.pad_w = pad_w_total
        self.register_buffer("lon_degrees", torch.linspace(-180.0, 180.0, config.width))

        self.horizon_pos = nn.Parameter(torch.zeros(1, config.pred_steps, 1, config.d_model))
        self.spatial_query = nn.Parameter(torch.zeros(1, 1, n_patches, config.d_model))
        nn.init.trunc_normal_(self.horizon_pos, std=0.02)
        nn.init.trunc_normal_(self.spatial_query, std=0.02)
        self.local_time_query = nn.Linear(2, config.d_model)
        self.blocks = nn.ModuleList(
            [HorizonDecoderBlock(config.d_model, config.n_heads, config.dropout) for _ in range(config.n_dec_layers)]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.patch_proj = nn.Linear(config.d_model, config.patch_size * config.patch_size)
        self.refine = nn.Sequential(ConvBlock(1, 32), CircularLonConv2d(32, 1, 3, padding=1))

    def local_time_patch_features(
        self,
        target_hours: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        features = _local_solar_time_features(
            target_hours,
            self.lon_degrees,
            batch_size,
            self.config.pred_steps,
            self.config.height,
            device,
            dtype,
        )
        return _pool_to_patches(
            features,
            self.n_h,
            self.n_w,
            self.config.patch_size,
            self.pad_h_top,
            self.pad_h_bot,
            self.pad_w,
        )

    def forward(
        self,
        memory: torch.Tensor,
        target_hours: torch.Tensor | None,
        query_cond: torch.Tensor,
        memory_cond: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = memory.shape[0]
        local_time = self.local_time_patch_features(target_hours, batch_size, memory.device, memory.dtype)
        queries = self.horizon_pos + self.spatial_query
        queries = queries.expand(batch_size, -1, -1, -1) + self.local_time_query(local_time)

        for block in self.blocks:
            queries = block(queries, memory, query_cond, memory_cond)
        queries = self.norm(queries)

        patches = self.patch_proj(queries)
        patches = patches.reshape(
            batch_size * self.config.pred_steps,
            self.n_h,
            self.n_w,
            self.config.patch_size,
            self.config.patch_size,
        )
        patches = patches.permute(0, 1, 3, 2, 4).reshape(
            batch_size * self.config.pred_steps,
            1,
            self.n_h * self.config.patch_size,
            self.n_w * self.config.patch_size,
        )
        h_start = (self.n_h * self.config.patch_size - self.config.height) // 2
        w_start = (self.n_w * self.config.patch_size - self.config.width) // 2
        patches = patches[:, :, h_start : h_start + self.config.height, w_start : w_start + self.config.width]
        out = self.refine(patches)
        return out.reshape(batch_size, self.config.pred_steps, self.config.height, self.config.width)


class DECAST(nn.Module):
    """DEcomposed Climatology-Anchored Storm-aware Transformer."""

    def __init__(self, config: DECASTConfig | None = None):
        super().__init__()
        self.config = config or DECASTConfig()
        self.patch_encoder = SpatialPatchEncoder(self.config)
        self.driver_film = DriverFiLM(self.config.d_model)
        self.condition_builder = DriverConditionBuilder(self.config.d_model, self.config.pred_steps)
        self.encoder = FactorizedSTEncoder(self.config)
        self.decoder = HorizonDecoder(
            self.config,
            self.patch_encoder.n_patches,
            self.patch_encoder.n_h,
            self.patch_encoder.n_w,
        )

    def forward(self, batch: dict) -> torch.Tensor:
        patch_tokens = self.patch_encoder(batch["vtec_maps"], batch.get("history_hours"))
        patch_tokens = self.driver_film(patch_tokens, batch["geo_seq"], batch["solar_feats"])
        enc_cond = self.condition_builder.encoder(
            batch,
            self.patch_encoder.local_time_patch_features(
                batch.get("history_hours"),
                batch["vtec_maps"].shape[0],
                batch["vtec_maps"].shape[1],
                batch["vtec_maps"].device,
                batch["vtec_maps"].dtype,
            ),
            self.patch_encoder.n_patches,
        )
        dec_cond = self.condition_builder.decoder(
            batch,
            self.decoder.local_time_patch_features(
                batch.get("target_hours"),
                batch["vtec_maps"].shape[0],
                batch["vtec_maps"].device,
                batch["vtec_maps"].dtype,
            ),
            self.patch_encoder.n_patches,
        )
        memory = self.encoder(patch_tokens, enc_cond)
        return self.decoder(memory, batch.get("target_hours"), dec_cond, enc_cond)
