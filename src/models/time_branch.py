from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from .mamba_block import MambaEncoder


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.kernel_size - 1
        front = pad // 2
        back = pad - front
        x_pad = torch.cat(
            [x[:, :1].repeat(1, front, 1), x, x[:, -1:].repeat(1, back, 1)], dim=1
        )
        return self.avg(x_pad.transpose(1, 2)).transpose(1, 2)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class TimeBranch(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        *,
        kernel_size: int,
        dropout: float,
        head_dropout: float,
        encoder: str,
        make_channel_mixer: Callable[[float], nn.Module | None],
        mamba_layers: int,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        official_mamba: type[nn.Module] | None,
    ):
        super().__init__()
        self.encoder_kind = encoder
        self.decomp = SeriesDecomp(kernel_size)
        self.lin_seasonal = nn.Linear(seq_len, pred_len)
        self.lin_trend = nn.Linear(seq_len, pred_len)
        self.embed = nn.Linear(2, d_model)
        self.series_embed = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.channel_mixer = make_channel_mixer(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, pred_len),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if encoder == "mamba":
            self.encoder = MambaEncoder(
                d_model=d_model,
                n_layers=mamba_layers,
                d_state=mamba_d_state,
                d_conv=mamba_d_conv,
                expand=mamba_expand,
                official_mamba=official_mamba,
            )
        elif encoder == "mlp":
            self.encoder = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
        else:
            raise ValueError(f"Unknown time encoder: {encoder!r}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, channels = x.shape
        seasonal, trend = self.decomp(x)
        y_lin = self.lin_seasonal(seasonal.transpose(1, 2)) + self.lin_trend(
            trend.transpose(1, 2)
        )

        feats = torch.stack([seasonal, trend], dim=-1)
        feats = feats.permute(0, 2, 1, 3).reshape(batch * channels, length, 2)
        h = self.dropout(self.embed(feats))
        if self.encoder_kind == "mamba":
            summary = self.encoder(h)[:, -1, :]
        else:
            summary = (h + self.encoder(h)).mean(dim=1)

        feat = summary.reshape(batch, channels, -1)
        feat = feat + self.series_embed(x.transpose(1, 2))
        if self.channel_mixer is not None:
            feat = self.channel_mixer(feat)
        return feat, self.head(feat) + y_lin
