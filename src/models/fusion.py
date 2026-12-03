from __future__ import annotations

import torch
import torch.nn as nn


class ForecastFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.gate[2].weight)
        nn.init.constant_(self.gate[2].bias, 2.2)

    def forward(
        self,
        time_feat: torch.Tensor,
        freq_feat: torch.Tensor,
        time_forecast: torch.Tensor,
        freq_forecast: torch.Tensor,
    ) -> torch.Tensor:
        feats = torch.cat([time_feat, freq_feat], dim=-1)
        gate = self.gate(feats)
        return gate * time_forecast + (1.0 - gate) * freq_forecast
