from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Sequence-to-vector LSTM with a direct multi-horizon, multi-quantile head -> [B, H, Q]."""

    def __init__(self, n_features: int, n_horizons: int, n_quantiles: int,
                 hidden_size: int = 96, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.n_horizons, self.n_quantiles = n_horizons, n_quantiles
        self.lstm = nn.LSTM(
            n_features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_horizons * n_quantiles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = self.drop(out[:, -1])
        return self.head(last).view(-1, self.n_horizons, self.n_quantiles)


def build_model(name: str, n_features: int, n_horizons: int, n_quantiles: int, cfg: dict) -> nn.Module:
    if name == "lstm":
        return LSTMForecaster(n_features, n_horizons, n_quantiles,
                              cfg["hidden_size"], cfg["num_layers"], cfg["dropout"])
    # TODO: "tcn" (dilated causal convs) and "transformer" (encoder + pooled head) plug in here.
    raise ValueError(f"Unknown model '{name}'")
