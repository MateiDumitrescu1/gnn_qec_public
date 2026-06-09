"""Simple detector-vector MLP baseline."""

from __future__ import annotations

import torch
import torch.nn as nn


class DetectorMLP(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, detectors: torch.Tensor) -> torch.Tensor:
        return self.net(detectors.float()).squeeze(-1)
