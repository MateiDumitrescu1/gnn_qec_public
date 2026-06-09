"""Plain PyTorch fixed-topology detector GNN."""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleGraphSAGELayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        messages = h[:, src, :]
        agg = torch.zeros_like(h)
        agg.index_add_(1, dst, messages)
        deg = torch.zeros(h.shape[1], dtype=h.dtype, device=h.device)
        deg.index_add_(0, dst, torch.ones(dst.shape[0], dtype=h.dtype, device=h.device))
        agg = agg / deg.clamp(min=1).view(1, -1, 1)
        out = self.lin_self(h) + self.lin_neigh(agg)
        out = self.dropout(torch.relu(out))
        return self.norm(h + out)


class FixedGraphGNN(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(node_feature_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [SimpleGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        detector_bits: torch.Tensor,
        static_node_features: torch.Tensor,
        edge_index: torch.Tensor,
        final_node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        detector_bits = detector_bits.float()
        if detector_bits.ndim == 2:
            detector_bits = detector_bits.unsqueeze(-1)
        static = static_node_features.float().to(detector_bits.device)
        static = static.unsqueeze(0).expand(detector_bits.shape[0], -1, -1)
        h = torch.relu(self.input(torch.cat([detector_bits, static], dim=-1)))
        edge_index = edge_index.to(detector_bits.device)
        for layer in self.layers:
            h = layer(h, edge_index)
        pooled_all = h.mean(dim=1)
        if final_node_mask is None:
            pooled_final = pooled_all
        else:
            mask = final_node_mask.to(detector_bits.device).bool()
            pooled_final = h[:, mask, :].mean(dim=1) if mask.any() else pooled_all
        return self.head(torch.cat([pooled_all, pooled_final], dim=-1)).squeeze(-1)
