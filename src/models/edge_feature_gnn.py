"""Edge-feature detector GNN for DEM-informed graphs."""

from __future__ import annotations

import torch
import torch.nn as nn


PROBABILITY_IDX = 7
IS_DEM_EDGE_IDX = 9
IS_BOUNDARY_EDGE_IDX = 11
IS_LOGICAL_BOUNDARY_EDGE_IDX = 12
SUPPORTED_AGGREGATIONS = {"mean", "dem_weighted_mean", "learned_gate"}


class EdgeMessageLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        dropout: float = 0.1,
        aggregation: str = "mean",
    ) -> None:
        super().__init__()
        if aggregation not in SUPPORTED_AGGREGATIONS:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        self.aggregation = aggregation
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_mlp = None
        if aggregation == "learned_gate":
            self.gate_mlp = nn.Sequential(
                nn.Linear(edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.self_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def edge_weights(self, edge_attr: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        edge_attr = edge_attr.to(dtype=dtype)
        if self.aggregation == "mean":
            return torch.ones(edge_attr.shape[0], dtype=dtype, device=edge_attr.device)
        if self.aggregation == "dem_weighted_mean":
            is_dem = edge_attr[:, IS_DEM_EDGE_IDX].clamp(0.0, 1.0)
            is_boundary = edge_attr[:, IS_BOUNDARY_EDGE_IDX].clamp(0.0, 1.0)
            is_logical_boundary = edge_attr[:, IS_LOGICAL_BOUNDARY_EDGE_IDX].clamp(0.0, 1.0)
            probability = edge_attr[:, PROBABILITY_IDX].clamp(min=0.0)
            probability_norm = probability / probability.max().clamp(min=1e-12)
            return 1.0 + is_dem * (0.5 + probability_norm) + 0.5 * is_boundary + 0.5 * is_logical_boundary
        if self.gate_mlp is None:
            raise RuntimeError("learned_gate aggregation requires gate_mlp")
        return torch.sigmoid(self.gate_mlp(edge_attr).squeeze(-1)).to(dtype=dtype)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index
        h_src = h[:, src, :]
        edge = edge_attr.to(dtype=h.dtype).unsqueeze(0).expand(h.shape[0], -1, -1)
        messages = self.msg_mlp(torch.cat([h_src, edge], dim=-1)).to(dtype=h.dtype)
        weights = self.edge_weights(edge_attr.to(device=h.device), dtype=h.dtype)

        agg = torch.zeros_like(h)
        agg.index_add_(1, dst, messages * weights.view(1, -1, 1))
        denom = torch.zeros(h.shape[1], dtype=h.dtype, device=h.device)
        denom.index_add_(0, dst, weights)
        agg = agg / denom.clamp(min=1e-6).view(1, -1, 1)

        out = self.self_lin(h) + agg
        out = self.dropout(torch.relu(out))
        return self.norm(h + out)


class EdgeFeatureGNN(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 6,
        dropout: float = 0.1,
        use_active_pooling: bool = False,
        aggregation: str = "mean",
    ) -> None:
        super().__init__()
        self.use_active_pooling = use_active_pooling
        self.aggregation = aggregation
        self.input = nn.Linear(node_feature_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                EdgeMessageLayer(
                    hidden_dim,
                    edge_feature_dim,
                    dropout=dropout,
                    aggregation=aggregation,
                )
                for _ in range(num_layers)
            ]
        )
        head_input_dim = hidden_dim * 3
        if use_active_pooling:
            head_input_dim = hidden_dim * 7 + 2
        self.head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        detector_bits: torch.Tensor,
        static_node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        final_node_mask: torch.Tensor,
        detector_mask: torch.Tensor,
        boundary_mask: torch.Tensor,
    ) -> torch.Tensor:
        detector_bits = detector_bits.float()
        if detector_bits.ndim != 2:
            raise ValueError("detector_bits must have shape [batch, num_detectors]")

        detector_mask = detector_mask.to(detector_bits.device).bool()
        boundary_mask = boundary_mask.to(detector_bits.device).bool()
        final_node_mask = final_node_mask.to(detector_bits.device).bool()
        num_detectors = int(detector_mask.sum().item())
        if detector_bits.shape[1] != num_detectors:
            raise ValueError(
                f"detector_bits has {detector_bits.shape[1]} columns but graph has "
                f"{num_detectors} detector nodes"
            )

        static = static_node_features.float().to(detector_bits.device)
        bits_all = torch.zeros(
            (detector_bits.shape[0], static.shape[0], 1),
            dtype=detector_bits.dtype,
            device=detector_bits.device,
        )
        bits_all[:, detector_mask, 0] = detector_bits
        static = static.unsqueeze(0).expand(detector_bits.shape[0], -1, -1)
        h = torch.relu(self.input(torch.cat([bits_all, static], dim=-1)))

        edge_index = edge_index.to(detector_bits.device)
        edge_attr = edge_attr.to(detector_bits.device)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        pooled_detectors = h[:, detector_mask, :].mean(dim=1)
        pooled_final = h[:, final_node_mask, :].mean(dim=1) if final_node_mask.any() else pooled_detectors
        pooled_boundary = (
            h[:, boundary_mask, :].mean(dim=1)
            if boundary_mask.any()
            else torch.zeros_like(pooled_detectors)
        )
        readout = [pooled_detectors, pooled_final, pooled_boundary]

        if self.use_active_pooling:
            h_detectors = h[:, detector_mask, :]
            active = detector_bits > 0.5
            readout.extend(self._active_readout(h_detectors, active))

            final_detector_mask = final_node_mask[detector_mask]
            active_final = active & final_detector_mask.unsqueeze(0)
            readout.extend(self._active_readout(h_detectors, active_final))

            num_active = active.sum(dim=1, keepdim=True).to(dtype=h.dtype) / max(num_detectors, 1)
            num_final = int(final_detector_mask.sum().item())
            num_active_final = active_final.sum(dim=1, keepdim=True).to(dtype=h.dtype) / max(num_final, 1)
            readout.extend([num_active, num_active_final])

        return self.head(torch.cat(readout, dim=-1)).squeeze(-1)

    @staticmethod
    def _active_readout(h: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        mask_f = mask.to(dtype=h.dtype).unsqueeze(-1)
        summed = (h * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1)
        mean = summed / counts.clamp(min=1.0)
        mean = torch.where(counts > 0, mean, torch.zeros_like(mean))
        return [mean, summed]
