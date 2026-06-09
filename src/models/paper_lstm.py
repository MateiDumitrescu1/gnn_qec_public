"""Paper-style two-layer LSTM decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PaperLSTMDecoder(nn.Module):
    def __init__(
        self,
        n_step_features: int,
        n_final_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if n_step_features <= 0:
            raise ValueError("n_step_features must be positive")
        if n_final_features <= 0:
            raise ValueError("n_final_features must be positive")
        self.n_step_features = n_step_features
        self.n_final_features = n_final_features
        self.lstm1 = nn.LSTM(input_size=n_step_features, hidden_size=hidden_dim, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.main_head = nn.Sequential(
            nn.Linear(hidden_dim + n_final_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_final: torch.Tensor,
        seq_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.shape[-1] < self.n_step_features:
            x_seq = F.pad(x_seq, (0, self.n_step_features - x_seq.shape[-1]))
        if x_final.shape[-1] < self.n_final_features:
            x_final = F.pad(x_final, (0, self.n_final_features - x_final.shape[-1]))
        x_seq = x_seq[..., : self.n_step_features].float()
        x_final = x_final[..., : self.n_final_features].float()
        out1, _ = self.lstm1(x_seq)
        out2, _ = self.lstm2(out1)
        if seq_len is None:
            h = out2[:, -1, :]
        else:
            idx = seq_len.to(out2.device).long().clamp(min=1, max=out2.shape[1]) - 1
            batch_idx = torch.arange(out2.shape[0], device=out2.device)
            h = out2[batch_idx, idx, :]
        h = self.dropout(torch.relu(h))
        aux_logit = self.aux_head(h).squeeze(-1)
        main_input = torch.cat([h, x_final], dim=-1)
        main_logit = self.main_head(main_input).squeeze(-1)
        return main_logit, aux_logit


def paper_lstm_loss(
    main_logit: torch.Tensor,
    aux_logit: torch.Tensor,
    y: torch.Tensor,
    aux_weight: float = 0.5,
) -> torch.Tensor:
    y = y.float()
    main_loss = F.binary_cross_entropy_with_logits(main_logit, y)
    aux_loss = F.binary_cross_entropy_with_logits(aux_logit, y)
    return main_loss + aux_weight * aux_loss
