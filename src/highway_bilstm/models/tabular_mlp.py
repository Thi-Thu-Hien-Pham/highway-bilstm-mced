"""Stream-B-only dense tabular MLP baseline matching HighwayBiLSTM's tabular pathway."""

from __future__ import annotations

import torch
import torch.nn as nn


class StreamBHighwayMLP(nn.Module):
    """Dense tabular MLP matching Stream B of ``HighwayBiLSTM``.

    Stacks two ``Linear -> BatchNorm1d -> GELU -> Dropout`` blocks followed by
    a linear classification head, serving both as a standalone tabular deep
    learning baseline and as the Stream-B-only ablation without BiLSTM or
    multi-head self-attention.

    Args:
        in_dim: Number of input tabular features (default: 150).
        out_dim: Number of output logits (1 for binary, 13 for TOO).
        hidden_dim: Width of each hidden block (default: 256).
        dropout: Dropout probability in each block (default: 0.15).
    """

    def __init__(
        self,
        in_dim: int = 150,
        out_dim: int = 13,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute classification logits from a flat feature tensor."""
        return self.head(self.net(x))
