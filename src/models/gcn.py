"""Graph Convolutional Network (GCN) for transaction-level fraud detection.

Architecture
------------
    input (164 features)
      -> GCNConv(hidden) + ReLU + Dropout
      -> GCNConv(hidden) + ReLU + Dropout
      -> Linear(2)   (illicit / licit logits)

Training uses full-batch message passing over the directed transaction graph
(transductive setting - see docs/methodology.md).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """Two-layer GCN with dropout and a linear classification head."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_classes: int = 2,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)

    def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Softmax probabilities for every node (inference mode)."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index)
            return torch.softmax(logits, dim=-1)
