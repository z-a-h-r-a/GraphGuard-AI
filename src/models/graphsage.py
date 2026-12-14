"""GraphSAGE - the primary GNN model of the project.

GraphSAGE aggregates information from a node's sampled neighborhood
(mean aggregation by default), which makes it the natural choice for
transaction graphs where a node's risk depends on who it transacts with.

Architecture
------------
    input (164 features)
      -> SAGEConv(hidden) + ReLU + Dropout
      -> SAGEConv(hidden) + ReLU + Dropout
      -> Linear(2)

Full-batch training is used (the graph fits in CPU memory); neighborhood
sampling remains available through PyG's ``NeighborLoader`` for larger graphs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    """Two-layer mean-aggregation GraphSAGE with a linear head."""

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
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return the final hidden embeddings (used by the explainability module)."""
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
        return x

    def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index)
            return torch.softmax(logits, dim=-1)
