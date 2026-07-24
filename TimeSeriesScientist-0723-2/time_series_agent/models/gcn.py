"""Two-layer first-order GCN forecaster.

The adjacency buffer is expected to be the Kipf-Welling support matrix
``D^-1/2 (A + I) D^-1/2``.  The executor creates that support before model
construction, so normalizing it again here would change the graph operator.
"""

import torch
from torch import nn


class GraphConvolution(nn.Module):
    """Kipf-Welling graph convolution: ``support @ (features @ weights)``."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use the Glorot initializer from the reference implementation."""
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        transformed = x.matmul(self.weight)
        if adjacency.layout == torch.sparse_coo:
            # Match the reference implementation's sparse support multiplication
            # while keeping this forecaster's batched input contract.
            nodes, batch_size, channels = (
                transformed.shape[1],
                transformed.shape[0],
                transformed.shape[2],
            )
            flattened = transformed.permute(1, 0, 2).reshape(nodes, -1)
            convolved = torch.sparse.mm(adjacency, flattened)
            return convolved.reshape(nodes, batch_size, channels).permute(1, 0, 2)
        return torch.einsum("ij,bjf->bif", adjacency, transformed)


class GCNForecaster(nn.Module):
    """Forecast with the fixed ``[B,L,N,F] -> [B,H,N]`` contract."""

    def __init__(
        self,
        lookback: int,
        num_features: int,
        horizon: int,
        adjacency: torch.Tensor,
        hidden_channels: int = 32,
        dropout: float = 0.1,
        **_: object,
    ):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("adjacency", adjacency)
        input_channels = lookback * num_features
        self.gcn1 = GraphConvolution(input_channels, hidden_channels)
        self.gcn2 = GraphConvolution(hidden_channels, horizon)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, lookback, nodes, features = x.shape
        node_features = x.permute(0, 2, 1, 3).reshape(
            batch_size, nodes, lookback * features
        )
        hidden = torch.relu(self.gcn1(self.dropout(node_features), self.adjacency))
        forecast = self.gcn2(self.dropout(hidden), self.adjacency)
        return forecast.permute(0, 2, 1)
