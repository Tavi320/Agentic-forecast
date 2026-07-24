"""STGCN forecaster based on the IJCAI-18 reference architecture."""

import torch
from torch import nn


def _scaled_laplacian(adjacency: torch.Tensor) -> torch.Tensor:
    """Construct the scaled normalized Laplacian from the reference code."""
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square [N,N] matrix")

    weights = adjacency.detach().to(dtype=torch.float32)
    degree = weights.sum(dim=1)
    laplacian = -weights.clone()
    laplacian.diagonal().copy_(degree)

    inverse_sqrt_degree = torch.zeros_like(degree)
    positive = degree > 0
    inverse_sqrt_degree[positive] = degree[positive].rsqrt()
    laplacian = inverse_sqrt_degree[:, None] * laplacian * inverse_sqrt_degree[None, :]

    eigenvalues = torch.linalg.eigvals(laplacian)
    lambda_max = eigenvalues.real.max()
    if not torch.isfinite(lambda_max) or lambda_max.abs() < torch.finfo(weights.dtype).eps:
        lambda_max = torch.ones((), dtype=weights.dtype, device=weights.device)
    identity = torch.eye(weights.shape[0], dtype=weights.dtype, device=weights.device)
    return 2.0 * laplacian / lambda_max - identity


def _chebyshev_supports(adjacency: torch.Tensor, order: int) -> torch.Tensor:
    """Return ``[T_0, ..., T_(K-1)]`` for Chebyshev graph convolution."""
    if order < 1:
        raise ValueError("spatial kernel size must be at least 1")

    scaled_laplacian = _scaled_laplacian(adjacency)
    identity = torch.eye(
        scaled_laplacian.shape[0],
        dtype=scaled_laplacian.dtype,
        device=scaled_laplacian.device,
    )
    supports = [identity]
    if order > 1:
        supports.append(scaled_laplacian)
    for _ in range(2, order):
        supports.append(2.0 * scaled_laplacian.matmul(supports[-1]) - supports[-2])
    return torch.stack(supports)


class _ChannelAlign(nn.Module):
    """Apply the reference residual channel alignment rule."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.projection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels > out_channels
            else None
        )
        if self.projection is not None:
            nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            return self.projection(x)
        if self.in_channels < self.out_channels:
            padding = x.new_zeros(
                x.shape[0], self.out_channels - self.in_channels, x.shape[2], x.shape[3]
            )
            return torch.cat((x, padding), dim=1)
        return x


class TemporalConvLayer(nn.Module):
    """Valid temporal convolution with the reference GLU/residual formulation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        activation: str = "glu",
    ):
        super().__init__()
        if activation not in {"glu", "linear", "relu", "sigmoid"}:
            raise ValueError(f"unsupported temporal activation: {activation!r}")
        self.kernel_size = kernel_size
        self.out_channels = out_channels
        self.activation = activation
        conv_channels = 2 * out_channels if activation == "glu" else out_channels
        self.conv = nn.Conv2d(
            in_channels,
            conv_channels,
            kernel_size=(kernel_size, 1),
            bias=True,
        )
        self.residual = _ChannelAlign(in_channels, out_channels)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] < self.kernel_size:
            raise ValueError(
                f"temporal length {x.shape[2]} is smaller than kernel size {self.kernel_size}"
            )
        residual = self.residual(x)[:, :, self.kernel_size - 1 :, :]
        convolved = self.conv(x)
        if self.activation == "glu":
            candidate, gate = torch.split(convolved, self.out_channels, dim=1)
            return (candidate + residual) * torch.sigmoid(gate)
        if self.activation == "linear":
            return convolved
        if self.activation == "sigmoid":
            return torch.sigmoid(convolved)
        return torch.relu(convolved + residual)


class ChebyshevGraphConv(nn.Module):
    """Spectral graph convolution over the Chebyshev support basis."""

    def __init__(self, in_channels: int, out_channels: int, order: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(order * in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.residual = _ChannelAlign(in_channels, out_channels)
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        # x is [B,C,T,N]; concatenate T_k(L_tilde) @ x across every input channel.
        propagated = torch.einsum("kij,bctj->bctik", supports, x)
        features = propagated.permute(0, 2, 3, 1, 4).reshape(
            x.shape[0], x.shape[2], x.shape[3], -1
        )
        graph_convolved = torch.matmul(features, self.weight) + self.bias
        graph_convolved = graph_convolved.permute(0, 3, 1, 2)
        return torch.relu(graph_convolved + self.residual(x))


class STConvBlock(nn.Module):
    """Temporal GLU -> Chebyshev graph convolution -> temporal GLU."""

    def __init__(
        self,
        in_channels: int,
        temporal_channels: int,
        out_channels: int,
        spatial_kernel_size: int,
        temporal_kernel_size: int,
        num_nodes: int,
        dropout: float,
    ):
        super().__init__()
        self.temporal_in = TemporalConvLayer(
            in_channels, temporal_channels, temporal_kernel_size, activation="glu"
        )
        self.spatial = ChebyshevGraphConv(
            temporal_channels, temporal_channels, spatial_kernel_size
        )
        self.temporal_out = TemporalConvLayer(
            temporal_channels, out_channels, temporal_kernel_size, activation="glu"
        )
        self.normalization = nn.LayerNorm((num_nodes, out_channels), eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        hidden = self.temporal_in(x)
        hidden = self.spatial(hidden, supports)
        hidden = self.temporal_out(hidden)
        hidden = hidden.permute(0, 2, 3, 1)
        hidden = self.normalization(hidden).permute(0, 3, 1, 2)
        return self.dropout(hidden)


class STGCNForecaster(nn.Module):
    """Forecast with the fixed ``[B,L,N,F] -> [B,H,N]`` contract."""

    def __init__(
        self,
        lookback: int,
        num_features: int,
        horizon: int,
        adjacency: torch.Tensor,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.1,
        **_: object,
    ):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be at least 1")

        self.horizon = horizon
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("cheb_supports", _chebyshev_supports(adjacency, kernel_size))
        num_nodes = adjacency.shape[0]
        temporal_reduction = 2 * (kernel_size - 1)
        remaining_steps = lookback
        blocks = []
        channel_configurations = (
            (num_features, hidden_channels, hidden_channels * 2),
            (hidden_channels * 2, hidden_channels, hidden_channels * 4),
        )
        for in_channels, temporal_channels, out_channels in channel_configurations:
            if remaining_steps - temporal_reduction <= 1:
                break
            blocks.append(
                STConvBlock(
                    in_channels,
                    temporal_channels,
                    out_channels,
                    spatial_kernel_size=kernel_size,
                    temporal_kernel_size=kernel_size,
                    num_nodes=num_nodes,
                    dropout=dropout,
                )
            )
            remaining_steps -= temporal_reduction
        if not blocks:
            raise ValueError(
                "lookback is too short for an STGCN block with this kernel_size"
            )

        self.blocks = nn.ModuleList(blocks)
        output_channels = channel_configurations[len(blocks) - 1][2]
        self.output_temporal = TemporalConvLayer(
            output_channels, output_channels, remaining_steps, activation="glu"
        )
        self.output_normalization = nn.LayerNorm((num_nodes, output_channels), eps=1e-6)
        self.output_gate = TemporalConvLayer(
            output_channels, output_channels, kernel_size=1, activation="sigmoid"
        )
        # The reference final layer is a 1x1 convolution with node-specific bias.
        self.head = nn.Conv2d(output_channels, horizon, kernel_size=1, bias=False)
        self.node_bias = nn.Parameter(torch.zeros(1, horizon, 1, num_nodes))
        nn.init.xavier_uniform_(self.head.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.permute(0, 3, 1, 2)
        for block in self.blocks:
            hidden = block(hidden, self.cheb_supports)
        hidden = self.output_temporal(hidden)
        hidden = hidden.permute(0, 2, 3, 1)
        hidden = self.output_normalization(hidden).permute(0, 3, 1, 2)
        hidden = self.output_gate(hidden)
        forecast = self.head(hidden) + self.node_bias
        return forecast.squeeze(2)
