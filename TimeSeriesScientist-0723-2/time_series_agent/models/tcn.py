"""Standard residual temporal convolutional network forecaster."""

import torch
from torch import nn
from torch.nn.utils import weight_norm


class Chomp1d(nn.Module):
    """Remove right padding so each convolution remains causal."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """The two-convolution residual block used by the reference TCN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=1,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                stride=1,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )
        self.relu = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Match the reference implementation's normal weight initialization."""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TemporalConvNet(nn.Module):
    """Stack exponentially dilated residual temporal blocks."""

    def __init__(
        self,
        num_inputs: int,
        num_channels: list[int],
        kernel_size: int,
        dropout: float,
    ):
        super().__init__()
        layers = []
        for level, out_channels in enumerate(num_channels):
            in_channels = num_inputs if level == 0 else num_channels[level - 1]
            dilation = 2**level
            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TCNForecaster(nn.Module):
    """Forecast with the fixed ``[B,L,N,F] -> [B,H,N]`` contract."""

    def __init__(
        self,
        lookback: int,
        num_features: int,
        horizon: int,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.1,
        **_: object,
    ):
        super().__init__()
        self.horizon = horizon
        self.blocks = TemporalConvNet(
            num_features,
            [hidden_channels, hidden_channels],
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Linear(hidden_channels, horizon)
        self.head.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, nodes, features = x.shape
        temporal = x.permute(0, 2, 3, 1).reshape(
            batch_size * nodes, features, -1
        )
        encoded = self.blocks(temporal)[:, :, -1]
        forecast = self.head(encoded).reshape(batch_size, nodes, self.horizon)
        return forecast.permute(0, 2, 1)
