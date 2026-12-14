"""A small 1D CNN that reads raw I/Q samples."""
import torch
from torch import nn


def block(c_in: int, c_out: int, k: int, pool: bool) -> nn.Sequential:
    layers = [nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class IQNet(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            block(2, 32, 7, pool=False),
            block(32, 64, 5, pool=True),
            block(64, 64, 5, pool=True),
            block(64, 128, 3, pool=True),
            block(128, 128, 3, pool=False),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
