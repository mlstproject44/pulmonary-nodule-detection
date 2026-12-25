from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # per-sample mask: shape (B, 1, 1, 1, 1) so it broadcasts over the whole volume
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * mask / keep_prob


def _gn(num_channels: int, num_groups: int = 8) -> nn.GroupNorm:
    g = num_groups
    while g > 1 and num_channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, num_channels)


class PreActBasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        num_groups: int = 8,
        drop_path_prob: float = 0.0,
    ) -> None:
        super().__init__()

        self.bn1   = _gn(in_channels, num_groups)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False,
        )
        self.bn2   = _gn(out_channels, num_groups)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, 3,
            padding=1, bias=False,
        )

        self.downsample: Optional[nn.Module] = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Conv3d(
                in_channels, out_channels, 1,
                stride=stride, bias=False,
            )

        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x if self.downsample is None else self.downsample(x)

        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(self.bn2(out)))
        out = self.drop_path(out)

        return out + shortcut


class ResNet3D(nn.Module):
    def __init__(
        self,
        block: type,
        layers: List[int],
        in_channels: int = 1,
        base_channels: int = 32,
        num_groups: int = 8,
        dropout: float = 0.3,
        drop_path_max: float = 0.0,
    ) -> None:
        super().__init__()

        self._cur_channels = base_channels
        self._num_groups   = num_groups

        total_blocks = sum(layers)
        self._drop_path_rates = [
            drop_path_max * i / max(total_blocks - 1, 1) for i in range(total_blocks)
        ]
        self._block_idx = 0

        self.conv1 = nn.Conv3d(
            in_channels, base_channels, 7,
            stride=2, padding=3, bias=False,
        )
        self.bn1     = _gn(base_channels, num_groups)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(block, base_channels,     layers[0], stride=1)
        self.layer2 = self._make_layer(block, base_channels * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, base_channels * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, base_channels * 8, layers[3], stride=2)

        self.final_bn   = _gn(base_channels * 8 * block.expansion, num_groups)
        self.final_relu = nn.ReLU(inplace=True)

        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc      = nn.Linear(base_channels * 8 * block.expansion, 1, bias=True)

        self._init_weights()

    def _make_layer(
        self,
        block: type,
        out_channels: int,
        n_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        layers = []
        for i in range(n_blocks):
            layers.append(block(
                self._cur_channels, out_channels,
                stride         = stride if i == 0 else 1,
                num_groups     = self._num_groups,
                drop_path_prob = self._drop_path_rates[self._block_idx],
            ))
            self._block_idx += 1
            self._cur_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.final_relu(self.final_bn(x))

        x = self.avgpool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x).squeeze(1)


def resnet18_3d(**kwargs) -> ResNet3D:
    return ResNet3D(PreActBasicBlock, [2, 2, 2, 2], **kwargs)
