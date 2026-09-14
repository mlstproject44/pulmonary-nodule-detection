from __future__ import annotations

from typing import List, Optional, Tuple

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


# ─────────────────────────────────────────────────────────────────────────────
# CBAM: Convolutional Block Attention Module (Woo et al. 2018)
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    """
    Recalibrates channel-wise feature responses.

    Uses both average-pooled and max-pooled descriptors through a shared
    MLP, then combines them with sigmoid gating.  This captures both the
    mean and peak activations in each feature map, giving richer channel
    statistics than average-pooling alone.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        avg_w = self.mlp(self.avg_pool(x))
        max_w = self.mlp(self.max_pool(x))
        att   = self.sigmoid(avg_w + max_w).view(B, C, 1, 1, 1)
        return x * att


class SpatialAttention(nn.Module):
    """
    Recalibrates spatial feature responses.

    Computes channel-wise average and max along the channel axis, then
    processes their concatenation with a 7×7×7 convolution to produce a
    3-D attention map. 
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            2, 1, kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True).values
        att = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * att


class CBAM(nn.Module):
    """
    Full CBAM: channel attention followed by spatial attention.

    Applied after each residual block.  

    Parameters
    ──────────
    channels  : number of input/output channels (unchanged)
    reduction : channel-attention MLP bottleneck ratio (default 16)
    kernel    : spatial-attention conv kernel size (default 7)
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        kernel: int = 7,
    ) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


# ─────────────────────────────────────────────────────────────────────────────
# Pre-activation BasicBlock
# ─────────────────────────────────────────────────────────────────────────────

class PreActBasicBlock(nn.Module):
    """
    Optional CBAM is applied to the residual output before the addition,
    so attention can amplify or suppress features independently of the
    identity shortcut.
    """

    expansion: int = 1


    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        num_groups: int = 8,
        use_cbam: bool = False,
        cbam_reduction: int = 16,
        cbam_kernel: int = 7,
        drop_path_prob: float = 0.0,     # ← new
        ) -> None:
        super().__init__()
    
        # ── main path ────────────────────────────────────────────────────
        self.bn1   = _gn(in_channels,  num_groups)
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
    
        # ── shortcut ─────────────────────────────────────────────────────
        self.downsample: Optional[nn.Module] = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Conv3d(
                in_channels, out_channels, 1,
                stride=stride, bias=False,
            )
    
        # ── optional attention ────────────────────────────────────────────
        self.cbam: Optional[nn.Module] = (
            CBAM(out_channels, cbam_reduction, cbam_kernel)
            if use_cbam else None
        )
    
        # ── stochastic depth on the residual branch ────────────────────────
        self.drop_path = DropPath(drop_path_prob)     # ← new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x if self.downsample is None else self.downsample(x)

        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(self.bn2(out)))

        if self.cbam is not None:
            out = self.cbam(out)

        out = self.drop_path(out)    

        return out + shortcut

# ─────────────────────────────────────────────────────────────────────────────
# ResNet3D
# ─────────────────────────────────────────────────────────────────────────────

class ResNet3D(nn.Module):
    """
    Configurable 3-D ResNet for binary candidate classification.

    Parameters
    ──────────
    block         : residual block class (PreActBasicBlock)
    layers        : list of block counts per stage, e.g. [3,4,6,3] for ResNet-34
    in_channels   : input image channels (1 for CT)
    base_channels : number of channels after the stem (default 64)
    num_groups    : GroupNorm groups (default 8; must divide all channel counts)
    dropout       : dropout probability before the classification head
    use_cbam      : add CBAM attention to every residual block
    cbam_reduction: channel-attention MLP bottleneck ratio
    cbam_kernel   : spatial-attention conv kernel size
    """

    def __init__(
        self,
        block: type,
        layers: List[int],
        in_channels: int = 1,
        base_channels: int = 64,
        num_groups: int = 8,
        dropout: float = 0.4,
        use_cbam: bool = False,
        cbam_reduction: int = 16,
        cbam_kernel: int = 7,
        drop_path_max: float = 0.0,      
    ) -> None:
        super().__init__()

        self._cur_channels = base_channels
        self._num_groups   = num_groups
        self._use_cbam     = use_cbam
        self._cbam_red     = cbam_reduction
        self._cbam_kernel  = cbam_kernel

        # ── linear drop-path schedule across all blocks ─────────────────────
        total_blocks = sum(layers)
        self._drop_path_rates = [
            drop_path_max * i / max(total_blocks - 1, 1) for i in range(total_blocks)
        ]
        self._block_idx = 0   

        # ── Stem ─────────────────────────────────────────────────────────
        self.conv1   = nn.Conv3d(
            in_channels, base_channels, 7,
            stride=2, padding=3, bias=False,
        )
        self.bn1     = _gn(base_channels, num_groups)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        # ── Residual stages ───────────────────────────────────────────────
        self.layer1 = self._make_layer(block, base_channels,     layers[0], stride=1)
        self.layer2 = self._make_layer(block, base_channels * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, base_channels * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, base_channels * 8, layers[3], stride=2)

        # ── Final normalisation (pre-activation tail) ─────────────────────
        self.final_bn   = _gn(base_channels * 8 * block.expansion, num_groups)
        self.final_relu = nn.ReLU(inplace=True)

        # ── Classification head ───────────────────────────────────────────
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc      = nn.Linear(
            base_channels * 8 * block.expansion, 1, bias=True
        )

        self._init_weights()

    # ── layer builder ─────────────────────────────────────────────────────────

    def _make_layer(
        self,
        block: type,
        out_channels: int,
        n_blocks: int,
        stride: int,
        ) -> nn.Sequential:
        layers = []
        layers.append(block(
            self._cur_channels, out_channels,
            stride         = stride,
            num_groups     = self._num_groups,
            use_cbam       = self._use_cbam,
            cbam_reduction = self._cbam_red,
            cbam_kernel    = self._cbam_kernel,
            drop_path_prob = self._drop_path_rates[self._block_idx],   # ← new
        ))
        self._block_idx += 1
        self._cur_channels = out_channels * block.expansion
        for _ in range(1, n_blocks):
            layers.append(block(
                self._cur_channels, out_channels,
                stride         = 1,
                num_groups     = self._num_groups,
                use_cbam       = self._use_cbam,
                cbam_reduction = self._cbam_red,
                cbam_kernel    = self._cbam_kernel,
                drop_path_prob = self._drop_path_rates[self._block_idx],   # ← new
            ))
            self._block_idx += 1
        return nn.Sequential(*layers)

    # ── weight initialisation ─────────────────────────────────────────────────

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

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        x : torch.Tensor  float32  shape (B, 1, 96, 96, 96)

        Returns
        ───────
        torch.Tensor  float32  shape (B,)  — raw logits, no sigmoid.
        Pass to FocalLoss or torch.sigmoid for probabilities.
        """
        # stem
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        # residual stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # final activation before pooling
        x = self.final_relu(self.final_bn(x))

        # classification head
        x = self.avgpool(x).flatten(1)
        x = self.dropout(x)
        x = self.fc(x).squeeze(1)   # (B, 1) → (B,)

        return x

    # ── helpers ───────────────────────────────────────────────────────────────

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def spatial_dimensions(
        self,
        input_size: Tuple[int, int, int] = (96, 96, 96),
    ) -> None:
        """Print the spatial dimensions at each stage (useful for debugging)."""
        d, h, w = input_size
        print(f"Input:           ({d:>3}, {h:>3}, {w:>3})")
        d, h, w = d // 2, h // 2, w // 2
        print(f"Stem conv s2:    ({d:>3}, {h:>3}, {w:>3})")
        d, h, w = d // 2, h // 2, w // 2
        print(f"MaxPool   s2:    ({d:>3}, {h:>3}, {w:>3})")
        print(f"Layer 1 (s1):    ({d:>3}, {h:>3}, {w:>3})")
        d, h, w = d // 2, h // 2, w // 2
        print(f"Layer 2 (s2):    ({d:>3}, {h:>3}, {w:>3})")
        d, h, w = d // 2, h // 2, w // 2
        print(f"Layer 3 (s2):    ({d:>3}, {h:>3}, {w:>3})")
        d, h, w = d // 2, h // 2, w // 2
        print(f"Layer 4 (s2):    ({d:>3}, {h:>3}, {w:>3})")
        print(f"After GAP:       (  1,   1,   1)")


# ─────────────────────────────────────────────────────────────────────────────
# Factory functions
# ─────────────────────────────────────────────────────────────────────────────

def resnet18_3d(**kwargs) -> ResNet3D:
    return ResNet3D(PreActBasicBlock, [2, 2, 2, 2], **kwargs)


def resnet34_3d(**kwargs) -> ResNet3D:
    """
    3D ResNet-34
    """
    return ResNet3D(PreActBasicBlock, [3, 4, 6, 3], **kwargs)


def resnet34_cbam_3d(**kwargs) -> ResNet3D:
    """
    3D ResNet-34 + CBAM attention.  
    """
    return ResNet3D(
        PreActBasicBlock, [3, 4, 6, 3],
        use_cbam = True,
        **kwargs,
    )

def resnet18_cbam_3d(**kwargs) -> ResNet3D:
    return ResNet3D(PreActBasicBlock, [2, 2, 2, 2], use_cbam=True, **kwargs)

def resnet10_cbam_3d(**kwargs) -> ResNet3D:
    """
    3D ResNet-10 + CBAM.  ~15M parameters.
    """
    return ResNet3D(PreActBasicBlock, [1, 1, 1, 1], use_cbam=True, **kwargs)
