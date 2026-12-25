import math
import torch
import torch.nn as nn


def group_norm(channels):
    return nn.GroupNorm(min(8, channels), channels)


class DoubleConv(nn.Module):
    def __init__(self, input_channels, output_channels, dropout):
        super().__init__()
        layers = []
        for channels in (input_channels, output_channels):
            layers += [nn.Conv3d(channels, output_channels, kernel_size=3, padding=1, bias=False),
                       group_norm(output_channels), nn.ReLU(inplace=True)]
            if dropout > 0:
                layers.append(nn.Dropout3d(p=dropout))
        self.double_conv = nn.Sequential(*layers)
        self.residual_proj = None
        if input_channels != output_channels:
            self.residual_proj = nn.Conv3d(input_channels, output_channels, kernel_size=1, bias=False)

    def forward(self, x):
        out = self.double_conv(x)
        return out + (x if self.residual_proj is None else self.residual_proj(x))


class Down(nn.Module):
    def __init__(self, input_channels, output_channels, dropout):
        super().__init__()
        self.maxpool = nn.MaxPool3d(2)
        self.conv = DoubleConv(input_channels, output_channels, dropout)

    def forward(self, x):
        return self.conv(self.maxpool(x))


class CovarianceAttentionGate(nn.Module):
    """Scales every skip channel by its mean absolute covariance with the decoder channels and a learned importance."""
    def __init__(self, gate_channels, skip_channels, covariance_dropout):
        super().__init__()
        self.norm_g = group_norm(gate_channels)
        self.norm_s = group_norm(skip_channels)
        self.channel_importance_raw = nn.Parameter(torch.zeros(skip_channels))
        self.proj = nn.Conv3d(skip_channels, skip_channels, kernel_size=1, bias=True)
        self.cov_dropout = nn.Dropout(p=covariance_dropout)

    @property
    def channel_importance(self):
        return torch.sigmoid(self.channel_importance_raw)

    def forward(self, gate, skip):
        g = self.norm_g(gate).flatten(2)
        s = self.norm_s(skip).flatten(2)
        with torch.autocast(device_type=gate.device.type, enabled=False):
            scale = math.sqrt(g.shape[2])
            cross_cov = torch.bmm(s.float() / scale, (g.float() / scale).transpose(1, 2))   # (B, skip, gate)
        cross_cov = self.cov_dropout(cross_cov)
        relevance = torch.sigmoid(cross_cov.abs().mean(dim=2))[:, :, None, None, None].to(skip.dtype)
        importance = self.channel_importance[None, :, None, None, None]
        return self.proj(skip * (relevance * (1.0 + importance)))


class Up(nn.Module):
    def __init__(self, input_channels, output_channels, dropout, covariance_dropout):
        super().__init__()
        self.up = nn.ConvTranspose3d(input_channels, input_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(input_channels, output_channels, dropout)
        self.attention_gate = CovarianceAttentionGate(input_channels // 2, input_channels // 2, covariance_dropout)

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([self.attention_gate(x, skip), x], dim=1))


class UNet3D(nn.Module):
    def __init__(self, input_channels=1, output_channels=1, init_features=48, dropout=0.2, covariance_dropout=0.2):
        super().__init__()
        f = init_features
        self.encoder1 = DoubleConv(input_channels, f, dropout)
        self.encoder2 = Down(f, f * 2, dropout)
        self.encoder3 = Down(f * 2, f * 4, dropout)
        self.encoder4 = Down(f * 4, f * 8, dropout)
        self.bottleneck = Down(f * 8, f * 16, dropout)
        self.decoder4 = Up(f * 16, f * 8, dropout, covariance_dropout)
        self.decoder3 = Up(f * 8, f * 4, dropout, covariance_dropout)
        self.decoder2 = Up(f * 4, f * 2, dropout, covariance_dropout)
        self.decoder1 = Up(f * 2, f, dropout, covariance_dropout)
        self.output_conv = nn.Conv3d(f, output_channels, kernel_size=1)

    def channel_importances(self):
        decoders = (self.decoder4, self.decoder3, self.decoder2, self.decoder1)
        return [d.attention_gate.channel_importance for d in decoders]

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(enc1)
        enc3 = self.encoder3(enc2)
        enc4 = self.encoder4(enc3)
        x = self.bottleneck(enc4)
        x = self.decoder4(x, enc4)
        x = self.decoder3(x, enc3)
        x = self.decoder2(x, enc2)
        x = self.decoder1(x, enc1)
        return self.output_conv(x)
