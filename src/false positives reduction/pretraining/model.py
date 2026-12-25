import torch
import torch.nn as nn
import torch.nn.functional as F

from lightvt3d import LightVT3D


class PixelShuffle3D(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        # (B, C*r^3, D, H, W) -> (B, C, D*r, H*r, W*r)
        B, C, D, H, W = x.shape
        r = self.r
        c = C // r ** 3
        x = x.view(B, c, r, r, r, D, H, W).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(B, c, D * r, H * r, W * r)


class ViT3DForSimMIM(LightVT3D):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, pool='gap', mask_ratio=0.0, prior_prob=None)
        self.head = None
        self.head_drop = None
        self.input_channels = self.in_chans
        self.encoder_stride = self.img_size[0] // self.grid_size[0]
        self.mask_voxel = nn.Parameter(torch.zeros(1, self.input_channels, 1, 1, 1))

    def forward(self, x, token_mask, voxel_mask):
        # token_mask (B, d, h, w), voxel_mask (B, C, D, H, W); 1 = masked
        x = x * (1 - voxel_mask) + self.mask_voxel * voxel_mask
        x = self.patch_embed(x)
        B, C = x.shape[:2]
        x = self.proj(x.view(B, C, -1).permute(0, 2, 1))

        w = token_mask.flatten(1).unsqueeze(-1).type_as(x)
        x = x * (1 - w) + self.mask_token * w

        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        d, h, w = self.grid_size
        return x.permute(0, 2, 1).reshape(B, -1, d, h, w)

    def no_weight_decay(self):
        return {'mask_token', 'mask_voxel', 'pos_embed'}


class SimMIM(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder_stride = encoder.encoder_stride
        self.input_channels = encoder.input_channels

        self.decoder = nn.Sequential(
            nn.Conv3d(encoder.embed_dim, self.encoder_stride ** 3 * self.input_channels, kernel_size=1),
            PixelShuffle3D(self.encoder_stride)
        )

    def voxel_mask(self, token_mask):
        r = self.encoder_stride
        m = (token_mask.repeat_interleave(r, 1).repeat_interleave(r, 2).repeat_interleave(r, 3).float())
        return m.unsqueeze(1).expand(-1, self.input_channels, -1, -1, -1)

    def forward(self, x, mask):
        vox = self.voxel_mask(mask).to(x.dtype)
        z = self.encoder(x, mask, vox)
        x_rec = self.decoder(z)

        loss_recon = F.l1_loss(x_rec.float(), x.float(), reduction='none')
        vox = vox.float()
        loss = (loss_recon * vox).sum() / (vox.sum() + 1e-5)

        return loss

    def no_weight_decay(self):
        return {'encoder.' + i for i in self.encoder.no_weight_decay()}


def build_simmim3d(patch_size, in_channels, embed_dim, depth, num_heads, mlp_ratio,
                   stem_width, stem_norm, stride, dropout_rate, attention_drop_rate, drop_path):
    encoder = ViT3DForSimMIM(
        img_size=patch_size, in_chans=in_channels, embed_dim=embed_dim, depth=depth,
        num_heads=num_heads, mlp_ratio=mlp_ratio, stem_width=stem_width, stem_norm=stem_norm,
        stride_total=stride, drop_rate=dropout_rate, attn_drop_rate=attention_drop_rate,
        drop_path_rate=drop_path)
    return SimMIM(encoder)
