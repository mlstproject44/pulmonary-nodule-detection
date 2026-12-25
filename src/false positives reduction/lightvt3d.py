import math

import torch
import torch.nn as nn

import numpy as np
from functools import partial

import resnet18_3d


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
            self,
            dim,
            num_heads,
            mlp_ratio=4.,
            qkv_bias=False,
            drop=0.0,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.norm1 = norm_layer(dim, elementwise_affine=True)

        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim, elementwise_affine=True)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class AttentionPool(nn.Module):
    def __init__(self, dim, num_heads=6, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        h = self.num_heads
        kv = self.kv(x).reshape(B, N, 2, h, C // h).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q = self.query.expand(B, -1, -1).reshape(B, 1, h, C // h).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, C)
        return self.proj_drop(self.proj(out))


class CenterQueryPool(AttentionPool):
    def __init__(self, dim, center_mask, num_heads=6, attn_drop=0., proj_drop=0.):
        super().__init__(dim, num_heads, attn_drop, proj_drop)
        idx = center_mask.reshape(-1).nonzero().squeeze(1)
        self.register_buffer('center_idx', idx, persistent=False)
        self.q_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        h = self.num_heads
        center = x[:, self.center_idx].mean(dim=1)
        kv = self.kv(x).reshape(B, N, 2, h, C // h).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q = (self.q_proj(center) + self.query[:, 0]).reshape(B, 1, h, C // h).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, C)
        return center + self.proj_drop(self.proj(out))


def get_3d_sincos_pos_embed(embed_dim, grid_size):
    assert embed_dim % 6 == 0, 'embed_dim must be divisible by 6 for 3D sin-cos embedding'
    dim_per_axis = embed_dim // 3

    grid_d = np.arange(grid_size[0], dtype=np.float32)
    grid_h = np.arange(grid_size[1], dtype=np.float32)
    grid_w = np.arange(grid_size[2], dtype=np.float32)
    grid = np.meshgrid(grid_d, grid_h, grid_w, indexing='ij')

    emb_d = get_1d_sincos_pos_embed_from_grid(dim_per_axis, grid[0])
    emb_h = get_1d_sincos_pos_embed_from_grid(dim_per_axis, grid[1])
    emb_w = get_1d_sincos_pos_embed_from_grid(dim_per_axis, grid[2])

    emb = np.concatenate([emb_d, emb_h, emb_w], axis=1)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega

    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


class LightVT3D(nn.Module):
    def __init__(self,
                 nb_cls=1,
                 img_size=48,
                 in_chans=3,
                 embed_dim=192,
                 depth=4,
                 num_heads=6,
                 mlp_ratio=4.,
                 stem_width=None,
                 stride_total=8,
                 stem_norm='batch',
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.1,
                 pool='center',
                 center_size=2,
                 mask_ratio=0.3,
                 max_block_size=2,
                 protect_center=True,
                 prior_prob=None,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        if pool not in ('attn', 'gap', 'center'):
            raise ValueError("pool must be 'attn', 'gap' or 'center'")

        self.patch_embed = resnet18_3d.ResNet18_3D(stem_width or embed_dim, in_chans=in_chans,
                                                   stride_total=stride_total, norm=stem_norm)
        self.img_size = (img_size,) * 3 if isinstance(img_size, int) else tuple(img_size)
        self.grid_size = tuple(s // stride_total for s in self.img_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.num_patches = int(np.prod(self.grid_size))
        self.center_size = center_size
        self.mask_ratio = mask_ratio
        self.max_block_size = max_block_size
        self.protect_center = protect_center

        self.proj = nn.Identity() if stem_width in (None, embed_dim) else nn.Linear(stem_width, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim),
                                      requires_grad=False)
        self.pos_drop = nn.Dropout(drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, drop=drop_rate,
                  attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim, elementwise_affine=True)
        if pool == 'attn':
            self.pool = AttentionPool(embed_dim, num_heads, attn_drop_rate, drop_rate)
        elif pool == 'center':
            self.pool = CenterQueryPool(embed_dim, self.center_region('cpu'), num_heads,
                                        attn_drop_rate, drop_rate)
        else:
            self.pool = None
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(embed_dim, nb_cls)

        self.initialize_weights(prior_prob)

    def initialize_weights(self, prior_prob=None):
        pos_embed = get_3d_sincos_pos_embed(self.embed_dim, self.grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        torch.nn.init.normal_(self.mask_token, std=.02)
        if self.pool is not None:
            torch.nn.init.normal_(self.pool.query, std=.02)

        self.apply(self._init_weights)

        if prior_prob is not None:
            p = float(min(max(prior_prob, 1e-4), 1 - 1e-4))
            nn.init.constant_(self.head.bias, -math.log((1 - p) / p))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def center_region(self, device):
        planes = []
        for n in self.grid_size:
            s = int(min(self.center_size, n))
            lo = (n - s) // 2
            v = torch.zeros(n, dtype=torch.bool, device=device)
            v[lo:lo + s] = True
            planes.append(v)
        return (planes[0][None, :, None, None]
                & planes[1][None, None, :, None]
                & planes[2][None, None, None, :])

    def generate_block_mask(self, x, mask_ratio, max_block_size):
        N, L, D = x.shape
        d, h, w = self.grid_size
        bs = int(min(max_block_size, d, h, w))
        num_blocks = max(1, int(L * mask_ratio) // bs ** 3)

        zi = torch.randint(0, d - bs + 1, (N, num_blocks), device=x.device)
        yi = torch.randint(0, h - bs + 1, (N, num_blocks), device=x.device)
        xi = torch.randint(0, w - bs + 1, (N, num_blocks), device=x.device)

        ad = torch.arange(d, device=x.device).view(1, 1, d)
        ah = torch.arange(h, device=x.device).view(1, 1, h)
        aw = torch.arange(w, device=x.device).view(1, 1, w)
        in_d = (ad >= zi.unsqueeze(-1)) & (ad < (zi + bs).unsqueeze(-1))
        in_h = (ah >= yi.unsqueeze(-1)) & (ah < (yi + bs).unsqueeze(-1))
        in_w = (aw >= xi.unsqueeze(-1)) & (aw < (xi + bs).unsqueeze(-1))
        covered = (in_d[:, :, :, None, None]
                   & in_h[:, :, None, :, None]
                   & in_w[:, :, None, None, :]).any(dim=1)

        if self.protect_center:
            covered = covered & ~self.center_region(x.device)
        return (~covered).to(x.dtype).reshape(N, L, 1)

    def random_masking(self, x, mask_ratio, max_block_size):
        mask = self.generate_block_mask(x, mask_ratio, max_block_size)
        x_masked = x * mask + (1 - mask) * self.mask_token
        return x_masked

    def forward(self, x):
        x = self.patch_embed(x)
        b, c = x.shape[:2]
        x = self.proj(x.view(b, c, -1).permute(0, 2, 1))
        if self.training and self.mask_ratio > 0:
            x = self.random_masking(x, self.mask_ratio, self.max_block_size)
        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        x = x.mean(dim=1) if self.pool is None else self.pool(x)
        x = self.head(self.head_drop(x))

        return x
