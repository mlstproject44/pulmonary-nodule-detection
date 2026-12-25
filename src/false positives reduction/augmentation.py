from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import zoom as ndimage_zoom


@dataclass
class AugConfig:
    flip_prob: float = 0.5
    axial_rot_prob: float = 1.0
    crop_prob: float = 0.30
    min_crop_ratio: float = 0.87
    crop_interpolation_order: int = 1
    gaussian_noise_prob: float = 0.0
    gaussian_noise_sigma: float = 0.01
    shared_noise_across_scales: bool = False
    nearest_channels: Tuple[int, ...] = ()
    noise_channels: Optional[Tuple[int, ...]] = None
    centered_crop: bool = False
    erase_prob: float = 0.0
    erase_min: int = 4
    erase_max_frac: float = 0.3
    erase_margin: int = 2
    erase_protect_center: int = 12
    erase_tries: int = 10
    erase_fill: float = 0.0


class Augmentor:
    def __init__(self, config: Optional[AugConfig] = None) -> None:
        self.cfg = config if config is not None else AugConfig()

    @staticmethod
    def _lead(arr: np.ndarray) -> int:
        if arr.ndim < 3:
            raise ValueError(f"expected at least 3 spatial dims, got shape {arr.shape}")
        return arr.ndim - 3

    @staticmethod
    def _spatial(arr: np.ndarray) -> Tuple[int, int, int]:
        return arr.shape[-3], arr.shape[-2], arr.shape[-1]

    def __call__(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        scan = np.asarray(scan).copy()
        if mask is not None:
            mask = np.asarray(mask).copy()
            if self._spatial(mask) != self._spatial(scan):
                raise ValueError(
                    f"scan spatial shape {self._spatial(scan)} != mask {self._spatial(mask)}"
                )

        scan, mask = self._flip(scan, mask)
        scan, mask = self._axial_rotate(scan, mask)
        scan, mask = self._crop_resize(scan, mask)
        scan, mask = self._cuboid_erase(scan, mask)
        scan, mask = self._gaussian_noise(scan, mask)

        if mask is not None:
            return scan, mask
        return scan

    def _flip(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        off_s = self._lead(scan)
        off_m = self._lead(mask) if mask is not None else 0
        for axis in range(3):
            if np.random.random() < self.cfg.flip_prob:
                scan = np.flip(scan, axis=axis + off_s).copy()
                if mask is not None:
                    mask = np.flip(mask, axis=axis + off_m).copy()
        return scan, mask

    def _axial_rotate(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if np.random.random() < self.cfg.axial_rot_prob:
            k = np.random.randint(0, 4)
            if k > 0:
                scan = np.rot90(scan, k=k, axes=(-2, -1)).copy()
                if mask is not None:
                    mask = np.rot90(mask, k=k, axes=(-2, -1)).copy()
        return scan, mask

    def _crop_resize(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if np.random.random() >= self.cfg.crop_prob:
            return scan, mask

        d = scan.shape[-1]
        min_size = int(d * self.cfg.min_crop_ratio)

        if min_size >= d:
            return scan, mask

        crop_size = np.random.randint(min_size, d)
        if self.cfg.centered_crop:
            z0 = y0 = x0 = (d - crop_size) // 2
        else:
            z0 = np.random.randint(0, d - crop_size + 1)
            y0 = np.random.randint(0, d - crop_size + 1)
            x0 = np.random.randint(0, d - crop_size + 1)

        sl = (Ellipsis,
              slice(z0, z0 + crop_size),
              slice(y0, y0 + crop_size),
              slice(x0, x0 + crop_size))
        scan = scan[sl]
        if mask is not None:
            mask = mask[sl]

        scale = d / crop_size
        cropped = scan
        scan = ndimage_zoom(
            cropped,
            (1.0,) * self._lead(cropped) + (scale,) * 3,
            order=self.cfg.crop_interpolation_order,
        )
        if self.cfg.nearest_channels and self._lead(cropped) == 1:
            idx = list(self.cfg.nearest_channels)
            near = ndimage_zoom(cropped[idx], (1.0,) + (scale,) * 3, order=0)
            scan[idx] = (near > 0.5).astype(scan.dtype)

        if mask is not None:
            mask = ndimage_zoom(mask, (1.0,) * self._lead(mask) + (scale,) * 3, order=0)
            mask = (mask > 0.5).astype(mask.dtype)

        scan = self._ensure_shape(scan, d)
        if mask is not None:
            mask = self._ensure_shape(mask, d)

        return scan, mask

    def _cuboid_erase(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        c = self.cfg
        if c.erase_prob <= 0 or np.random.random() >= c.erase_prob:
            return scan, mask

        d = scan.shape[-1]
        if mask is not None:
            nod = np.argwhere((mask[0] if mask.ndim == 4 else mask) > 0.5)
            if len(nod):
                lo, hi = nod.min(0) - c.erase_margin, nod.max(0) + 1 + c.erase_margin
            else:
                lo = hi = None
        else:
            lo = np.full(3, d // 2 - c.erase_protect_center)
            hi = np.full(3, d // 2 + c.erase_protect_center)

        s_max = max(c.erase_min + 1, int(d * c.erase_max_frac) + 1)
        for _ in range(c.erase_tries):
            s = np.random.randint(c.erase_min, s_max, size=3)
            o = np.array([np.random.randint(0, d - si + 1) for si in s])
            if lo is None or np.any(o + s <= lo) or np.any(o >= hi):
                scan[(Ellipsis,) + tuple(slice(oi, oi + si) for oi, si in zip(o, s))] = c.erase_fill
                break
        return scan, mask

    def _gaussian_noise(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.cfg.gaussian_noise_prob > 0 and \
           np.random.random() < self.cfg.gaussian_noise_prob:
            if self.cfg.noise_channels is not None and self._lead(scan) == 1:
                idx = list(self.cfg.noise_channels)
                target = scan[idx]
            else:
                idx, target = None, scan
            if self.cfg.shared_noise_across_scales and self._lead(target) == 1:
                field = np.random.normal(
                    0.0, self.cfg.gaussian_noise_sigma, target.shape[-3:]
                ).astype(scan.dtype)
                noise = np.broadcast_to(field, target.shape)
            else:
                noise = np.random.normal(
                    0.0, self.cfg.gaussian_noise_sigma, target.shape
                ).astype(scan.dtype)
            noisy = np.clip(target + noise, 0.0, 1.0)
            if idx is None:
                scan = noisy
            else:
                scan = scan.copy()
                scan[idx] = noisy
        return scan, mask

    @classmethod
    def _ensure_shape(cls, arr: np.ndarray, target_d: int) -> np.ndarray:
        if cls._spatial(arr) == (target_d, target_d, target_d):
            return arr

        off = cls._lead(arr)

        arr = arr[(Ellipsis,) + (slice(0, target_d),) * 3]

        pad = [(0, 0)] * off + [(0, max(0, target_d - s)) for s in arr.shape[-3:]]
        if any(p[1] > 0 for p in pad):
            arr = np.pad(arr, pad, mode="constant", constant_values=0)

        return arr
