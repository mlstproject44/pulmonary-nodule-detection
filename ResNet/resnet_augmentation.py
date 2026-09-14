from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import zoom as ndimage_zoom


@dataclass
class AugConfig:
    """
    Configures every augmentation probability and parameter.
    """

    # ── Random flips ─────────────────────────────────────────────────────────
    flip_prob: float = 0.5
    """Independent probability of flipping along each of the 3 spatial axes."""

    # ── 90° axial rotation ───────────────────────────────────────────────────
    axial_rot_prob: float = 1.0
    """
    Probability of applying a random 90° rotation in the axial (Y-X) plane.
    Rotation is uniform over {0°, 90°, 180°, 270°}.  Set to 0.0 to disable.
    At 1.0 a non-zero rotation is applied 75 % of the time (k ∈ {1,2,3}).

    """

    # ── Crop-resize ───────────────────────────────────────────────────────────
    crop_prob: float = 0.30
    """
    Probability of applying random crop-resize. 
    """

    min_crop_ratio: float = 0.87
    """
    Minimum crop size as a fraction of the patch dimension.
    """

    crop_interpolation_order: int = 1
    """
    Scipy zoom interpolation order for the scan crop-resize.
    1 = linear (fast, slight blurring — acceptable at these patch sizes).
    """

    # ── Intensity (disabled by default) ──────────────────────────────────────
    gaussian_noise_prob: float = 0.0
    """
    Probability of adding zero-mean Gaussian noise to the scan.
    """

    gaussian_noise_sigma: float = 0.01
    """Standard deviation of optional Gaussian noise (in normalised [0,1] space)."""

    shared_noise_across_scales: bool = False
   


# ─────────────────────────────────────────────────────────────────────────────
# Augmentor
# ─────────────────────────────────────────────────────────────────────────────

class Augmentor:
    """
    Applies spatial augmentations to a single 3-D patch, or to a stack of
    co-registered 3-D patches sharing a leading channel axis.

    Parameters
    ──────────
    config : AugConfig, optional
        Augmentation parameters.  Defaults to AugConfig() if not supplied.
    """

    def __init__(self, config: Optional[AugConfig] = None) -> None:
        self.cfg = config if config is not None else AugConfig()

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _lead(arr: np.ndarray) -> int:
        """Number of leading non-spatial axes (0 for (D,H,W), 1 for (C,D,H,W))."""
        if arr.ndim < 3:
            raise ValueError(f"expected at least 3 spatial dims, got shape {arr.shape}")
        return arr.ndim - 3

    @staticmethod
    def _spatial(arr: np.ndarray) -> Tuple[int, int, int]:
        return arr.shape[-3], arr.shape[-2], arr.shape[-1]

    # ── public interface ──────────────────────────────────────────────────────

    def __call__(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        Augment a patch.

        Parameters
        ──────────
        scan : np.ndarray, shape (D, H, W) or (C, D, H, W), dtype float32
            Normalised HU patch in [0, 1].  With a channel axis, all channels
            receive the same spatial transform.
        mask : np.ndarray, same spatial shape, optional
            Binary segmentation mask.  Pass this when training an auxiliary
            segmentation head; leave None for plain binary classification.

        Returns
        ───────
        scan_aug               if mask is None
        (scan_aug, mask_aug)   if mask is provided
        """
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
        scan, mask = self._gaussian_noise(scan, mask)

        if mask is not None:
            return scan, mask
        return scan

    # ── private augmentation steps ────────────────────────────────────────────

    def _flip(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Random independent flips along each spatial axis.

        """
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
        """
        Random 90° rotation in the axial (Y-X) plane.

        """
        if np.random.random() < self.cfg.axial_rot_prob:
            k = np.random.randint(0, 4)   # 0, 90, 180, 270 degrees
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
        """
        Random crop followed by zoom back to the original size.

        """
        if np.random.random() >= self.cfg.crop_prob:
            return scan, mask

        d = scan.shape[-1]
        min_size = int(d * self.cfg.min_crop_ratio)

        # if min_size == d the crop is a no-op — just return
        if min_size >= d:
            return scan, mask

        crop_size = np.random.randint(min_size, d)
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
        # leading axes must not be resampled
        scan = ndimage_zoom(
            scan,
            (1.0,) * self._lead(scan) + (scale,) * 3,
            order=self.cfg.crop_interpolation_order,
        )

        if mask is not None:
            mask = ndimage_zoom(mask, (1.0,) * self._lead(mask) + (scale,) * 3, order=0)
            # binarise: floating-point residuals can appear at region edges
            mask = (mask > 0.5).astype(mask.dtype)

        scan = self._ensure_shape(scan, d)
        if mask is not None:
            mask = self._ensure_shape(mask, d)

        return scan, mask

    def _gaussian_noise(
        self,
        scan: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Optional zero-mean Gaussian noise (disabled by default).
        Only applied to the scan, never to the mask.
        """
        if self.cfg.gaussian_noise_prob > 0 and \
           np.random.random() < self.cfg.gaussian_noise_prob:
            if self.cfg.shared_noise_across_scales and self._lead(scan) == 1:
                field = np.random.normal(
                    0.0, self.cfg.gaussian_noise_sigma, scan.shape[-3:]
                ).astype(scan.dtype)
                noise = np.broadcast_to(field, scan.shape)
            else:
                noise = np.random.normal(
                    0.0, self.cfg.gaussian_noise_sigma, scan.shape
                ).astype(scan.dtype)
            scan = np.clip(scan + noise, 0.0, 1.0)
        return scan, mask

    # ── utility ───────────────────────────────────────────────────────────────

    @classmethod
    def _ensure_shape(cls, arr: np.ndarray, target_d: int) -> np.ndarray:
        """
        Pad or crop the trailing three axes to (target_d, target_d, target_d).
        Scipy zoom can return ±1 voxel due to floating-point rounding.
        """
        if cls._spatial(arr) == (target_d, target_d, target_d):
            return arr

        off = cls._lead(arr)

        # crop first
        arr = arr[(Ellipsis,) + (slice(0, target_d),) * 3]

        # then zero-pad if still short
        pad = [(0, 0)] * off + [(0, max(0, target_d - s)) for s in arr.shape[-3:]]
        if any(p[1] > 0 for p in pad):
            arr = np.pad(arr, pad, mode="constant", constant_values=0)

        return arr
