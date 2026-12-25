import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

from dataset import PatchDataset
from augmentation import Augmentor, AugConfig

class MaskGenerator3D:
    def __init__(self, input_size=48, mask_patch_size=8, model_patch_size=8, mask_ratio=0.6):
        self.input_size = input_size
        self.mask_patch_size = mask_patch_size
        self.model_patch_size = model_patch_size
        self.mask_ratio = mask_ratio

        assert self.input_size % self.mask_patch_size == 0
        assert self.mask_patch_size % self.model_patch_size == 0

        self.rand_size = self.input_size // self.mask_patch_size
        self.scale = self.mask_patch_size // self.model_patch_size

        self.token_count = self.rand_size ** 3
        self.mask_count = int(np.ceil(self.token_count * self.mask_ratio))

    def __call__(self, rng=None):
        rng = np.random if rng is None else rng
        mask_idx = rng.permutation(self.token_count)[:self.mask_count]
        mask = np.zeros(self.token_count, dtype=np.uint8)
        mask[mask_idx] = 1

        mask = mask.reshape((self.rand_size,) * 3)
        for axis in range(3):
            mask = mask.repeat(self.scale, axis=axis)

        return mask

def default_augmentation():
    return Augmentor(AugConfig(
        flip_prob=0.5, crop_prob=0.5, min_crop_ratio=0.85, centered_crop=True, gaussian_noise_prob=0.25,
        gaussian_noise_sigma=0.01, noise_channels=(0, 1, 2)
    ))


class SimMIMDataset(Dataset):
    def __init__(self, labeled_csv, split, patch_dir, augmentor, mask_generator, fixed_masks=False):
        self.dataset = PatchDataset(
            labeled_csv=labeled_csv, split=split, patch_dir=patch_dir, seg_dir=None, seg_scale_idx=0, augmentor=augmentor
        )
        self.mask_generator = mask_generator
        self.fixed_masks = fixed_masks

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, _ = self.dataset[idx]
        rng = np.random.default_rng(idx) if self.fixed_masks else None
        return x, torch.from_numpy(self.mask_generator(rng))

def _init_workers(_worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def build_simmim3d_loaders(labeled_csv, patch_dir, mask_generator, batch_size, num_workers, augmentor=None,
        train_split='train', val_split='val', pin_memory=True):

    augmentor = default_augmentation() if augmentor is None else augmentor
    train_ds = SimMIMDataset(labeled_csv, train_split, patch_dir, augmentor, mask_generator)
    train_dataloader = DataLoader(
        train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=_init_workers
    )

    val_dataloader = None
    if val_split:
        val_ds = SimMIMDataset(labeled_csv, val_split, patch_dir, None, mask_generator, fixed_masks=True)
        val_dataloader = DataLoader(
            val_ds, batch_size, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=_init_workers
        )

    return train_dataloader, val_dataloader
