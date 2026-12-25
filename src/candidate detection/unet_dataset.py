import json
import numpy as np
import torch
from pathlib import Path
from scipy.ndimage import zoom
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

MIN_CROP_RATIO = 0.87


class UNetPatchDataset(Dataset):
    """96^3 patches from extract_patches.py: scan in [0, 1], mask 0 / 255."""
    def __init__(self, patch_dir, split, augment):
        self.split_dir = Path(patch_dir) / split
        self.augment = augment
        with open(self.split_dir / 'metadata.json') as f:
            self.metadata = json.load(f)
        self.has_nodule = np.array([bool(m['has_nodule']) for m in self.metadata])
        print(f'{split}: {len(self)} patches, {self.has_nodule.sum()} with a nodule')

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        data = np.load(self.split_dir / self.metadata[idx]['filename'])
        scan = data['scan'].astype(np.float32)
        mask = data['mask'].astype(np.float32) / 255.0
        if self.augment:
            scan, mask = augment_patch(scan, mask)
        return (torch.from_numpy(np.ascontiguousarray(scan)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0))

def augment_patch(scan, mask):
    for axis in range(3):
        if np.random.random() > 0.5:
            scan, mask = np.flip(scan, axis), np.flip(mask, axis)

    k = np.random.randint(0, 4)
    scan, mask = np.rot90(scan, k, axes=(1, 2)), np.rot90(mask, k, axes=(1, 2))

    if np.random.random() > 0.5:
        d = scan.shape[0]
        size = np.random.randint(int(d * MIN_CROP_RATIO), d)
        z, y, x = (np.random.randint(0, d - size + 1) for _ in range(3))
        crop = (slice(z, z + size), slice(y, y + size), slice(x, x + size))
        scan, mask = zoom(scan[crop], d / size, order=1), zoom(mask[crop], d / size, order=0)
    return scan, mask


def get_dataloaders(patch_dir, batch_size, num_workers, positive_weight):
    """positive_weight: sampling weight of a training patch with a nodule, the others get 1 - positive_weight."""
    train_ds = UNetPatchDataset(patch_dir, 'train', augment=True)
    val_ds = UNetPatchDataset(patch_dir, 'val', augment=False)
    test_ds = UNetPatchDataset(patch_dir, 'test', augment=False)

    weights = np.where(train_ds.has_nodule, positive_weight, 1.0 - positive_weight)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    kwargs = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    train_dataloader = DataLoader(train_ds, batch_size, sampler=sampler, **kwargs)
    val_dataloader = DataLoader(val_ds, batch_size, shuffle=False, **kwargs)
    test_dataloader = DataLoader(test_ds, batch_size, shuffle=False, **kwargs)
    return train_dataloader, val_dataloader, test_dataloader
