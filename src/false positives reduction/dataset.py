import torch
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, WeightedRandomSampler, DataLoader

IN_CHANNELS = 3
NOISE_CHANNELS = (0, 1, 2)
HARD_FRACTION = 0.5
TOP_Q = 0.1
WARMUP, REFRESH = 3, 3
LAB_NODULE, LAB_IGNORE = 1, 255


class PatchDataset(Dataset):
    def __init__(self, labeled_csv, split, patch_dir, seg_dir, seg_scale_idx, augmentor):
        self.patch_dir = Path(patch_dir)
        self.seg_dir = Path(seg_dir) if seg_dir is not None else None
        self.seg_scale_idx = seg_scale_idx
        self.augmentor = augmentor

        df = pd.read_csv(labeled_csv)
        df = df[(df["split"] == split) & (df["in_training"] == 1)]
        self.df = df.reset_index(drop=True)

        self._files = self.df["crop_file"].to_numpy()
        self._labels = self.df["label"].to_numpy(dtype=np.int8)
        self._n_pos = int(self._labels.sum())
        self._n_neg = len(self._labels) - self._n_pos

        if self.seg_dir is not None:
            missing = [f for f in self._files if not (self.seg_dir / f"{Path(f).stem}.npz").exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)}/{len(self._files)} {split} crops have no seg")

    def load_input(self, idx):
        x = np.load(self.patch_dir / self._files[idx], mmap_mode="r")
        if x.ndim != 4 or x.shape[0] < IN_CHANNELS:
            raise ValueError(f"{self._files[idx]}: expected (>= {IN_CHANNELS}, D, H, W), got {x.shape}")
        return np.array(x[:IN_CHANNELS], dtype=np.float32)

    def load_seg(self, idx):
        lab = np.load(self.seg_dir / f"{Path(self._files[idx]).stem}.npz")["lab"][self.seg_scale_idx]
        return np.stack([lab == LAB_NODULE, lab == LAB_IGNORE]).astype(np.float32)

    def __len__(self):
        return len(self._files)

    def __getitem__(self, idx):
        x = self.load_input(idx)
        y = torch.tensor(float(self._labels[idx]), dtype=torch.float32)
        if self.seg_dir is None:
            if self.augmentor is not None:
                x = self.augmentor(x)
            return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), y
        seg = self.load_seg(idx)
        if self.augmentor is not None:
            x, seg = self.augmentor(x, mask=seg)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), y,
            torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)))

    @property
    def n_pos(self):
        return self._n_pos

    @property
    def n_neg(self):
        return self._n_neg

    @property
    def pos_rate(self):
        return self._n_pos / max(len(self), 1)

def remine_due(epoch, warmup=WARMUP, refresh=REFRESH):
    return epoch > warmup and (epoch - warmup - 1) % refresh == 0


class _Inputs(Dataset):
    def __init__(self, dataset, idx):
        self.dataset, self.idx = dataset, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        return torch.from_numpy(self.dataset.load_input(int(self.idx[j])))


class HardNegativeSampler(WeightedRandomSampler):
    def __init__(self, dataset, target_pos_rate, num_samples, hard_frac, top_q):
        labels = dataset._labels
        if not 0.0 < target_pos_rate < 1.0:
            raise ValueError("target positive rate must be in range between 0 and 1")
        negatives = labels == 0
        self.dataset = dataset
        self.pos_idx = np.flatnonzero(labels == 1)
        self.neg_idx = np.flatnonzero(negatives)
        if len(self.pos_idx) == 0 or len(self.neg_idx) == 0:
            raise ValueError("positives and negatives are needed to build sampler")
        self.target_pos_rate, self.hard_frac, self.top_q = target_pos_rate, hard_frac, top_q
        super().__init__(self._weights(None), num_samples=num_samples or len(dataset), replacement=True)

    def _weights(self, neg_scores):
        t = self.target_pos_rate
        w = np.zeros(len(self.dataset), dtype=np.float64)
        w[self.pos_idx] = t / len(self.pos_idx)
        neg_w = np.full(len(self.neg_idx), 1.0 / len(self.neg_idx))

        if neg_scores is not None:
            k = max(1, int(self.top_q * len(self.neg_idx)))
            hard = np.zeros(len(self.neg_idx))
            hard[np.argsort(-neg_scores)[:k]] = 1.0 / k
            neg_w = (1 - self.hard_frac) * neg_w + self.hard_frac * hard
        w[self.neg_idx] = (1-t) * neg_w
        return torch.as_tensor(w, dtype=torch.double)

    @torch.no_grad()
    def remine(self, model, batch_size, num_workers, use_amp):
        device = next(model.parameters()).device
        loader = DataLoader(_Inputs(self.dataset, self.neg_idx), batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=True)
        was_training = model.training
        model.eval()
        output = []
        for x_batch in loader:
            x_batch = torch.nan_to_num(x_batch).to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x_batch)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            output.append(logits.float().view(-1).cpu())
        model.train(was_training)
        scores = torch.cat(output).numpy()
        self.weights = self._weights(scores)
        return scores

def _init_workers(_worker_id):
    np.random.seed(torch.initial_seed() % (2**32))

def get_dataloaders(labeled_csv, patch_dir, seg_dir, seg_scale_idx, batch_size, num_workers, augmentor,
        target_pos_rate, num_train_samples, hard_frac, top_q, pin_memory=True):
    train_ds = PatchDataset(labeled_csv, 'train', patch_dir, seg_dir, seg_scale_idx, augmentor)
    val_ds = PatchDataset(labeled_csv, 'val', patch_dir, None, seg_scale_idx, None)
    test_ds = PatchDataset(labeled_csv, 'test', patch_dir, None, seg_scale_idx, None)

    sampler = HardNegativeSampler(train_ds, target_pos_rate, num_train_samples, hard_frac, top_q)

    train_dataloader = DataLoader(
        train_ds, batch_size, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=_init_workers
    )
    val_dataloader = DataLoader(
        val_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=_init_workers
    )
    test_dataloader = DataLoader(
        test_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=_init_workers
    )

    return train_dataloader, val_dataloader, test_dataloader

