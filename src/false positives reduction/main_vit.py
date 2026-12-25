import gc
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.nn.utils import clip_grad_norm_
from pathlib import Path
from tqdm.auto import tqdm

from lightvt3d import LightVT3D
from dataset import get_dataloaders, remine_due
from augmentation import Augmentor, AugConfig
from loss import TotalLoss

LABELED_CSV = "/home/jovyan/vol.2/october_work/candidates_labeled_fixed.csv"
PATCH_DIR = "/home/jovyan/vol.2/october_work/patches"
OUTPUT_DIR = "/home/jovyan/vol.2/october_work/vt/ckpts_scratch_vol2"
PRETRAINED_CKPT = '/home/jovyan/vol.2/october_work/vt/pretraining/ckpts/ckpt_last.pth'
RESUME = 'auto'

USE_AMP = True
LABEL_SMOOTHING = 0.0

IN_CHANNELS = 3
PATCH_SIZE = 48
POOL = 'center'
EMBED_DIM = 192
NUM_HEADS = 6
DEPTH = 4
STEM_WIDTH = None
STEM_NORM = 'batch'
DROPOUT = 0.3
ATTENTION_DROPOUT = 0.1

BATCH_SIZE = 32
NUM_WORKERS = 0
TARGET_POS_RATE = 0.25
EPOCH_SAMPLES = 7834
HARD_FRACTION = 0.5
TOP_Q = 0.1

LR = 1e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
WARMUP_EPOCHS = 10
LR_FLOOR = 1e-6
EPOCHS = 75
ES_PATIENCE = EPOCHS
SEED = None
SEEDS = (0, 24, 44)

N_NODULES = {'val': 118, 'test': 238}
N_SCANS = {'val': 91, 'test': 177}
FP_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def config_dict():
    return {k: v for k, v in globals().items() if k.isupper()}

def build_backbone():
    return LightVT3D(
        in_chans=IN_CHANNELS, img_size=PATCH_SIZE, pool=POOL, embed_dim=EMBED_DIM, num_heads=NUM_HEADS,
        depth=DEPTH, stem_width=STEM_WIDTH, stem_norm=STEM_NORM, drop_rate=DROPOUT, attn_drop_rate=ATTENTION_DROPOUT,
    )

def backbone_of(m):
    return m

def load_pretrained(net, path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = {k[len('encoder.'):]: v for k, v in ck['model'].items() if k.startswith('encoder.')}
    target = net.state_dict()
    load = {k: v for k, v in sd.items() if k in target and k != 'pos_embed'}
    bad = [k for k, v in load.items() if v.shape != target[k].shape]
    missing = [k for k in target if k not in load and not k.startswith(('pool.', 'head.', 'pos_embed'))]
    if bad or missing:
        raise RuntimeError(f'pre-trained encoder does not match: shape {bad}, missing {missing}')
    net.load_state_dict(load, strict=False)
    print(f"loaded {len(load)} pre-trained tensors from {path} (epoch {ck.get('epoch', '?')})")

def build_optimizer(model, lr, weight_decay):
    decay, no_decay = [], []
    skip = ('mask_token', 'pool.query')
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(skip):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': weight_decay},
         {'params': no_decay, 'weight_decay': 0.0}], lr=lr
    )

def froc(scores, eval_label, nodule_id, split):
    e = pd.DataFrame({'s': scores, 'y': eval_label, 'nid': nodule_id})
    e = e[e.y.notna()].sort_values('s', ascending=False, kind='mergesort')
    cfp = np.cumsum((e.y == 0).to_numpy())
    nid = e.nid.where(e.y == 1)
    cfound = np.cumsum((nid.notna() & ~nid.duplicated()).to_numpy())
    sens = []
    for r in FP_RATES:
        ok = cfp <= np.floor(r * N_SCANS[split])
        sens.append((cfound[ok][-1] if ok.any() else 0) / N_NODULES[split])
    return np.array(sens), float(np.mean(sens))


def main(seed, output_dir):
    global SEED
    SEED = seed            
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'epochs').mkdir(exist_ok=True)
    use_amp = device.type == 'cuda' and USE_AMP

    backbone = build_backbone()
    if PRETRAINED_CKPT:
        load_pretrained(backbone, PRETRAINED_CKPT)
    model = backbone.to(device)

    augmentor = Augmentor(AugConfig(
        flip_prob=0.5, crop_prob=0.5, min_crop_ratio=0.85, centered_crop=True, gaussian_noise_prob=0.25,
        gaussian_noise_sigma=0.01, noise_channels=(0, 1, 2)
    ))
    train_dataloader, val_dataloader, _ = get_dataloaders(
        LABELED_CSV, PATCH_DIR, None, 0, BATCH_SIZE, NUM_WORKERS, augmentor,
        TARGET_POS_RATE, EPOCH_SAMPLES, HARD_FRACTION, TOP_Q
    )
    sampler = train_dataloader.sampler

    optimizer = build_optimizer(model, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = SequentialLR(
        optimizer, schedulers=[
            LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            CosineAnnealingLR(optimizer, T_max=EPOCHS-WARMUP_EPOCHS, eta_min=LR_FLOOR)
        ], milestones=[WARMUP_EPOCHS]
    )
    criterion = TotalLoss(seg_weight=0.0, dice_weight=0.0, label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_cpm, best_epoch, bad_epochs = 0.0, 0, 0
    start_epoch, history = 1, []
    resume = str(output / 'ckpt_last.pth') if RESUME == 'auto' else RESUME
    if resume and Path(resume).exists():
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_wseg'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['lr_scheduler'])
        scaler.load_state_dict(ck['scaler'])
        sampler.weights = ck['sampler_weights']
        best_cpm, best_epoch, bad_epochs = ck['best']
        start_epoch, history = ck['epoch'] + 1, ck['history']
        print(f"...resuming from {resume}, epoch {ck['epoch']}")
    elif RESUME and RESUME != 'auto':
        raise FileNotFoundError(resume)

    with open(output / 'config.json', 'w') as f:
        json.dump(config_dict(), f, default=str)

    def save(path, epoch):
        torch.save({
            'model_wseg': model.state_dict(), 'model': backbone_of(model).state_dict(), 'epoch': epoch,
            'optimizer': optimizer.state_dict(), 'lr_scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'sampler_weights': sampler.weights,
            'best': (best_cpm, best_epoch, bad_epochs), 'history': history, 'config': config_dict()
        }, path)

    for epoch in range(start_epoch, EPOCHS + 1):
        if remine_due(epoch):
            scores = sampler.remine(model, batch_size=BATCH_SIZE * 4, num_workers=NUM_WORKERS, use_amp=use_amp)
            print(f'remined {len(scores)} training hard-negatives')

        train = train_epoch(model, train_dataloader, criterion, optimizer, scaler, device, use_amp, f'epoch {epoch} train')
        val, _ = evaluate(model, val_dataloader, device, use_amp, 'val')
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        is_best = val['cpm'] > best_cpm
        if is_best:
            best_cpm, best_epoch, bad_epochs = val['cpm'], epoch, 0
        else:
            bad_epochs += 1

        history.append({'epoch': epoch, 'lr': lr, **{f'train_{k}': v for k, v in train.items()},
                        **{f'val_{k}': v for k, v in val.items()}})
        with open(output / 'log.json', 'w') as f:
            json.dump(history, f, indent=2, default=float)
        save(output / 'ckpt_last.pth', epoch)
        torch.save({'model': backbone_of(model).state_dict(), 'epoch': epoch, 'best': (val['cpm'], epoch, 0),
                    'config': config_dict()}, output / 'epochs' / f'epoch_{epoch:03d}.pth')
        if is_best:
            save(output / 'ckpt_best.pth', epoch)

        print(f' - epoch {epoch}/{EPOCHS} - ')
        print(f"learning rate: {lr:.2e}, tr_loss: {train['loss']:.4f}, "
              f"grad {train['grad_norm']:.2f}/{train['grad_norm_p95']:.2f}")
        print(f"val CPM: {val['cpm']:.4f}{' <- best' if is_best else ''}, val bce: {val['bce']:.4f}, "
              f"best CPM {best_cpm:.4f} (epoch {best_epoch})")

        if bad_epochs >= ES_PATIENCE:
            print(f'early stopping at epoch {epoch}, best epoch {best_epoch}')
            break


def train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, desc):
    model.train()
    sums = {'loss': 0.0}
    n_ok, n_fail, norms = 0, 0, []
    pbar = tqdm(loader, desc=desc, leave=False, ncols=95)
    for x, y in pbar:
        x = torch.nan_to_num(x).to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type='cuda', enabled=use_amp):
            logits = model(x)
        loss, _, _ = criterion(logits, y)
        if not torch.isfinite(loss):
            n_fail += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norms.append(float(clip_grad_norm_(model.parameters(), GRAD_CLIP)))
        scaler.step(optimizer)
        scaler.update()

        sums['loss'] += loss.item()
        n_ok += 1
        pbar.set_postfix(loss=f"{sums['loss'] / n_ok:.4f}")

    out = {k: v / max(n_ok, 1) for k, v in sums.items()}
    out['grad_norm'] = float(np.mean(norms)) if norms else float('nan')
    out['grad_norm_p95'] = float(np.percentile(norms, 95)) if norms else float('nan')
    out['n_nonfinite'] = n_fail
    return out

@torch.no_grad()
def predict(model, loader, device, use_amp, desc):
    model.eval()
    logits, labels = [], []
    pbar = tqdm(loader, desc=desc, leave=False, ncols=95)
    for x, y in pbar:
        x = torch.nan_to_num(x).to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            result = model(x)
        logits.append(result.float().view(-1).cpu())
        labels.append(y.float().view(-1))
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()

def evaluate(model, loader, device, use_amp, split):
    logits, labels = predict(model, loader, device, use_amp, split)
    d = loader.dataset.df
    sens, cpm = froc(logits, d['eval_label'].to_numpy(), d['nodule_id'].to_numpy(), split)
    out = {'cpm': cpm, **{f'sens@{r:g}': float(s) for r, s in zip(FP_RATES, sens)}}
    out['bce'] = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels)))
    return out, logits

def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    for seed in SEEDS:
        print(f'\nseed {seed} ')
        try:
            main(seed, Path(OUTPUT_DIR) / f'seed_{seed}')
        finally:
            free_memory()
            if torch.cuda.is_available():
                print(f'seed {seed} done, GPU memory allocated: {torch.cuda.memory_allocated() / 2**20:.0f} MB, '
                      f'reserved: {torch.cuda.memory_reserved() / 2**20:.0f} MB')

