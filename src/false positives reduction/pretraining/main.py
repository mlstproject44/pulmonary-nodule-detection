"""SimMIM pre-training of the LightVT3D encoder. Run from the parent folder: python -m pretraining.main"""
import json
import torch
import numpy as np
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.nn.utils import clip_grad_norm_
from pathlib import Path
from tqdm.auto import tqdm

from pretraining.data import MaskGenerator3D, build_simmim3d_loaders
from pretraining.model import build_simmim3d

LABELED_CSV = "/home/jovyan/vol.2/october_work/candidates_labeled_fixed.csv"
PATCH_DIR = "/home/jovyan/vol.2/october_work/patches"
OUTPUT_DIR = "/home/jovyan/vol.2/october_work/vt/pretraining/ckpts"
RESUME = 'auto'

# -- model --
PATCH_SIZE = 48
IN_CHANNELS = 3
EMBED_DIM = 192
DEPTH = 4
NUM_HEADS = 6
MLP_RATIO = 4
STEM_WIDTH = None
STEM_NORM = 'batch'
STRIDE = 8
DROP_PATH = 0.1

# -- masking --
MASK_PATCH_SIZE = 8
MASK_RATIO = 0.6

# -- optimization --
EPOCHS = 100
WARMUP_EPOCHS = 10
SAVE_FREQ = 1
BATCH_SIZE = 64
NUM_WORKERS = 0
CLIP_GRADIENTS = 5.0
LR = 1e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
USE_AMP = True
SEED = 44

def config_dict():
    return {k: v for k, v in globals().items() if k.isupper()}

def build_optimizer(model, lr, weight_decay):
    skip = model.no_weight_decay()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name in skip:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}], lr=lr)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = Path(OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == 'cuda' and USE_AMP

    model_kwargs = dict(
        patch_size=(PATCH_SIZE,)*3, in_channels=IN_CHANNELS, embed_dim=EMBED_DIM, depth=DEPTH, num_heads=NUM_HEADS,
        mlp_ratio=MLP_RATIO, stem_width=STEM_WIDTH, stem_norm=STEM_NORM, stride=STRIDE, dropout_rate=0.0,
        attention_drop_rate=0.0, drop_path=DROP_PATH
    )
    model = build_simmim3d(**model_kwargs).to(device)
    enc = model.encoder

    mask_generator = MaskGenerator3D(
        input_size=PATCH_SIZE, mask_patch_size=MASK_PATCH_SIZE, model_patch_size=enc.encoder_stride,
        mask_ratio=MASK_RATIO
    )
    train_dataloader, val_dataloader = build_simmim3d_loaders(
        LABELED_CSV, PATCH_DIR, mask_generator, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )
    optimizer = build_optimizer(model, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = SequentialLR(
        optimizer, schedulers=[
            LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            CosineAnnealingLR(optimizer, T_max=EPOCHS-WARMUP_EPOCHS, eta_min=MIN_LR)
        ], milestones=[WARMUP_EPOCHS]
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_epoch, history = 0, []
    resume = str(output / 'ckpt_last.pth') if RESUME == 'auto' else RESUME
    if resume and Path(resume).exists():
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['lr_scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start_epoch, history = ck['epoch'] + 1, ck.get('history', [])
        print(f"...resuming from {resume}, epoch {ck['epoch']}")
    elif RESUME and RESUME != 'auto':
        raise FileNotFoundError(resume)

    with open(output / 'pretrain_config.json', 'w') as f:
        json.dump(config_dict(), f, default=str)

    def save(path, epoch):
        torch.save(
            {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'lr_scheduler': scheduler.state_dict(),
             'scaler': scaler.state_dict(), 'epoch': epoch, 'config': config_dict(), 'model_kwargs': model_kwargs,
             'history': history}, path
        )

    for epoch in range(start_epoch, EPOCHS):
        train = train_epoch(model, train_dataloader, optimizer, scaler, device, use_amp, f'epoch {epoch} train')
        val = evaluate(model, val_dataloader, device, use_amp, f'epoch {epoch} val')
        history.append({'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], **train, 'val_loss': val})
        scheduler.step()

        with open(output / 'log.json', 'w') as f:
            json.dump(history, f)
        save(output / 'ckpt_last.pth', epoch)
        if epoch % SAVE_FREQ == 0 or epoch == EPOCHS - 1:
            torch.save(
                {'model': model.state_dict(), 'epoch': epoch, 'model_kwargs': model_kwargs},
                output / f'ckpt_epoch_{epoch}.pth'
            )
        print(f" - epoch {epoch}/{EPOCHS} - ")
        print(f"learning rate: {history[-1]['lr']:.2e}, tr_loss: {train['loss']:.4f}, val_loss: {val:.4f}, "
              f"grad {train['grad_norm']:.2f}")


def train_epoch(model, loader, optimizer, scaler, device, use_amp, desc):
    model.train()
    total, n_ok, n_fail, norms = 0.0, 0, 0, []
    pbar = tqdm(loader, desc=desc, leave=False, ncols=95)
    for x, mask in pbar:
        x = torch.nan_to_num(x).to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.autocast(device_type='cuda', enabled=use_amp):
            loss = model(x, mask)
        if not torch.isfinite(loss):
            n_fail += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norms.append(float(clip_grad_norm_(model.parameters(), CLIP_GRADIENTS)))
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
        n_ok += 1
        pbar.set_postfix(loss=f'{total / n_ok:.4f}')
    return {'loss': total / max(n_ok, 1), 'grad_norm': float(np.mean(norms)) if norms else float('nan'),
            'n_nonfinite': n_fail}

@torch.no_grad()
def evaluate(model, loader, device, use_amp, desc):
    model.eval()
    total, count = 0.0, 0
    pbar = tqdm(loader, desc=desc, leave=False, ncols=95)
    for x, mask in pbar:
        x = torch.nan_to_num(x).to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.autocast(device_type='cuda', enabled=use_amp):
            loss = model(x, mask)
        total += loss.item() * x.size(0)
        count += x.size(0)

    return total / max(count, 1)

if __name__ == '__main__':
    main()
