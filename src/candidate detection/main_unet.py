import json
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm           # tqdm.auto opens the loader twice, which shifts the random state

from unet3d import UNet3D
from unet_dataset import get_dataloaders

PATCH_DIR = "/home/jovyan/vol.2/unet_patches_vol.2"
OUTPUT_DIR = "/home/jovyan/vol.2/U-Net/Unet v3/checkpoints"

# -- model --
INIT_FEATURES = 48
DROPOUT = 0.2
COVARIANCE_DROPOUT = 0.2

# -- data --
BATCH_SIZE = 4
NUM_WORKERS = 2
POSITIVE_WEIGHT = 0.75          # about 82% of the sampled patches contain a nodule

# -- loss --
BCE_WEIGHT = 0.20
FOCAL_WEIGHT = 0.30
DICE_WEIGHT = 0.50
SOFT_RECALL_WEIGHT = 0.15
POS_WEIGHT = 10.0
FOCAL_ALPHA = 0.85
FOCAL_GAMMA = 2.0

# -- optimization --
USE_AMP = True
LR = 1e-4
IMPORTANCE_LR = 1e-2            # channel importances of the attention gates
WEIGHT_DECAY = 1e-5
ACCUM_STEPS = 4
GRAD_CLIP = 1.0
LR_FACTOR = 0.5
LR_PATIENCE = 3
MIN_LR = 1e-6
EPOCHS = 80
ES_PATIENCE = 30

LOSSES = ('loss', 'bce', 'focal', 'dice_loss', 'soft_recall_loss')
SWEEP = np.arange(0.10, 0.91, 0.05)


def config_dict():
    return {k: v for k, v in globals().items() if k.isupper()}

def build_optimizer(model):
    importance = [p for name, p in model.named_parameters() if 'channel_importance_raw' in name]
    base = [p for name, p in model.named_parameters() if 'channel_importance_raw' not in name]
    return torch.optim.AdamW(
        [{'params': base, 'lr': LR, 'weight_decay': WEIGHT_DECAY},
         {'params': importance, 'lr': IMPORTANCE_LR, 'weight_decay': 0.0}]
    )

def total_loss(logits, target, importances):
    """Returns the total and its four terms, in the order of LOSSES."""
    pos_weight = torch.tensor([POS_WEIGHT], device=logits.device)
    bce = binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)

    # the positive weight of the focal loss grows with the mean channel importance
    mean_importance = torch.stack([imp.mean() for imp in importances]).mean().detach()
    voxel_bce = binary_cross_entropy_with_logits(
        logits, target, pos_weight=(POS_WEIGHT * (1.0 + mean_importance)).view(1), reduction='none')
    pt = torch.exp(-voxel_bce.detach())
    focal = torch.mean(FOCAL_ALPHA * (1 - pt) ** FOCAL_GAMMA * voxel_bce)

    # each term has its own sigmoid: sharing it changes the rounding of the gradients
    probs = torch.sigmoid(logits).view(-1)
    flat_target = target.view(-1)
    dice = 1 - (2. * (probs * flat_target).sum() + 1e-6) / (probs.sum() + flat_target.sum() + 1e-6)
    soft_recall = 1.0 - (torch.sigmoid(logits) * target).sum() / (target.sum() + 1e-8)

    total = BCE_WEIGHT * bce + FOCAL_WEIGHT * focal + DICE_WEIGHT * dice + SOFT_RECALL_WEIGHT * soft_recall
    return total, bce, focal, dice, soft_recall

def confusion(pred, target):
    """Voxel counts TP, FP, FN, TN."""
    target = target > 0.5
    return np.array([(pred & target).sum().item(), (pred & ~target).sum().item(),
                     (~pred & target).sum().item(), (~pred & ~target).sum().item()], dtype=np.float64)

def voxel_metrics(counts):
    tp, fp, fn, tn = (float(c) for c in counts)
    recall, precision = tp / (tp + fn + 1e-8), tp / (tp + fp + 1e-8)
    return {
        'recall': recall, 'precision': precision,
        'dice': 2 * tp / (2 * tp + fp + fn + 1e-8),
        'f2': 5 * precision * recall / (4 * precision + recall + 1e-8),
        'mcc': (tp * tn - fp * fn) / (((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5 + 1e-8),
        'specificity': tn / (tn + fp + 1e-8), 'npv': tn / (tn + fn + 1e-8),
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = Path(OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == 'cuda' and USE_AMP

    train_dataloader, val_dataloader, test_dataloader = get_dataloaders(
        PATCH_DIR, BATCH_SIZE, NUM_WORKERS, POSITIVE_WEIGHT)
    model = UNet3D(init_features=INIT_FEATURES, dropout=DROPOUT, covariance_dropout=COVARIANCE_DROPOUT).to(device)
    optimizer = build_optimizer(model)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_epoch, history = 1, []
    best_recall, best_epoch = 0.0, 0
    if (output / 'last_checkpoint.pth').exists():       # resumes the weights only, optimizer and scheduler start fresh
        ck = torch.load(output / 'last_checkpoint.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        start_epoch, history = ck['epoch'] + 1, ck['history']
        best_recall, best_epoch = max((h['val_recall'], h['epoch']) for h in history)
        print(f"...resuming after epoch {ck['epoch']}")

    for epoch in range(start_epoch, EPOCHS + 1):
        lr = optimizer.param_groups[0]['lr']
        train = train_epoch(model, train_dataloader, optimizer, scaler, device, use_amp, f'epoch {epoch} train')
        val = evaluate(model, val_dataloader, device, use_amp, f'epoch {epoch} val')
        scheduler.step(val['loss'])

        history.append({'epoch': epoch, 'lr': lr, **{f'train_{k}': v for k, v in train.items()},
                        **{f'val_{k}': v for k, v in val.items()}})
        with open(output / 'log.json', 'w') as f:
            json.dump(history, f, indent=2)

        is_best = val['recall'] > best_recall
        if is_best:
            best_recall, best_epoch = val['recall'], epoch
        checkpoint = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'history': history,
                      'config': config_dict()}
        torch.save(checkpoint, output / 'last_checkpoint.pth')
        if is_best:
            torch.save(checkpoint, output / 'best_recall.pth')

        print(f' - epoch {epoch}/{EPOCHS} - ')
        print(f"learning rate: {lr:.2e}, tr_loss: {train['loss']:.4f}, val_loss: {val['loss']:.4f}")
        print(f"val recall: {val['recall']:.4f}{' <- best' if is_best else ''}, precision: {val['precision']:.4f}, "
              f"dice: {val['dice']:.4f}, best recall {best_recall:.4f} (epoch {best_epoch})")

        if epoch - best_epoch >= ES_PATIENCE:
            print(f'early stopping at epoch {epoch}, best epoch {best_epoch}')
            break

    ck = torch.load(output / 'best_recall.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    threshold_sweep(model, val_dataloader, device, use_amp, 'val')
    threshold_sweep(model, test_dataloader, device, use_amp, 'test')


def train_epoch(model, loader, optimizer, scaler, device, use_amp, desc):
    model.train()
    sums, counts = np.zeros(len(LOSSES)), np.zeros(4)
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=desc, leave=False, ncols=95)
    for step, (x, y) in enumerate(pbar, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            logits = model(x)
            losses = total_loss(logits, y, model.channel_importances())
        scaler.scale(losses[0] / ACCUM_STEPS).backward()

        if step % ACCUM_STEPS == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        sums += [l.item() for l in losses]
        counts += confusion(torch.sigmoid(logits.detach()) > 0.5, y)
        pbar.set_postfix(loss=f'{losses[0].item():.4f}')
    return {**dict(zip(LOSSES, (sums / len(loader)).tolist())), **voxel_metrics(counts)}

@torch.no_grad()
def evaluate(model, loader, device, use_amp, desc):
    model.eval()
    sums, counts = np.zeros(len(LOSSES)), np.zeros(4)
    for x, y in tqdm(loader, desc=desc, leave=False, ncols=95):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            logits = model(x)
            losses = total_loss(logits, y, model.channel_importances())
        sums += [l.item() for l in losses]
        counts += confusion(torch.sigmoid(logits) > 0.5, y)
    return {**dict(zip(LOSSES, (sums / len(loader)).tolist())), **voxel_metrics(counts)}

@torch.no_grad()
def threshold_sweep(model, loader, device, use_amp, split):
    model.eval()
    counts = np.zeros((len(SWEEP), 4))
    for x, y in tqdm(loader, desc=f'{split} sweep', leave=False, ncols=95):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            probs = torch.sigmoid(model(x))
        counts += [confusion(probs >= t, y) for t in SWEEP.tolist()]

    rows = [voxel_metrics(c) for c in counts]
    print(f"\n{split} voxel metrics by threshold\n{'':>6}" + ''.join(f'{k:>13}' for k in rows[0]))
    for t, row in zip(SWEEP, rows):
        print(f'{t:>6.2f}' + ''.join(f'{v:>13.4f}' for v in row.values()))


if __name__ == '__main__':
    main()
