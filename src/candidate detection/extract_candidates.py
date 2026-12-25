import gc
import json
import shutil
import time
import traceback
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from pathlib import Path
from scipy import ndimage
from tqdm.auto import tqdm

from unet3d import UNet3D

UNET_CKPT = "/home/jovyan/vol.2/U-Net/Unet v3/checkpoints/best_recall.pth"
PARENCHYMA_DIR = "/home/jovyan/vol.2/segmented_lungs"
MHD_DIR = "/home/jovyan/luna16_OG"
SPLITS_JSON = "/home/jovyan/vol.2/luna16_splits.json"
OUTPUT_CSV = "/home/jovyan/vol.2/october_work/candidates.csv"
CROP_DIR = "/home/jovyan/vol.2/october_work/patches"

# -- u-net --
DEVICE = 'cuda'
INIT_FEATURES = 48
DROPOUT = 0.2
COVARIANCE_DROPOUT = 0.2

# -- inference --
PATCH_SIZE = 96
BATCH_SIZE = 8
GAUSSIAN_WINDOW = True

# -- candidates --
LOGIT_THRESHOLD = -5.0
MIN_SIZE_MM = 3.0
MAX_CANDIDATES = 1000

# -- stage-2 crops --
CROP_VOXELS = 48
CROP_SCALES_MM = (24.0, 48.0, 96.0)     # 0.5, 1.0, 2.0 mm per voxel
LOGIT_PAD = -10.0                       # fill outside the volume, below threshold
SAVE_EVERY = 100                        # checkpoint the csv every N scans


def normalize_hu(scan, hu_min=-1000, hu_max=400):
    scan = np.clip(scan, hu_min, hu_max)
    return ((scan - hu_min) / (hu_max - hu_min)).astype(np.float32)

def extract_patch_isotropic(volume, voxel_center, spacing, size_mm, out_voxels, order, cval):
    # mm offsets are converted to native voxels per axis, so a crop covers the same extent on every scan
    s_zyx = np.array(spacing[::-1], dtype=np.float64)
    center = np.asarray(voxel_center, dtype=np.float64)
    step_mm = size_mm / out_voxels
    offsets_mm = (np.arange(out_voxels, dtype=np.float64) - (out_voxels - 1) / 2.0) * step_mm
    axes = [center[axis] + offsets_mm / s_zyx[axis] for axis in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing='ij'), axis=0)
    # prefilter=False: no spline-filtering of the whole volume per call
    return ndimage.map_coordinates(
        volume, coords, order=order, mode='constant', cval=cval, prefilter=False
    ).astype(np.float32)

def extract_multiscale_patch(volume, voxel_center, spacing, order=1, cval=0.0):
    return np.stack([
        extract_patch_isotropic(volume, voxel_center, spacing, size_mm, CROP_VOXELS, order, cval)
        for size_mm in CROP_SCALES_MM
    ])

def window_weight(patch_size, sigma_scale=0.125):
    # tapers toward the patch edges so overlapping tiles blend; floored so corner voxels keep a usable weight
    sigma = patch_size * sigma_scale
    axis = np.arange(patch_size) - (patch_size - 1) / 2.0
    g = np.exp(-(axis ** 2) / (2 * sigma ** 2))
    w = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return np.maximum(w / np.max(w), 1e-3).astype(np.float32)

def predict_logit_map(model, scan):
    p, stride = PATCH_SIZE, PATCH_SIZE // 2
    D, H, W = scan.shape
    scan = np.pad(scan, [(0, max(0, p - s)) for s in scan.shape], mode='constant', constant_values=0.0)

    def starts(size):
        last = size - p
        return sorted(set(range(0, last, stride)) | {last})

    corners = [(d, h, w) for d in starts(scan.shape[0]) for h in starts(scan.shape[1]) for w in starts(scan.shape[2])]
    weight = window_weight(p) if GAUSSIAN_WINDOW else np.ones((p,) * 3, np.float32)
    logit_sum = np.zeros(scan.shape, np.float32)
    weight_sum = np.zeros(scan.shape, np.float32)

    with torch.inference_mode():
        for i in range(0, len(corners), BATCH_SIZE):
            batch = corners[i:i + BATCH_SIZE]
            x = np.stack([scan[d:d + p, h:h + p, w:w + p] for d, h, w in batch])
            logits = model(torch.from_numpy(x).unsqueeze(1).to(DEVICE))
            logits = logits.squeeze(1).float().cpu().numpy()
            for (d, h, w), out in zip(batch, logits):
                logit_sum[d:d + p, h:h + p, w:w + p] += out * weight
                weight_sum[d:d + p, h:h + p, w:w + p] += weight

    return (logit_sum / np.maximum(weight_sum, 1e-6))[:D, :H, :W]

def component_features(logit_map, mask, spacing):
    s_zyx = np.array(spacing[::-1], dtype=np.float64)
    coords = np.argwhere(mask)              # (N, 3)
    logits = logit_map[mask]

    # weights are height above threshold: raw logits are mixed-sign and would not give a centroid
    weight = np.clip(logits - LOGIT_THRESHOLD, 0.0, None)
    if float(np.sum(weight)) <= 0.0:
        centroid = np.mean(coords, axis=0)
    else:
        centroid = np.average(coords, weights=weight, axis=0)

    # sphere: lam1 ~ lam2 ~ lam3, tube: lam1 >> lam2 ~ lam3, sheet: lam1 ~ lam2 >> lam3
    if len(coords) >= 4:
        eigenvals, eigenvecs = np.linalg.eigh(np.cov((coords * s_zyx).T))
        order = np.argsort(eigenvals)[::-1]
        lam = np.sqrt(np.clip(eigenvals[order], 0.0, None))
        axis_long = eigenvecs[:, order[0]]                      # (z, y, x)
        if axis_long[np.argmax(np.abs(axis_long))] < 0:         # eigenvector sign is arbitrary, pin it
            axis_long = -axis_long
    else:
        lam = np.zeros(3)
        axis_long = np.array([1.0, 0.0, 0.0])

    return centroid, {
        'peak_logit': float(np.max(logits)), 'mean_logit': float(np.mean(logits)),
        'lambda1_mm': float(lam[0]), 'lambda2_mm': float(lam[1]), 'lambda3_mm': float(lam[2]),
        'axis1_z': float(axis_long[0]), 'axis1_y': float(axis_long[1]), 'axis1_x': float(axis_long[2]),
    }

def extract_components(logit_map, spacing):
    """Candidates as (label, features) pairs, and the label volume they were cut from."""
    labeled, n_labels = ndimage.label(logit_map > LOGIT_THRESHOLD)
    if n_labels == 0:
        return [], labeled

    sizes = np.bincount(np.ravel(labeled))[1:]
    diameters = (sizes * float(np.prod(spacing)) * 3 / 4 / np.pi) ** (1/3) * 2
    keep = np.flatnonzero(diameters >= MIN_SIZE_MM) + 1         # labels are 1-based
    boxes = ndimage.find_objects(labeled)

    if len(keep) > MAX_CANDIDATES:
        # ranked by peak: the mean of a large component is dragged down by its boundary voxels
        peaks = np.array([np.max(logit_map[boxes[k - 1]][labeled[boxes[k - 1]] == k]) for k in keep])
        keep = keep[np.argsort(-peaks)[:MAX_CANDIDATES]]

    candidates = []
    for k in keep:
        box = boxes[k - 1]
        centroid, features = component_features(logit_map[box], labeled[box] == k, spacing)
        z, y, x = centroid + np.array([s.start for s in box])
        features.update(voxel_z=float(z), voxel_y=float(y), voxel_x=float(x), diameter_mm=float(diameters[k - 1]))
        candidates.append((int(k), features))
    return candidates, labeled

def process_scan(model, parenchyma_path, mhd_path, uid, crop_dir):
    scan = normalize_hu(np.load(parenchyma_path).astype(np.float32))
    image = sitk.ReadImage(str(mhd_path))
    origin, spacing = np.array(image.GetOrigin()), np.array(image.GetSpacing())     # (x, y, z)
    del image

    logit_map = predict_logit_map(model, scan)
    candidates, labeled = extract_components(logit_map, spacing)
    gc.collect()
    torch.cuda.empty_cache()

    rows = []
    for i, (label, features) in enumerate(candidates):
        center = (features['voxel_z'], features['voxel_y'], features['voxel_x'])
        hu = extract_multiscale_patch(scan, center, spacing)                        # 0 = -1000 HU
        logit = extract_multiscale_patch(logit_map, center, spacing, cval=LOGIT_PAD)
        mask = extract_multiscale_patch(labeled, center, spacing, order=0) == label     # order=0 keeps labels intact
        crop = np.concatenate([hu, logit, mask.astype(np.float32)], axis=0)         # (3 * n_scales, 48, 48, 48)

        crop_file = f'{uid}_cand{i:04d}.npy'
        np.save(crop_dir / crop_file, crop.astype(np.float16))
        rows.append({
            **features, 'series_uid': uid,
            'coord_x': float(origin[0] + spacing[0] * features['voxel_x']),
            'coord_y': float(origin[1] + spacing[1] * features['voxel_y']),
            'coord_z': float(origin[2] + spacing[2] * features['voxel_z']),
            'spacing_x': float(spacing[0]), 'spacing_y': float(spacing[1]), 'spacing_z': float(spacing[2]),
            'crop_file': crop_file,
        })
    return rows


def build_scan_index():
    with open(SPLITS_JSON) as f:
        uid_to_subset = json.load(f)['uid_to_subset']

    index, missing = {}, []
    for uid, subset in uid_to_subset.items():
        parenchyma = Path(PARENCHYMA_DIR) / f'subset{subset}' / f'{uid}_parenchyma.npy'
        mhd = Path(MHD_DIR) / f'subset{subset}' / f'{uid}.mhd'
        if parenchyma.exists() and mhd.exists():
            index[uid] = (parenchyma, mhd)
        else:
            missing.append(uid)

    print(f'{len(index)}/{len(uid_to_subset)} scans found on disk')
    if missing:
        print(f'missing files for {len(missing)} scans, first 5: {missing[:5]}')
    return index

def load_unet():
    model = UNet3D(
        init_features=INIT_FEATURES, dropout=DROPOUT, covariance_dropout=COVARIANCE_DROPOUT
    )
    ck = torch.load(UNET_CKPT, map_location='cpu')
    model.load_state_dict(ck['model_state_dict'])
    print(f"loaded u-net from {UNET_CKPT} (epoch {ck.get('epoch', '?')})")
    return model.eval().to(DEVICE)

def check_crop_dir(crop_dir):
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_mb = 3 * len(CROP_SCALES_MM) * CROP_VOXELS ** 3 * np.dtype(np.float16).itemsize / 1e6
    print(f'{crop_mb:.1f} MB per crop, {shutil.disk_usage(crop_dir).free / 1e9:.0f} GB free')
    existing = len(list(crop_dir.glob('*.npy')))
    if existing:
        print(f'WARNING: {existing} crops already in {crop_dir}, use an empty directory unless resuming the same run')


def main():
    crop_dir = Path(CROP_DIR)
    index = build_scan_index()
    check_crop_dir(crop_dir)
    model = load_unet()

    rows, done = [], set()
    if Path(OUTPUT_CSV).exists():
        previous = pd.read_csv(OUTPUT_CSV)
        rows, done = previous.to_dict('records'), set(previous['series_uid'])
        print(f'...resuming from {OUTPUT_CSV}, {len(done)} scans done')
    todo = [uid for uid in sorted(index) if uid not in done]

    times, failed = [], []
    pbar = tqdm(todo, desc='scans', ncols=95)
    for i, uid in enumerate(pbar, 1):
        t0 = time.time()
        try:
            rows.extend(process_scan(model, *index[uid], uid, crop_dir))
        except Exception:
            failed.append(uid)
            tqdm.write(f'failed on {uid}')
            traceback.print_exc()
            continue
        times.append(time.time() - t0)
        pbar.set_postfix(cands=len(rows), s_per_scan=f'{np.mean(times[-20:]):.1f}', failed=len(failed))
        if i % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

    candidates = pd.DataFrame(rows)
    candidates.to_csv(OUTPUT_CSV, index=False)
    print(f"{len(times)} scans processed, {len(candidates):,} candidates in total "
          f"({len(candidates) / max(candidates['series_uid'].nunique(), 1):.1f}/scan), saved to {OUTPUT_CSV}")
    if failed:
        print(f'failed on {len(failed)} scans: {failed}')


if __name__ == '__main__':
    main()
