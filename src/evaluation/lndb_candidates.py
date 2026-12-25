"""First stage on LNDb: U-Net candidates matched to the reader contours, and Table 10. Run before eval_all.py and
lndb_retinanet.py, which read the candidates and the reference counts from LNDB_CANDIDATES.
"""
import gc
import json
import sys
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from collections import defaultdict
from pathlib import Path
from scipy import ndimage
from tqdm.auto import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1] / 'candidate detection'))
from extract_candidates import load_unet
from eval_all import (
    CAND_THR, LNDB_CANDIDATES, LNDB_DIR, OUTPUT_DIR, RESAMPLE_TOLERANCE, TARGET_Z_SPACING, load_lndb_volume
)

MASK_DIR = f"{LNDB_DIR}/masks"
NODULES_CSV = f"{LNDB_DIR}/trainNodules.csv"

# -- inference: overlapping windows are averaged with equal weights --
PATCH_SIZE = 96
STRIDE = 48
BATCH_SIZE = 8
USE_AMP = True

# -- candidates and reference standard --
THRESHOLDS = (-5, 0, 5, 10, 15, 20, 25, 30)
MIN_COMPONENT_VOXELS = 8
MIN_GT_VOXELS = 30
IGNORE_RADIUS_MM = 5.0
SAVE_EVERY = 5


# -- reference nodules and ignore regions --
def load_annotations():
    findings = pd.read_csv(NODULES_CSV)
    findings.columns = findings.columns.str.strip()
    masks_by_ct = defaultdict(list)
    for p in Path(MASK_DIR).rglob('LNDb-*_rad*.mhd'):
        ct_part, rad_part = p.stem.split('_rad')
        masks_by_ct[int(ct_part.split('-')[1])].append((int(rad_part), p))
    return findings, masks_by_ct

def add_sphere(mask, center_zyx, r_mm, spacing_xyz):
    r = r_mm / np.asarray(spacing_xyz)[::-1]
    c = np.asarray(center_zyx, dtype=float)
    lo = np.maximum(np.floor(c - r).astype(int), 0)
    hi = np.minimum(np.ceil(c + r).astype(int) + 1, mask.shape)
    if np.any(lo >= hi):
        return
    zz, yy, xx = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= (
        ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2 <= 1.0)

def is_ignored_finding(f):
    """Non-nodules, and nodules with an equivalent diameter below 3 mm or without a valid volume."""
    if int(f['Nodule']) == 0:
        return True
    if 'Volume' not in f or int(f['Nodule']) != 1:
        return False
    volume = pd.to_numeric(f['Volume'], errors='coerce')
    return not (volume > 0 and (6.0 * volume / np.pi) ** (1.0 / 3.0) >= 3.0)

def resample_mask(mask, spacing_xyz):
    factor = spacing_xyz[2] / TARGET_Z_SPACING
    if abs(factor - 1.0) <= RESAMPLE_TOLERANCE:
        return mask
    return ndimage.zoom(mask.astype(np.float32), (factor, 1.0, 1.0), order=0) > 0.5

def build_reference(image, reader_masks, findings):
    """Labelled reference volume, its counted labels with their sizes, and the ignore region, on the 1.25 mm grid."""
    spacing_xyz = np.array(image.GetSpacing())
    readers = []
    for rad_id, path in sorted(reader_masks):
        m = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.int32)
        non_nodules = findings.loc[(findings['RadID'] == rad_id) & (findings['Nodule'] == 0), 'FindingID']
        readers.append((m > 0) & ~np.isin(m, non_nodules.astype(int)))
    readers = np.stack(readers)
    gt = readers.sum(0) > len(readers) / 2.0                # majority of the readers

    ignore = readers.any(0) & ~gt
    for _, f in findings.iterrows():
        if is_ignored_finding(f):
            ix, iy, iz = image.TransformPhysicalPointToIndex((float(f['x']), float(f['y']), float(f['z'])))
            add_sphere(ignore, (iz, iy, ix), IGNORE_RADIUS_MM, spacing_xyz)

    labeled, n_labels = ndimage.label(resample_mask(gt, spacing_xyz))
    labels = np.arange(1, n_labels + 1)
    sizes = np.bincount(labeled.ravel(), minlength=n_labels + 1)[1:]
    counted = labels[sizes >= MIN_GT_VOXELS]
    ignore = resample_mask(ignore, spacing_xyz) | np.isin(labeled, labels[sizes < MIN_GT_VOXELS])
    return labeled, counted, sizes[counted - 1], ignore

def lndb_scans():
    """uid -> path of the CT"""
    return {f"LNDb-{int(p.stem.split('-')[1]):04d}": p
            for p in sorted(Path(LNDB_DIR).rglob('LNDb-*.mhd')) if '_rad' not in p.stem}


# -- U-Net candidates --
@torch.no_grad()
def predict_logit_map(model, volume, device, use_amp):
    p = PATCH_SIZE
    D, H, W = volume.shape
    volume = torch.from_numpy(np.pad(volume, [(0, max(0, p - s)) for s in volume.shape]))

    def starts(size):
        return sorted({*range(0, size - p, STRIDE), size - p})

    corners = [(d, h, w) for d in starts(volume.shape[0]) for h in starts(volume.shape[1]) for w in starts(volume.shape[2])]
    logit_sum, count = torch.zeros(volume.shape), torch.zeros(volume.shape)
    for i in range(0, len(corners), BATCH_SIZE):
        batch = corners[i:i + BATCH_SIZE]
        x = torch.stack([volume[d:d + p, h:h + p, w:w + p] for d, h, w in batch]).unsqueeze(1).to(device)
        with torch.autocast(device_type='cuda', enabled=use_amp):
            logits = model(x)
        for (d, h, w), out in zip(batch, logits.float().squeeze(1).cpu()):
            logit_sum[d:d + p, h:h + p, w:w + p] += out
            count[d:d + p, h:h + p, w:w + p] += 1.0
    return (logit_sum / count).numpy()[:D, :H, :W]

def find_candidates(logit_map, threshold, spacing_xyz, reference, counted, ignore):
    """Connected regions above the threshold. A region hits every reference nodule it overlaps; one that hits
    nothing but overlaps an ignore region is ignored."""
    labeled, _ = ndimage.label(logit_map > threshold)
    candidates = []
    for k, box in enumerate(ndimage.find_objects(labeled), 1):
        region = labeled[box] == k
        n_voxels = int(region.sum())
        if n_voxels < MIN_COMPONENT_VOXELS:
            continue
        logits = logit_map[box][region]
        centroid = np.average(np.argwhere(region), axis=0, weights=logits - threshold) + [s.start for s in box]
        gt_ids = np.intersect1d(reference[box][region], counted).tolist()
        candidates.append({
            'centroid': centroid.tolist(), 'peak_logit': float(logits.max()), 'mean_logit': float(logits.mean()),
            'voxel_count': n_voxels,
            'diameter_mm': float((n_voxels * float(np.prod(spacing_xyz)) * 3 / 4 / np.pi) ** (1/3) * 2),
            'gt_ids': gt_ids, 'ignored': not gt_ids and bool(ignore[box][region].any()),
        })
    return candidates

def process_scan(model, path, reader_masks, findings, device, use_amp):
    reference, counted, _, ignore = build_reference(sitk.ReadImage(str(path)), reader_masks, findings)
    volume, spacing_xyz = load_lndb_volume(path)
    logit_map = predict_logit_map(model, volume, device, use_amp)

    froc, saved = {}, {}
    for t in THRESHOLDS:
        cands = find_candidates(logit_map, t, spacing_xyz, reference, counted, ignore)
        froc[str(t)] = {'hit': len({g for c in cands for g in c['gt_ids']}), 'tot': len(counted),
                        'fp_official': sum(not c['gt_ids'] and not c['ignored'] for c in cands)}
        if str(t) == CAND_THR:
            saved[CAND_THR] = cands
    return {'effective_spacing_xyz': spacing_xyz.tolist(), 'froc': froc, 'candidates': saved}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and USE_AMP
    ct_files = lndb_scans()
    per_scan = {}
    if LNDB_CANDIDATES.exists():
        with open(LNDB_CANDIDATES) as f:
            per_scan = json.load(f)
    todo = [uid for uid in ct_files if uid not in per_scan]
    print(f'LNDb: {len(ct_files)} scans, {len(todo)} to go')

    if todo:
        model = load_unet()
        findings, masks_by_ct = load_annotations()
    for i, uid in enumerate(tqdm(todo, desc='LNDb scans', ncols=95), 1):
        ct_id = int(uid.split('-')[1])
        per_scan[uid] = process_scan(model, ct_files[uid], masks_by_ct[ct_id], findings[findings['LNDbID'] == ct_id],
                                     device, use_amp)
        gc.collect()
        if i % SAVE_EVERY == 0 or i == len(todo):
            with open(LNDB_CANDIDATES, 'w') as f:
                json.dump(per_scan, f)

    rows = []
    print(f"\n{'logit':>5}{'sens':>9}{'detected':>11}{'FP':>7}{'FP/scan':>9}")
    for t in THRESHOLDS:
        hit, tot, fp = (sum(rec['froc'][str(t)][k] for rec in per_scan.values()) for k in ('hit', 'tot', 'fp_official'))
        rows.append({'logit': t, 'sensitivity': hit / tot, 'detected': hit, 'FP': fp, 'fp_per_scan': fp / len(per_scan)})
        print(f'{t:>5}{hit / tot:>9.4f}{hit:>7}/{tot}{fp:>7}{fp / len(per_scan):>9.2f}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'unet_lndb.csv', index=False)


if __name__ == '__main__':
    main()
