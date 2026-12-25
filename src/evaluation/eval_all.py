"""Second-stage results of the paper: LUNA16 test set (Tables 6, 7, 9) and LNDb (Table 11, without MONAI RetinaNet)."""
import gc
import json
import sys
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from itertools import combinations
from pathlib import Path
from scipy.ndimage import map_coordinates, zoom
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

SRC = Path(__file__).resolve().parents[1]
sys.path += [str(SRC / 'false positives reduction'), str(SRC / 'data processing')]
import resnet18_halved
from lung_segmentation import segment_lung_parenchyma
from lightvt3d import LightVT3D
from dataset import PatchDataset
from main_vit import froc, FP_RATES, N_NODULES, N_SCANS

CKPT_ROOT = Path("/home/jovyan/vol.2/october_work/vt")
OUTPUT_DIR = CKPT_ROOT / 'eval_paper'
LNDB_DIR = "/home/jovyan/vol.2/U-Net/external_testing_lndb/raw"
LNDB_CANDIDATES = CKPT_ROOT / 'lndb_results_v2.json'        # U-Net candidates and their labels
LNDB_SCORES = CKPT_ROOT / 'lndb_results_fpr.json'           # + second-stage scores, resumes from here

# -- models: mean TTA logit over the seeds, ensemble = mean of the two percentile ranks --
SEEDS = (0, 24, 44)
SCRATCH, SIMMIM, RESNET = 'LightVT3D (scratch)', 'LightVT3D (SimMIM)', 'ResNet-18'
UNET, ENSEMBLE, ENSEMBLE_SCRATCH = 'U-Net logit only', 'Ensemble', 'Ensemble (scratch)'
RUN_DIRS = {SIMMIM: 'ckpts_scratch_vol2', SCRATCH: 'ckpts_scratch_vol2_nopretraining', RESNET: 'ckpts_resnet'}
FLIPS = [dims for k in range(4) for dims in combinations((2, 3, 4), k)]
BATCH_SIZE = 64
USE_AMP = True

# -- bootstrap over scans --
N_BOOT = 2000
BOOT_SEED = 0
TEST_PAIRS = [(SIMMIM, SCRATCH), (SIMMIM, RESNET), (ENSEMBLE, RESNET), (ENSEMBLE, SIMMIM), (ENSEMBLE, ENSEMBLE_SCRATCH)]
LNDB_PAIRS = [(ENSEMBLE, RESNET), (ENSEMBLE, SIMMIM)]

# -- LNDb --
CAND_THR = '-5'                                             # U-Net logit threshold of the candidates
LNDB_KEYS = {SIMMIM: 'vit', RESNET: 'resnet'}               # score name prefix in LNDB_SCORES
HU_MIN, HU_MAX = -1000.0, 400.0
TARGET_Z_SPACING = 1.25
RESAMPLE_TOLERANCE = 0.05
CROP_VOXELS = 48
CROP_SCALES_MM = (24.0, 48.0, 96.0)
SAVE_EVERY = 5


def load_model(name, seed, device):
    ck = torch.load(CKPT_ROOT / RUN_DIRS[name] / f'seed_{seed}' / 'ckpt_best.pth', map_location='cpu', weights_only=False)
    cfg = ck['config']
    if name == RESNET:
        model = getattr(resnet18_halved, cfg['ARCH'])(
            in_channels=cfg['IN_CHANNELS'], base_channels=cfg['BASE_CHANNELS'], num_groups=cfg['NUM_GROUPS'],
            dropout=cfg['DROPOUT'], drop_path_max=cfg['DROP_PATH']
        )
    else:
        model = LightVT3D(
            in_chans=cfg['IN_CHANNELS'], img_size=cfg['PATCH_SIZE'], pool=cfg['POOL'], embed_dim=cfg['EMBED_DIM'],
            num_heads=cfg['NUM_HEADS'], depth=cfg['DEPTH'], stem_width=cfg['STEM_WIDTH'], stem_norm=cfg['STEM_NORM']
        )
    model.load_state_dict(ck['model'])
    print(f"{name} seed {seed}: epoch {ck['epoch']}, best val CPM {ck['best'][0]:.4f}")
    return model.to(device).eval(), cfg

@torch.no_grad()
def predict_flips(model, x, device, use_amp):
    """(8, B) logits, one row per flip."""
    x = torch.nan_to_num(x).to(device, non_blocking=True)
    with torch.autocast(device_type='cuda', enabled=use_amp):
        return torch.stack([model(torch.flip(x, dims) if dims else x).float().view(-1) for dims in FLIPS]).cpu()

def ci(boot):
    return np.percentile(boot, [2.5, 97.5])

def p_two_sided(diff):
    return min(max(2 * min((diff <= 0).mean(), (diff >= 0).mean()), 1 / len(diff)), 1.0)

def report(title, results, pairs, prefix):
    """results: name -> (CPM, sensitivities, bootstrap CPMs)"""
    print(f'\n{title}')
    print(f"{'model':<22}" + ''.join(f'{r:>7g}' for r in FP_RATES) + f"{'CPM':>8}{'95% CI':>18}")
    rows, pair_rows = [], []
    for name, (cpm, sens, boot) in results.items():
        lo, hi = ci(boot)
        print(f'{name:<22}' + ''.join(f'{s:>7.3f}' for s in sens) + f'{cpm:>8.4f}    [{lo:.3f}, {hi:.3f}]')
        rows.append({'model': name, **{f'sens@{r:g}': float(s) for r, s in zip(FP_RATES, sens)},
                     'CPM': cpm, 'CI_low': lo, 'CI_high': hi})
    print()
    for a, b in pairs:
        diff = results[a][2] - results[b][2]
        point, (lo, hi), p = results[a][0] - results[b][0], ci(diff), p_two_sided(diff)
        print(f'{a} - {b}: {point:+.4f}  [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}')
        pair_rows.append({'A': a, 'B': b, 'diff': point, 'CI_low': lo, 'CI_high': hi, 'p': p})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f'{prefix}_cpm.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(OUTPUT_DIR / f'{prefix}_paired.csv', index=False)


# -- LUNA16 test set --
def cpm_of(d, score):
    return froc(np.asarray(score), d['eval_label'].to_numpy(), d['nodule_id'].to_numpy(), 'test')

def bootstrap_cpm(d, scores, rng):
    """CPM per bootstrap sample of scans, the same samples for every score (so differences are paired).
    Nodules no candidate reaches keep their share of the denominator."""
    keep = d['eval_label'].notna().to_numpy()
    y = d['eval_label'].to_numpy()[keep] == 1
    codes = pd.factorize(d['nodule_id'][keep])[0]
    uid = d['series_uid'].to_numpy()[keep]
    scans = list(pd.Series(uid).groupby(uid).indices.values())          # candidate positions per scan
    per_reached = N_NODULES['test'] / len(np.unique(codes[y]))
    s_all = {k: np.asarray(v)[keep] for k, v in scores.items()}
    out = {k: [] for k in scores}

    for _ in range(N_BOOT):
        pick = rng.integers(0, len(scans), len(scans))
        idx = np.concatenate([scans[i] for i in pick])
        copy = np.repeat(np.arange(len(pick)), [len(scans[i]) for i in pick])
        nid = np.where(codes[idx] >= 0, codes[idx] + copy * (codes.max() + 1), -1)   # a scan drawn twice = new nodules
        n_nod = len(np.unique(nid[y[idx]])) * per_reached
        if n_nod == 0:
            continue
        for k, s in s_all.items():
            o = np.argsort(-s[idx], kind='mergesort')
            yo, no = y[idx][o], nid[o]
            first = np.zeros(len(yo), dtype=bool)
            pos = np.flatnonzero(yo)
            first[pos[np.unique(no[pos], return_index=True)[1]]] = True
            cfp, cfound = np.cumsum(~yo), np.cumsum(first)
            sens = [cfound[cfp <= np.floor(r * N_SCANS['test'])][-1] / n_nod for r in FP_RATES]
            out[k].append(np.mean(sens))
    return {k: np.array(v) for k, v in out.items()}

def evaluate_test(device, use_amp):
    d, loader, data_cfg = None, None, None
    for name in RUN_DIRS:
        for seed in SEEDS:
            model, cfg = load_model(name, seed, device)
            if d is None:
                data_cfg = (str(cfg['LABELED_CSV']), str(cfg['PATCH_DIR']))
                ds = PatchDataset(cfg['LABELED_CSV'], 'test', cfg['PATCH_DIR'], None, 0, None)
                loader = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                val = PatchDataset(cfg['LABELED_CSV'], 'val', cfg['PATCH_DIR'], None, 0, None).df
                d = ds.df.copy()
            elif (str(cfg['LABELED_CSV']), str(cfg['PATCH_DIR'])) != data_cfg:
                raise ValueError(f'{name} seed {seed} was trained on different data')
            logits = [predict_flips(model, x, device, use_amp) for x, _ in tqdm(loader, leave=False, ncols=95)]
            d[f'{name} s{seed}'] = torch.cat(logits, dim=1).numpy().mean(0)
            del model
            torch.cuda.empty_cache()

    scores = {UNET: d['mean_logit']}
    for name in (SCRATCH, SIMMIM, RESNET):
        d[name] = d[[f'{name} s{s}' for s in SEEDS]].mean(axis=1)
        scores[name] = d[name]
    for name, vit in ((ENSEMBLE, SIMMIM), (ENSEMBLE_SCRATCH, SCRATCH)):
        scores[name] = 0.5 * d[vit].rank(pct=True) + 0.5 * d[RESNET].rank(pct=True)
    d.to_csv(OUTPUT_DIR / 'test_scores.csv', index=False)

    # the published intervals were drawn after a bootstrap of the val scans from the same generator: skip those draws
    rng = np.random.default_rng(BOOT_SEED)
    n_val = val.loc[val['eval_label'].notna(), 'series_uid'].nunique()
    for _ in range(N_BOOT):
        rng.integers(0, n_val, n_val)
    boot = bootstrap_cpm(d, scores, rng)

    results = {}
    for name, s in scores.items():
        sens, cpm = cpm_of(d, s)
        results[name] = (cpm, sens, boot[name])
    report(f"LUNA16 test set ({N_SCANS['test']} scans, {N_NODULES['test']} nodules)", results, TEST_PAIRS, 'test')

    print('\nsingle-seed CPM, mean +/- sd')
    for name in (SCRATCH, SIMMIM):
        c = np.array([cpm_of(d, d[f'{name} s{s}'])[1] for s in SEEDS])
        print(f"{name:<22}{c.mean():.4f} +/- {c.std(ddof=1):.4f}   ({', '.join(f'{x:.4f}' for x in c)})")


# -- LNDb: U-Net candidates are read from LNDB_CANDIDATES, crops are cut from the same resampled volume --
def multiscale_crop(volume, center_zyx, spacing_xyz):
    s_zyx = np.array(spacing_xyz, dtype=np.float64)[::-1]
    center = np.asarray(center_zyx, dtype=np.float64)
    out = []
    for size_mm in CROP_SCALES_MM:
        offsets_mm = (np.arange(CROP_VOXELS) - (CROP_VOXELS - 1) / 2.0) * (size_mm / CROP_VOXELS)
        coords = np.stack(np.meshgrid(*[center[a] + offsets_mm / s_zyx[a] for a in range(3)], indexing='ij'))
        out.append(map_coordinates(volume, coords, order=1, mode='constant', cval=0.0, prefilter=False))
    return np.stack(out).astype(np.float32)

def load_lndb_volume(path, stored_spacing=None):
    image = sitk.ReadImage(str(path))
    volume = sitk.GetArrayFromImage(image).astype(np.float32)
    spacing_xyz = np.array(image.GetSpacing())
    parenchyma = segment_lung_parenchyma(volume)
    factor = spacing_xyz[2] / TARGET_Z_SPACING
    if abs(factor - 1.0) > RESAMPLE_TOLERANCE:
        parenchyma = zoom(parenchyma, (factor, 1.0, 1.0), order=1)
    spacing_xyz = (np.array(volume.shape) * spacing_xyz[::-1] / np.array(parenchyma.shape))[::-1]
    if stored_spacing is not None and not np.allclose(spacing_xyz, stored_spacing, rtol=1e-6):
        raise RuntimeError(f'{path}: spacing {spacing_xyz} != stored {stored_spacing}')
    return ((np.clip(parenchyma, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32), spacing_xyz

def score_lndb(device, use_amp):
    """Adds the second-stage scores to every LNDb candidate, resumable."""
    with open(LNDB_CANDIDATES) as f:
        per_scan = json.load(f)
    if LNDB_SCORES.exists():
        with open(LNDB_SCORES) as f:
            per_scan.update(json.load(f))

    keys = {f'{prefix}_s{s}' for prefix in LNDB_KEYS.values() for s in SEEDS}

    def scored(rec):
        return all(keys <= set(c) for c in rec['candidates'][CAND_THR])

    todo = [uid for uid, rec in per_scan.items() if not scored(rec)]
    print(f'\nLNDb: {len(per_scan)} scans, {len(todo)} to score')
    if not todo:
        return per_scan

    models = {f'{prefix}_s{s}': load_model(name, s, device)[0] for name, prefix in LNDB_KEYS.items() for s in SEEDS}
    ct_files = {f"LNDb-{int(p.stem.split('-')[1]):04d}": p
                for p in Path(LNDB_DIR).rglob('LNDb-*.mhd') if '_rad' not in p.stem}
    for i, uid in enumerate(tqdm(todo, desc='LNDb scans', ncols=95), 1):
        rec = per_scan[uid]
        volume, spacing_xyz = load_lndb_volume(ct_files[uid], rec['effective_spacing_xyz'])
        cands = rec['candidates'][CAND_THR]
        crops = torch.from_numpy(np.stack([multiscale_crop(volume, c['centroid'], spacing_xyz) for c in cands]))
        for key, model in models.items():
            logits = torch.cat([predict_flips(model, x, device, use_amp).mean(0) for x in crops.split(BATCH_SIZE)])
            for c, logit in zip(cands, logits.numpy()):
                c[key] = float(logit)
        del volume, crops
        gc.collect()
        if i % SAVE_EVERY == 0 or i == len(todo):
            with open(LNDB_SCORES, 'w') as f:
                json.dump({u: r for u, r in per_scan.items() if scored(r)}, f)
    return per_scan

def lndb_table(per_scan):
    score_keys = {name: [f'{prefix}_s{s}' for s in SEEDS] for name, prefix in LNDB_KEYS.items()}
    df = pd.DataFrame([
        {'uid': uid, 'ignored': c['ignored'], 'nodules': [f'{uid}:{g}' for g in c['gt_ids']], UNET: c['mean_logit'],
         **{k: c[k] for ks in score_keys.values() for k in ks}}
        for uid, rec in per_scan.items() for c in rec['candidates'][CAND_THR]
    ])
    df['is_nodule'] = df['nodules'].map(len) > 0
    for name, ks in score_keys.items():
        df[name] = df[ks].mean(axis=1)
    df[ENSEMBLE] = 0.5 * df[SIMMIM].rank(pct=True) + 0.5 * df[RESNET].rank(pct=True)
    return df

def lndb_cpm(scores, is_nod, keys, n_scans, n_nod):
    o = np.argsort(-scores, kind='mergesort')
    is_nod, keys = is_nod[o], keys[o]
    cfp = np.cumsum(~is_nod)
    first = np.zeros(len(o), dtype=np.int64)
    pos = np.flatnonzero(is_nod)
    first[pos[np.unique(keys[pos], return_index=True)[1]]] = 1
    cfound = np.cumsum(first)
    last = np.searchsorted(cfp, np.floor(np.array(FP_RATES) * n_scans), side='right') - 1
    sens = np.where(last >= 0, cfound[np.maximum(last, 0)], 0) / max(n_nod, 1)
    return sens.mean(), sens

def lndb_froc(df, names, n_by_scan):
    """name -> (CPM, sensitivities, bootstrap CPMs), the same scan samples for every score."""
    uids = sorted(n_by_scan)
    d = df.explode('nodules').reset_index(drop=True)                    # a candidate on 2 nodules -> 2 rows
    scan = d.uid.map({u: i for i, u in enumerate(uids)}).to_numpy()
    nodule_keys = {n: i for i, n in enumerate(sorted(set(d.nodules.dropna())))}
    nid = d.nodules.map(nodule_keys).fillna(-1).to_numpy(np.int64)
    is_nod = d.is_nodule.to_numpy(bool)
    by_scan = [np.flatnonzero(scan == i) for i in range(len(uids))]
    n_nod = np.array([n_by_scan[u] for u in uids])
    scores = {name: d[name].to_numpy() for name in names}

    def sample_cpm(pick):
        parts = [by_scan[i] for i in pick]
        idx = np.concatenate(parts)
        keys = np.repeat(np.arange(len(pick)), [len(q) for q in parts]) * 1_000_000 + nid[idx]
        return {k: lndb_cpm(s[idx], is_nod[idx], keys, len(pick), n_nod[pick].sum()) for k, s in scores.items()}

    rng = np.random.default_rng(BOOT_SEED)
    point = sample_cpm(np.arange(len(uids)))
    boot = [sample_cpm(rng.integers(0, len(uids), len(uids))) for _ in range(N_BOOT)]
    return {k: (*point[k], np.array([b[k][0] for b in boot])) for k in names}

def evaluate_lndb(device, use_amp):
    per_scan = score_lndb(device, use_amp)
    n_by_scan = {uid: rec['froc'][CAND_THR]['tot'] for uid, rec in per_scan.items()}
    n_nodules = sum(n_by_scan.values())
    df = lndb_table(per_scan)
    n_reached = df.nodules.explode().nunique()
    print(f'{len(df)} candidates, {n_reached}/{n_nodules} nodules reached (max CPM {n_reached / n_nodules:.4f})')
    results = lndb_froc(df[~df.ignored], (UNET, SIMMIM, RESNET, ENSEMBLE), n_by_scan)
    report(f'LNDb ({len(per_scan)} scans, {n_nodules} nodules)', results, LNDB_PAIRS, 'lndb')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and USE_AMP
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluate_test(device, use_amp)
    gc.collect()
    evaluate_lndb(device, use_amp)


if __name__ == '__main__':
    main()
