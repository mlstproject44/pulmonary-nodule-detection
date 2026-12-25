"""First-stage results of the paper on the LUNA16 test set (Tables 4 and 5), from the corrected candidate labels."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

LABELED_CSV = "/home/jovyan/vol.2/october_work/candidates_labeled_fixed.csv"
ANNOTATIONS_CSV = "/home/jovyan/annotations.csv"
SPLITS_JSON = "/home/jovyan/vol.2/luna16_splits.json"
OUTPUT_DIR = Path("/home/jovyan/vol.2/october_work/vt/eval_paper")

THRESHOLDS = (-5, 0, 5, 10, 15, 20, 25, 30)                 # on the peak logit, candidates are extracted once at -5
SIZE_BINS = (0, 100, 500, 2000, np.inf)                     # sphere volume of the nodule, in voxels of its scan
SIZE_NAMES = ('<100', '100-500', '500-2000', '>2000')


def wilson_ci(hits, n, z=1.959964):
    p = hits / n
    center = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return center - half, center + half

def nodule_sizes(nodules, cand):
    spacing = cand.groupby('series_uid')[['spacing_x', 'spacing_y', 'spacing_z']].first()
    voxel_mm3 = nodules.seriesuid.map(spacing.prod(axis=1))
    volume = np.pi / 6 * nodules.diameter_mm ** 3 / voxel_mm3
    return pd.cut(volume, SIZE_BINS, right=False, labels=SIZE_NAMES)


def main():
    with open(SPLITS_JSON) as f:
        scans = json.load(f)['test']
    cand = pd.read_csv(LABELED_CSV)
    cand = cand[cand.series_uid.isin(scans)]
    nodules = pd.read_csv(ANNOTATIONS_CSV)                  # row index = nodule_id
    nodules = nodules[nodules.seriesuid.isin(scans)]
    sizes = nodule_sizes(nodules, cand)
    n_by_size = sizes.value_counts(sort=False)

    rows = []
    for t in THRESHOLDS:
        kept = cand[cand.peak_logit > t]
        found = nodules.index.isin(kept.nodule_id[kept.gt_class == 'nodule'])
        lo, hi = wilson_ci(found.sum(), len(nodules))
        rows.append({'logit': t, 'sensitivity': found.mean(), 'CI_low': lo, 'CI_high': hi, 'detected': found.sum(),
                     'cand_per_scan': len(kept) / len(scans),
                     'fp_per_scan': (kept.gt_class == 'background').sum() / len(scans),
                     **pd.Series(found).groupby(sizes.array, observed=False).mean().to_dict()})
    table = pd.DataFrame(rows)

    print(f'LUNA16 test set ({len(scans)} scans, {len(nodules)} nodules)')
    print(f"{'logit':>5}{'sens':>9}{'95% CI':>18}{'detected':>11}{'cand/scan':>11}{'FP/scan':>9}   "
          + ''.join(f'{f"{name} ({n_by_size[name]})":>16}' for name in SIZE_NAMES))
    for _, r in table.iterrows():
        print(f"{r.logit:>5.0f}{r.sensitivity:>9.4f}    [{r.CI_low:.3f}, {r.CI_high:.3f}]{r.detected:>7.0f}/{len(nodules)}"
              f'{r.cand_per_scan:>11.1f}{r.fp_per_scan:>9.1f}   ' + ''.join(f'{r[name]:>16.3f}' for name in SIZE_NAMES))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / 'unet_test.csv', index=False)


if __name__ == '__main__':
    main()
