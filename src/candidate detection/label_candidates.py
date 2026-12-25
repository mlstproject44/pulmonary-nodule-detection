"""Labels the candidates from extract_candidates.py against LUNA16 / LIDC, first match wins:
    1. nodule       inside an annotations.csv nodule                     -> positive
    2. ambiguous    inside a LIDC nodule mark < 3 mm or with < 3 readers -> not trained on, not scored
    3. non_nodule   inside an explicit LIDC non-nodule mark              -> negative
    4. background   everything else                                      -> negative
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

CANDIDATES_CSV = "/home/jovyan/vol.2/october_work/candidates.csv"
OUTPUT_CSV = "/home/jovyan/vol.2/october_work/candidates_labeled.csv"
ANNOTATIONS_CSV = "/home/jovyan/annotations.csv"
ANNOTATIONS_EXCLUDED_CSV = "/home/jovyan/annotations_excluded.csv"
LIDC_MARKS_CSV = "/home/jovyan/vol.2/lidc_marks.csv"
SPLITS_JSON = "/home/jovyan/vol.2/luna16_splits.json"

DEFAULT_DIAM_MM = 10.0                  # LUNA16 convention for marks with no recorded diameter
CAND_XYZ = ['coord_x', 'coord_y', 'coord_z']
MARK_XYZ = ['coordX', 'coordY', 'coordZ']


def load_marks():
    if Path(LIDC_MARKS_CSV).exists():
        marks = pd.read_csv(LIDC_MARKS_CSV)
    else:
        print(f'WARNING: {LIDC_MARKS_CSV} not found, using annotations_excluded.csv: '
              f'all of it becomes ambiguous, no non_nodule labels')
        exc = pd.read_csv(ANNOTATIONS_EXCLUDED_CSV)
        marks = exc[['seriesuid', *MARK_XYZ, 'diameter_mm']].assign(mark_type='nodule_lt3mm', n_readers=np.nan)

    ambiguous = (marks.mark_type == 'nodule_lt3mm') | (
        (marks.mark_type == 'nodule_ge3mm') & (marks.n_readers.fillna(0) < 3))
    return marks[ambiguous], marks[marks.mark_type == 'non_nodule']

def mark_radii(df):
    d = df['diameter_mm'].to_numpy(float)
    return np.where(np.isfinite(d) & (d > 0), d, DEFAULT_DIAM_MM) / 2.0

def by_scan(df):
    return {uid: g for uid, g in df.groupby('seriesuid', sort=False)}

def hit_index(points, centers, radii):
    """Index of the nearest sphere containing each point, or -1."""
    out = np.full(len(points), -1, dtype=int)
    tree = cKDTree(centers)
    for i, idx in enumerate(tree.query_ball_point(points, r=float(radii.max()))):
        if not idx:
            continue
        idx = np.asarray(idx)
        d = np.linalg.norm(centers[idx] - points[i], axis=1)
        inside = d < radii[idx]
        if inside.any():
            out[i] = int(idx[inside][np.argmin(d[inside])])
    return out

def label_candidates(cand, ann, ambiguous, non_nodule):
    n = len(cand)
    gt_class = np.full(n, 'background', dtype=object)
    nodule_id = np.full(n, -1, dtype=int)                       # annotations.csv row
    n_readers, matched_dist, min_dist, nearest_diam = (np.full(n, np.nan) for _ in range(4))
    ann_by, ambiguous_by, non_nodule_by = by_scan(ann), by_scan(ambiguous), by_scan(non_nodule)

    for uid, group in cand.groupby('series_uid', sort=False):
        rows = group.index.to_numpy()
        points = group[CAND_XYZ].to_numpy(float)

        if uid in ann_by:
            a = ann_by[uid]
            centers, diam = a[MARK_XYZ].to_numpy(float), a['diameter_mm'].to_numpy(float)
            hit = hit_index(points, centers, diam / 2.0)
            sel = hit >= 0
            gt_class[rows[sel]] = 'nodule'
            nodule_id[rows[sel]] = a.index.to_numpy()[hit[sel]]
            matched_dist[rows[sel]] = np.linalg.norm(centers[hit[sel]] - points[sel], axis=1)
            d = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
            nearest = d.argmin(axis=1)
            min_dist[rows] = d[np.arange(len(points)), nearest]
            nearest_diam[rows] = diam[nearest]

        for name, marks_by in (('ambiguous', ambiguous_by), ('non_nodule', non_nodule_by)):
            free = gt_class[rows] == 'background'
            if uid not in marks_by or not free.any():
                continue
            m = marks_by[uid]
            free_rows, free_points = rows[free], points[free]
            centers = m[MARK_XYZ].to_numpy(float)
            hit = hit_index(free_points, centers, mark_radii(m))
            sel = hit >= 0
            gt_class[free_rows[sel]] = name
            n_readers[free_rows[sel]] = m['n_readers'].to_numpy(float)[hit[sel]]
            matched_dist[free_rows[sel]] = np.linalg.norm(centers[hit[sel]] - free_points[sel], axis=1)

    out = cand.copy()
    # derived from ground truth: diagnostics only, never model inputs
    out['gt_class'] = gt_class
    out['nodule_id'] = nodule_id
    out['n_readers'] = n_readers
    out['matched_dist_mm'] = matched_dist
    out['min_dist_to_gt'] = min_dist
    out['nearest_gt_diam'] = nearest_diam

    out['label'] = (out.gt_class == 'nodule').astype(np.int8)
    out['in_training'] = (out.gt_class != 'ambiguous').astype(np.int8)
    out['counts_as_fp'] = out.gt_class.isin(['non_nodule', 'background']).astype(np.int8)
    out['eval_label'] = np.where(out.gt_class == 'ambiguous', np.nan, out.label.astype(float))  # NaN = ignored in FROC
    return out

def print_summary(out, ann, splits):
    print(f"\n{'gt_class':<12}{'n':>8}{'%':>7}")
    for name in ('nodule', 'ambiguous', 'non_nodule', 'background'):
        n = int((out.gt_class == name).sum())
        print(f'{name:<12}{n:>8,}{n / len(out) * 100:>6.1f}%')

    print(f"\n{'split':<6}{'scans':>6}{'cands':>8}{'/scan':>7}{'pos cands':>11}{'nodules':>9}{'reached':>9}{'recall':>8}")
    for split in ('train', 'val', 'test'):
        d, n_scans = out[out.split == split], len(splits[split])
        n_nodules = int(ann.seriesuid.isin(splits[split]).sum())
        reached = d.loc[d.nodule_id >= 0, 'nodule_id'].nunique()
        print(f'{split:<6}{n_scans:>6}{len(d):>8,}{len(d) / n_scans:>7.1f}{int(d.label.sum()):>11,}'
              f'{n_nodules:>9}{reached:>9}{reached / max(n_nodules, 1):>8.3f}')


def main():
    cand = pd.read_csv(CANDIDATES_CSV)
    ann = pd.read_csv(ANNOTATIONS_CSV)
    ambiguous, non_nodule = load_marks()
    with open(SPLITS_JSON) as f:
        splits = json.load(f)
    print(f'{len(cand):,} candidates in {cand.series_uid.nunique()} scans, {len(ann):,} nodules, '
          f'{len(ambiguous):,} ambiguous marks, {len(non_nodule):,} non-nodule marks')

    out = label_candidates(cand, ann, ambiguous, non_nodule)
    out['split'] = out.series_uid.map({uid: split for split in ('train', 'val', 'test') for uid in splits[split]})

    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f'saved {OUTPUT_CSV} ({len(out):,} rows, {len(out.columns)} columns)')
    print_summary(out, ann, splits)


if __name__ == '__main__':
    main()
