"""Corrects the labels of the flipped scans and applies the LUNA16 evaluation rule. Run after label_candidates.py.
extract_candidates.py ignores the scan direction, so in scans with direction (-1, -1, 1) the world x and y of the
candidates are mirrored about the origin. Crops are cut in voxel space and are not affected.
"""
import numpy as np
import pandas as pd
import SimpleITK as sitk
from pathlib import Path

from label_candidates import (
    ANNOTATIONS_CSV, ANNOTATIONS_EXCLUDED_CSV, CAND_XYZ, MARK_XYZ, OUTPUT_CSV as LABELED_CSV, by_scan, hit_index, mark_radii
)

MHD_DIR = "/home/jovyan/luna16_OG"
FIXED_CSV = "/home/jovyan/vol.2/october_work/candidates_labeled_fixed.csv"


def find_flipped_scans():
    flipped = set()
    reader = sitk.ImageFileReader()
    for path in Path(MHD_DIR).glob('subset*/*.mhd'):
        reader.SetFileName(str(path))
        reader.ReadImageInformation()                       # header only
        direction = np.array(reader.GetDirection()).reshape(3, 3)
        if np.allclose(direction, np.diag([-1, -1, 1])):
            flipped.add(path.stem)
        elif not np.allclose(direction, np.eye(3)):
            raise ValueError(f'{path.stem}: unexpected direction {direction.tolist()}')
    return flipped

def relabel_scan(df, rows, nodules, excluded):
    """Unflips the candidates of one scan and labels them again: nodule, excluded finding or background."""
    voxel, spacing = (df.loc[rows, [f'{name}_{a}' for a in 'xy']].to_numpy() for name in ('voxel', 'spacing'))
    df.loc[rows, CAND_XYZ[:2]] = df.loc[rows, CAND_XYZ[:2]].to_numpy() - 2 * spacing * voxel
    points = df.loc[rows, CAND_XYZ].to_numpy(float)
    df.loc[rows, 'gt_class'] = 'background'
    df.loc[rows, ['nodule_id', 'n_readers', 'matched_dist_mm']] = np.nan

    if excluded is not None:
        hit = hit_index(points, excluded[MARK_XYZ].to_numpy(float), mark_radii(excluded))
        df.loc[rows[hit >= 0], 'gt_class'] = 'excluded_after_flip_fix'
    if nodules is not None:
        centers, diam = nodules[MARK_XYZ].to_numpy(float), nodules['diameter_mm'].to_numpy(float)
        dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
        nearest = dist.argmin(axis=1)
        df.loc[rows, 'min_dist_to_gt'] = dist[np.arange(len(rows)), nearest]
        df.loc[rows, 'nearest_gt_diam'] = diam[nearest]
        hit = hit_index(points, centers, diam / 2.0)
        sel = hit >= 0
        df.loc[rows[sel], 'gt_class'] = 'nodule'
        df.loc[rows[sel], 'nodule_id'] = nodules.index.to_numpy()[hit[sel]]
        df.loc[rows[sel], 'matched_dist_mm'] = dist[sel, hit[sel]]


def main():
    df = pd.read_csv(LABELED_CSV).astype({'nodule_id': float})
    ann_by, excluded_by = by_scan(pd.read_csv(ANNOTATIONS_CSV)), by_scan(pd.read_csv(ANNOTATIONS_EXCLUDED_CSV))
    flipped = sorted(find_flipped_scans() & set(df.series_uid))
    for uid in flipped:
        relabel_scan(df, df.index[df.series_uid == uid].to_numpy(), ann_by.get(uid), excluded_by.get(uid))

    # non-nodules stay training negatives, but like the other excluded findings they are ignored in the FROC
    df['label'] = (df.gt_class == 'nodule').astype(np.int8)
    df['in_training'] = (~df.gt_class.isin(['ambiguous', 'excluded_after_flip_fix'])).astype(np.int8)
    df['counts_as_fp'] = (df.gt_class == 'background').astype(np.int8)
    df['eval_label'] = df.gt_class.map({'nodule': 1.0, 'background': 0.0})
    df.to_csv(FIXED_CSV, index=False)
    print(f'{len(flipped)} flipped scans relabelled, saved {FIXED_CSV}\n{df.gt_class.value_counts().to_string()}')


if __name__ == '__main__':
    main()
