"""Lung segmentation: every voxel outside the lungs is set to -1000 HU. Run as a script it writes the LUNA16 volumes
used by all later steps, eval_all.py and lndb_candidates.py apply the same function to LNDb.
"""
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from scipy import ndimage
from tqdm.auto import tqdm

MHD_DIR = "/home/jovyan/luna16_OG"
OUTPUT_DIR = "/home/jovyan/vol.2/segmented_lungs"

AIR_THRESHOLD = -400                    # HU
FILL_HU = -1000
MIN_LUNG_AREA = 1500                    # pixels per slice
MIN_SPLIT_FRACTION = 0.10
MERGED_FRACTION = 0.8                   # of the median area of two lungs, a larger single region is two merged lungs
DEFAULT_MERGED_AREA = 40000             # if no slice shows two lungs


def largest_two(mask, labels, n):
    sizes = np.array(ndimage.sum(mask, labels, range(1, n + 1)))
    return np.argsort(sizes)[-2:] + 1

def interior_air(air):
    """Air that is not connected to the border of its slice."""
    interior = np.zeros_like(air)
    for i, air_slice in enumerate(air):
        labels, _ = ndimage.label(np.pad(air_slice, 1, constant_values=True))
        interior[i] = air_slice & (labels[1:-1, 1:-1] != labels[0, 0])
    return interior

def split_merged_lungs(region):
    """Erodes the region until it falls apart, then assigns every pixel to the nearest of the two largest pieces."""
    min_piece = region.sum() * MIN_SPLIT_FRACTION
    for iterations in range(3, 30):
        eroded = ndimage.binary_erosion(region, iterations=iterations)
        labels, n = ndimage.label(eroded)
        if n < 2:
            continue
        a, b = largest_two(eroded, labels, n)
        nearer_a = ndimage.distance_transform_edt(labels != a) < ndimage.distance_transform_edt(labels != b)
        split = np.where(region, np.where(nearer_a, 1, 2), 0)
        if min((split == 1).sum(), (split == 2).sum()) >= min_piece:
            return split
    return None

def extract_lung_mask(air):
    regions, two_lung_areas = {}, []            # slice -> labels and areas of the regions above MIN_LUNG_AREA
    for i, interior in enumerate(interior_air(air)):
        labels, n = ndimage.label(interior)
        areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
        kept = np.flatnonzero(areas > MIN_LUNG_AREA)
        if len(kept) == 0:
            continue
        lookup = np.zeros(n + 1, dtype=int)
        lookup[kept + 1] = np.arange(1, len(kept) + 1)
        regions[i] = lookup[labels], areas[kept]
        if len(kept) >= 2:
            two_lung_areas.append(np.sort(areas[kept])[-2:].sum())
    merged_area = np.median(two_lung_areas) * MERGED_FRACTION if two_lung_areas else DEFAULT_MERGED_AREA

    mask = np.zeros(air.shape, dtype=np.uint8)
    for i, (labels, areas) in regions.items():
        if len(areas) == 1 and areas[0] > merged_area:
            split = split_merged_lungs(labels == 1)
            if split is not None:
                labels, areas = split, np.array([(split == 1).sum(), (split == 2).sum()])
        mask[i] = np.isin(labels, np.argsort(areas)[-2:] + 1)

    labels, n = ndimage.label(mask)
    if n > 2:
        mask = np.isin(labels, largest_two(mask, labels, n)).astype(np.uint8)
    return mask

def close_mask(mask):
    """Fills the holes and adds a margin, so that nodules at the lung wall stay inside."""
    filled = np.stack([ndimage.binary_fill_holes(m) for m in mask])
    structure = ndimage.generate_binary_structure(3, 1)
    closed = ndimage.binary_closing(filled, structure, iterations=3)
    return ndimage.binary_dilation(closed, structure, iterations=1)

def segment_lung_parenchyma(scan):
    lungs = close_mask(extract_lung_mask(scan < AIR_THRESHOLD))
    return np.where(lungs, scan, np.array(FILL_HU, dtype=scan.dtype))


def main():
    for path in tqdm(sorted(Path(MHD_DIR).glob('subset*/*.mhd')), desc='scans', ncols=95):
        output_dir = Path(OUTPUT_DIR) / path.parent.name
        output_dir.mkdir(parents=True, exist_ok=True)
        scan = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        np.save(output_dir / f'{path.stem}_parenchyma.npy', segment_lung_parenchyma(scan))


if __name__ == '__main__':
    main()
