"""Collects the LIDC-IDRI reader marks from the XML files into one CSV for label_candidates.py, one row per lesion:
    seriesuid, coordX, coordY, coordZ   world mm, same frame as annotations.csv
    mark_type                           nodule_ge3mm, nodule_lt3mm or non_nodule
    n_readers, n_marks                  distinct readers and raw marks merged into the lesion
    diameter_mm                         contour extent, only for nodule_ge3mm
"""
import re
import numpy as np
import pandas as pd
import SimpleITK as sitk
from collections import defaultdict
from glob import glob
from pathlib import Path

XML_DIR = "/home/jovyan/LIDC-XML-only"
MHD_DIR = "/home/jovyan/luna16_OG"
ANNOTATIONS_CSV = "/home/jovyan/annotations.csv"
OUTPUT_CSV = "/home/jovyan/vol.2/lidc_marks.csv"

MERGE_RADIUS_MM = 5.0                   # marks of one type closer than this are one lesion
XYZ = ['coordX', 'coordY', 'coordZ']

# -- xml --
POINT = r"\s*<xCoord>\s*(\d+)\s*</xCoord>\s*<yCoord>\s*(\d+)\s*</yCoord>"
UID_RE = re.compile(r"<SeriesInstanceUid>\s*([\d.]+)\s*</SeriesInstanceUid>")
SESSION_RE = re.compile(r"<readingSession>(.*?)</readingSession>", re.S)
NODULE_RE = re.compile(r"<unblindedReadNodule>(.*?)</unblindedReadNodule>", re.S)
NON_NODULE_RE = re.compile(r"<nonNodule>(.*?)</nonNodule>", re.S)
ROI_RE = re.compile(r"<roi>(.*?)</roi>", re.S)
Z_RE = re.compile(r"<imageZposition>\s*(-?[\d.eE+]+)\s*</imageZposition>")
EDGE_RE = re.compile("<edgeMap>" + POINT)
LOCUS_RE = re.compile("<locus>" + POINT)


def scan_geometry():
    """uid -> origin, spacing, direction"""
    geometry = {}
    for path in glob(f"{MHD_DIR}/subset*/*.mhd"):
        img = sitk.ReadImage(path)
        geometry[Path(path).stem] = (np.array(img.GetOrigin()), np.array(img.GetSpacing()),
                                     np.array(img.GetDirection()).reshape(3, 3))
    return geometry

def parse_marks(text):
    """(reader, mark_type, points) of every mark in one file, points are (x pixel, y pixel, z mm)."""
    marks = []
    for reader, session in enumerate(SESSION_RE.findall(text)):
        for nodule in NODULE_RE.findall(session):
            points = []
            for roi in ROI_RE.findall(nodule):
                z = Z_RE.search(roi)
                if z:
                    points += [(int(x), int(y), float(z[1])) for x, y in EDGE_RE.findall(roi)]
            if points:                  # only nodules >= 3 mm have characteristics, smaller ones are a single click
                marks.append((reader, 'nodule_ge3mm' if '<characteristics>' in nodule else 'nodule_lt3mm', points))
        for non_nodule in NON_NODULE_RE.findall(session):
            z, locus = Z_RE.search(non_nodule), LOCUS_RE.search(non_nodule)
            if z and locus:
                marks.append((reader, 'non_nodule', [(int(locus[1]), int(locus[2]), float(z[1]))]))
    return marks

def to_world(points, origin, spacing, direction):
    """Centroid and extent in world mm. The direction matters: 14 scans are rotated by 180 degrees in-plane."""
    index = np.array(points, dtype=float)
    index[:, 2] = (index[:, 2] - origin[2]) / spacing[2]
    world = origin + (direction @ (spacing * index).T).T
    extent = np.linalg.norm(world.max(axis=0) - world.min(axis=0)) if len(world) > 1 else np.nan
    return world.mean(axis=0), extent

def merge_marks(marks):
    """Single-link merge of the (reader, centroid, extent) marks of one type in one scan."""
    coords = np.array([m[1] for m in marks])
    used = np.zeros(len(marks), dtype=bool)
    lesions = []
    for i in range(len(marks)):
        if used[i]:
            continue
        used[i] = True
        members, queue = [i], [i]
        while queue:
            near = np.linalg.norm(coords - coords[queue.pop()], axis=1) <= MERGE_RADIUS_MM
            new = np.flatnonzero(near & ~used).tolist()
            used[new] = True
            members += new
            queue += new
        diameters = [marks[m][2] for m in members if not np.isnan(marks[m][2])]
        lesions.append({
            **dict(zip(XYZ, coords[members].mean(axis=0))), 'n_readers': len({marks[m][0] for m in members}),
            'diameter_mm': np.mean(diameters) if diameters else np.nan, 'n_marks': len(members),
        })
    return lesions

def check_coordinates(lesions):
    """Lesions of >= 3 readers should fall on the nodules of annotations.csv."""
    annotations = dict(list(pd.read_csv(ANNOTATIONS_CSV).groupby('seriesuid')))
    consensus = lesions[(lesions.mark_type == 'nodule_ge3mm') & (lesions.n_readers >= 3)]
    matched = 0
    for uid, group in consensus.groupby('seriesuid'):
        if uid in annotations:
            nodules = annotations[uid]
            dist = np.linalg.norm(group[XYZ].to_numpy()[:, None] - nodules[XYZ].to_numpy()[None], axis=2)
            matched += (dist.min(axis=1) < max(nodules.diameter_mm.max() / 2, 5.0)).sum()
    print(f'{matched}/{len(consensus)} lesions of >= 3 readers fall on an annotations.csv nodule')


def main():
    geometry = scan_geometry()
    marks = defaultdict(list)           # (uid, mark type) -> marks
    uids = {}                           # scans in the order of the files
    for path in glob(f"{XML_DIR}/**/*.xml", recursive=True):
        text = Path(path).read_text(encoding='utf-8', errors='replace')
        uid = UID_RE.search(text)
        if not uid or uid[1] not in geometry:
            continue
        for reader, mark_type, points in parse_marks(text):
            uids.setdefault(uid[1], {})[mark_type] = None
            marks[uid[1], mark_type].append((reader, *to_world(points, *geometry[uid[1]])))

    lesions = pd.DataFrame([
        {'seriesuid': uid, 'mark_type': mark_type, **lesion}
        for uid, types in uids.items() for mark_type in types for lesion in merge_marks(marks[uid, mark_type])
    ])[['seriesuid', *XYZ, 'mark_type', 'n_readers', 'diameter_mm', 'n_marks']]
    print(f'{len(geometry)} scans, {len(uids)} with marks, lesions: {lesions.mark_type.value_counts().to_dict()}')
    check_coordinates(lesions)
    lesions.to_csv(OUTPUT_CSV, index=False)


if __name__ == '__main__':
    main()
