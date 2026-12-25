"""MONAI RetinaNet (LUNA16-trained lung_nodule_ct_detection bundle) on LNDb, on the same reference nodules and ignore
regions as our pipeline: Table 11 and the strict comparison. Run after eval_all.py; needs torch 2.7.1 and monai 1.5.2.
"""
import gc
import json
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from scipy import ndimage
from tqdm.auto import tqdm
from monai.apps.detection.transforms.dictionary import AffineBoxToWorldCoordinated, ClipBoxToImaged, ConvertBoxModed
from monai.bundle import ConfigParser, download
from monai.transforms import (
    Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd, ScaleIntensityRanged, Spacingd
)

from eval_all import (
    CAND_THR, CKPT_ROOT, ENSEMBLE, LNDB_CANDIDATES, LNDB_SCORES, OUTPUT_DIR, RESNET, SIMMIM, UNET,
    lndb_froc, lndb_table, report
)
from lndb_candidates import build_reference, lndb_scans, load_annotations

BUNDLE = CKPT_ROOT / 'bundles' / 'lung_nodule_ct_detection'
BUNDLE_VERSION = '0.6.9'
DETECTIONS = CKPT_ROOT / 'lndb_retinanet.json'              # resumes from here

RETINANET = 'MONAI RetinaNet'
PAIRS = [(SIMMIM, RETINANET), (ENSEMBLE, RETINANET)]
SAVE_EVERY = 5
USE_AMP = True

# -- pre- and post-processing of the bundle --
PRE = Compose([
    LoadImaged('image', reader='itkreader', affine_lps_to_ras=True),
    EnsureChannelFirstd('image'),
    Orientationd('image', axcodes='RAS', labels=(('L', 'R'), ('P', 'A'), ('I', 'S'))),
    Spacingd('image', pixdim=(0.703125, 0.703125, 1.25)),
    ScaleIntensityRanged('image', a_min=-1024.0, a_max=300.0, b_min=0.0, b_max=1.0, clip=True),
    EnsureTyped('image'),
])
POST = Compose([
    ClipBoxToImaged(box_keys='box', label_keys=['label', 'label_scores'], box_ref_image_keys='image', remove_empty=True),
    AffineBoxToWorldCoordinated(box_keys='box', box_ref_image_keys='image', affine_lps_to_ras=True),
    ConvertBoxModed(box_keys='box', src_mode='xyzxyz', dst_mode='cccwhd'),
])


def load_detector(device):
    weights = BUNDLE / 'models' / 'model.pt'
    if not weights.exists():
        download(name=BUNDLE.name, version=BUNDLE_VERSION, bundle_dir=str(BUNDLE.parent))
    parser = ConfigParser()
    parser.read_config(str(BUNDLE / 'configs' / 'inference.json'))
    parser['bundle_root'] = str(BUNDLE)
    parser['device'] = device
    detector = parser.get_parsed_content('detector')
    parser.get_parsed_content('detector_ops')               # sets the box selector and sliding window of the detector
    detector.network.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    detector.eval()
    return detector, np.prod(parser['infer_patch_size'])

@torch.no_grad()
def detect(detector, window_voxels, path, device, use_amp):
    """Boxes (center xyz + size whd, world mm, LPS) and scores."""
    img = PRE({'image': str(path)})['image']
    with torch.autocast(device_type='cuda', enabled=use_amp):
        pred = detector([img.to(device)], use_inferer=img[0].numel() >= window_voxels)[0]
    out = POST({'box': pred['box'].float().cpu(), 'label': pred['label'].cpu(),
                'label_scores': pred['label_scores'].float().cpu(), 'image': img})
    return out['box'].numpy(), out['label_scores'].numpy()


# -- matching to the reference nodules --
def match_detections(boxes, scores, image, labeled, counted, sizes, ignore):
    """A detection hits a reference nodule if its center lies in the nodule or within the nodule's
    equivalent-sphere radius of its centroid; one that hits nothing but lies in an ignore region is ignored."""
    n_native = np.array(image.GetSize()[::-1])
    s_zyx = n_native * np.array(image.GetSpacing())[::-1] / np.array(labeled.shape)
    centroids = np.array(ndimage.center_of_mass(labeled > 0, labeled, counted)).reshape(-1, 3)
    radii = (3 * sizes * np.prod(s_zyx[::-1]) / (4 * np.pi)) ** (1 / 3)
    out = []
    for box, score in zip(boxes, scores):
        x, y, z = image.TransformPhysicalPointToContinuousIndex([float(v) for v in box[:3]])
        if labeled.shape[0] != n_native[0]:
            z = z * (labeled.shape[0] - 1) / (n_native[0] - 1)
        c = np.array([z, y, x])
        voxel = tuple(np.clip(np.round(c).astype(int), 0, np.array(labeled.shape) - 1))
        dist = np.linalg.norm((centroids - c) * s_zyx, axis=1)
        gt_ids = np.union1d(counted[dist <= radii], counted[counted == labeled[voxel]]).astype(int).tolist()
        out.append({'centroid': c.tolist(), 'score': float(score), 'size_mm': [float(s) for s in box[3:]],
                    'gt_ids': gt_ids, 'ignored': not gt_ids and bool(ignore[voxel])})
    return out


def detect_lndb(n_by_scan, device, use_amp):
    """RetinaNet detections of every LNDb scan, matched to the reference nodules, resumable."""
    detections = {}
    if DETECTIONS.exists():
        with open(DETECTIONS) as f:
            detections = json.load(f)
    todo = [uid for uid in sorted(n_by_scan) if uid not in detections]
    print(f'LNDb: {len(n_by_scan)} scans, {len(todo)} to go')
    if not todo:
        return detections

    detector, window_voxels = load_detector(device)
    findings, masks_by_ct = load_annotations()
    ct_files = lndb_scans()
    for i, uid in enumerate(tqdm(todo, desc='RetinaNet', ncols=95), 1):
        ct_id = int(uid.split('-')[1])
        image = sitk.ReadImage(str(ct_files[uid]))
        labeled, counted, sizes, ignore = build_reference(image, masks_by_ct[ct_id], findings[findings['LNDbID'] == ct_id])
        if len(counted) != n_by_scan[uid]:
            raise RuntimeError(f'{uid}: {len(counted)} reference nodules, {LNDB_CANDIDATES.name} has {n_by_scan[uid]}')
        boxes, scores = detect(detector, window_voxels, ct_files[uid], device, use_amp)
        detections[uid] = {'n_ref': len(counted),
                           'detections': match_detections(boxes, scores, image, labeled, counted, sizes, ignore)}
        del image, labeled, ignore
        gc.collect()
        torch.cuda.empty_cache()
        if i % SAVE_EVERY == 0 or i == len(todo):
            with open(DETECTIONS, 'w') as f:
                json.dump(detections, f)
    return detections

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and USE_AMP
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(LNDB_CANDIDATES) as f:
        n_by_scan = {uid: rec['froc'][CAND_THR]['tot'] for uid, rec in json.load(f).items()}
    detections = detect_lndb(n_by_scan, device, use_amp)
    with open(LNDB_SCORES) as f:
        per_scan = json.load(f)
    if set(detections) != set(n_by_scan) or set(per_scan) != set(n_by_scan):
        raise RuntimeError(f'scan sets differ, check {DETECTIONS.name} and {LNDB_SCORES.name}')

    retina = pd.DataFrame([
        {'uid': uid, RETINANET: d['score'], 'ignored': d['ignored'], 'nodules': [f'{uid}:{g}' for g in d['gt_ids']]}
        for uid, rec in detections.items() for d in rec['detections']
    ])
    retina['is_nodule'] = retina['nodules'].map(len) > 0
    ours = lndb_table(per_scan)
    n_nodules, n_reached = sum(n_by_scan.values()), retina.nodules.explode().nunique()
    print(f'{RETINANET}: {len(retina)} detections, {n_reached}/{n_nodules} nodules reached ({n_reached / n_nodules:.4f})')

    # official: detections on ignored findings are dropped, strict: they count as false positives
    for name, drop_ignored in (('official', True), ('strict', False)):
        a, b = (df[~df.ignored] if drop_ignored else df for df in (ours, retina))
        results = {**lndb_froc(a, (UNET, SIMMIM, RESNET, ENSEMBLE), n_by_scan), **lndb_froc(b, (RETINANET,), n_by_scan)}
        report(f'LNDb, {name} ({len(n_by_scan)} scans, {n_nodules} nodules)', results, PAIRS, f'lndb_retinanet_{name}')


if __name__ == '__main__':
    main()
