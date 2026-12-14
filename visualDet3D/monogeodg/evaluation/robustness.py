"""Pure-python helpers for the robustness benchmark (no CUDA / numba imports).

Metrics (Car 3D AP_R40 @ IoU 0.7, moderate, unless stated otherwise):
    AP_clean
    AP_c,s            per corruption c and severity s
    mAP_c   = mean_c mean_s AP_c,s                      over the 13 KITTI-C corruptions
    mAP_c^-photo      the same without brightness / contrast / saturate, which overlap
                      with the PhotometricDistort augmentation every baseline uses
    RR      = mAP_c / AP_clean                          relative robustness (Robo3D style)
    mCE     = mean_c [sum_s (100 - AP_c,s)] / [sum_s (100 - AP^base_c,s)]
              corruption error normalised by a reference model (ImageNet-C style);
              only when a baseline CSV is given.  < 1 means better than the reference.
"""
import csv
import math
import os
from collections import OrderedDict, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

PHOTOMETRIC_OVERLAP = ('brightness', 'contrast', 'saturate')

CSV_FIELDS = ['tag', 'corruption', 'severity', 'focal_scale', 'backend', 'num_images',
              'car3d_e', 'car3d_m', 'car3d_h', 'carbev_m', 'car2d_m', 'caraos_m',
              'car3d_m_iou05', 'carbev_m_iou05']


def row_from_metrics(tag: str, corruption: str, severity, focal_scale, backend: str,
                     num_images: int, metrics: Dict) -> Dict:
    strict = metrics.get('Car@0.70', {})
    loose = metrics.get('Car@0.50', {})

    def g(blk, name, diff):
        v = blk.get(name, {}).get(diff)
        return '' if v is None else f'{v:.4f}'
    return OrderedDict(
        tag=tag, corruption=corruption, severity=severity, focal_scale=focal_scale,
        backend=backend, num_images=num_images,
        car3d_e=g(strict, '3d', 'easy'), car3d_m=g(strict, '3d', 'moderate'), car3d_h=g(strict, '3d', 'hard'),
        carbev_m=g(strict, 'bev', 'moderate'), car2d_m=g(strict, 'bbox', 'moderate'),
        caraos_m=g(strict, 'aos', 'moderate'),
        car3d_m_iou05=g(loose, '3d', 'moderate'), carbev_m_iou05=g(loose, 'bev', 'moderate'),
    )


def read_rows(csv_path: str) -> List[Dict]:
    if not os.path.isfile(csv_path):
        return []
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def append_row(csv_path: str, row: Dict):
    new = not os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def corruption_table(rows: Iterable[Dict], key: str = 'car3d_m') -> Dict[str, Dict[int, float]]:
    """{corruption: {severity: AP}} for corruption rows (focal_scale empty or 1)."""
    table: Dict[str, Dict[int, float]] = defaultdict(dict)
    for r in rows:
        c = r.get('corruption', '')
        if c in ('', 'clean', None):
            continue
        v = _f(r.get(key))
        if v is not None:
            table[c][int(r['severity'])] = v
    return dict(table)


def clean_ap(rows: Iterable[Dict], key: str = 'car3d_m') -> Optional[float]:
    for r in rows:
        if r.get('corruption') == 'clean' and _f(r.get('focal_scale')) in (None, 1.0):
            return _f(r.get(key))
    return None


def summarize(rows: Sequence[Dict], corruptions: Sequence[str], key: str = 'car3d_m',
              baseline_rows: Optional[Sequence[Dict]] = None,
              groups: Optional[Dict[str, Sequence[str]]] = None) -> Dict:
    table = corruption_table(rows, key)
    clean = clean_ap(rows, key)
    per_c = OrderedDict()
    for c in corruptions:
        if c in table and len(table[c]) > 0:
            per_c[c] = float(np.mean(list(table[c].values())))
    out = OrderedDict(metric=key, clean=clean, per_corruption=per_c,
                      complete=[c for c in corruptions if c in table and len(table[c]) == 5])
    if per_c:
        out['mAP_c'] = float(np.mean(list(per_c.values())))
        rest = [v for c, v in per_c.items() if c not in PHOTOMETRIC_OVERLAP]
        out['mAP_c_no_photometric'] = float(np.mean(rest)) if rest else None
        out['RR'] = (out['mAP_c'] / clean) if clean else None
        sev = defaultdict(list)
        for c in per_c:
            for s, v in table[c].items():
                sev[s].append(v)
        out['per_severity'] = OrderedDict((s, float(np.mean(sev[s]))) for s in sorted(sev))
    if groups:
        out['per_group'] = OrderedDict(
            (g, float(np.mean([per_c[c] for c in cs if c in per_c])))
            for g, cs in groups.items() if any(c in per_c for c in cs))
    if baseline_rows:
        base = corruption_table(baseline_rows, key)
        ces = OrderedDict()
        for c in per_c:
            if c not in base:
                continue
            sev = sorted(set(table[c]) & set(base[c]))
            den = sum(100.0 - base[c][s] for s in sev)
            if sev and den > 0:
                ces[c] = sum(100.0 - table[c][s] for s in sev) / den
        out['CE'] = ces
        out['mCE'] = float(np.mean(list(ces.values()))) if ces else None
    return out


def focal_table(rows: Iterable[Dict], key: str = 'car3d_m') -> Dict[float, float]:
    out = {}
    for r in rows:
        k = _f(r.get('focal_scale'))
        if r.get('corruption') == 'clean' and k is not None:
            v = _f(r.get(key))
            if v is not None:
                out[k] = v
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ camera shift labels
def filter_labels_for_focal(label_lines: List[str], P2: np.ndarray, focal_scale: float,
                            image_shape) -> List[str]:
    """Labels for the virtual camera k*f (zoom about the principal point).

    3D boxes do not change.  Objects whose warped 2D box centre leaves the image are
    relabelled 'DontCare' so that they are neither missed ground truth nor make the
    detections on their visible remains false positives.  For k <= 1 nothing leaves the
    image and the labels are returned unchanged.
    """
    if focal_scale <= 1.0:
        return list(label_lines)
    h, w = image_shape[:2]
    cx, cy = float(P2[0, 2]), float(P2[1, 2])
    k = float(focal_scale)
    out = []
    for line in label_lines:
        parts = line.strip().split(' ')
        if len(parts) < 15 or parts[0] == 'DontCare':
            out.append(line.rstrip('\n'))
            continue
        x1, y1, x2, y2 = map(float, parts[4:8])
        u = k * ((x1 + x2) / 2 - cx) + cx
        v = k * ((y1 + y2) / 2 - cy) + cy
        if 0 <= u < w and 0 <= v < h:
            out.append(line.rstrip('\n'))
        else:
            parts[0] = 'DontCare'
            out.append(' '.join(parts))
    return out


def format_summary(summary: Dict) -> str:
    lines = []
    clean = summary.get('clean')
    lines.append(f"metric: {summary['metric']}  (Car 3D AP_R40, IoU 0.7 unless the key says otherwise)")
    lines.append(f"clean            : {clean if clean is None else f'{clean:.2f}'}")
    for c, v in summary.get('per_corruption', {}).items():
        mark = '' if c in summary.get('complete', []) else '  (incomplete)'
        lines.append(f"{c:17s}: {v:6.2f}{mark}")
    for k in ('mAP_c', 'mAP_c_no_photometric', 'RR', 'mCE'):
        if summary.get(k) is not None:
            lines.append(f"{k:17s}: {summary[k]:.4f}")
    if summary.get('per_severity'):
        lines.append('per severity     : ' + ', '.join(f's{s}={v:.2f}' for s, v in summary['per_severity'].items()))
    if summary.get('per_group'):
        lines.append('per group        : ' + ', '.join(f'{g}={v:.2f}' for g, v in summary['per_group'].items()))
    return '\n'.join(lines)
