"""Parse the text produced by ``get_official_eval_result`` (AP R40, see eval.get_mAP_v2).

Text format, per class, one block per overlap setting:
    Car AP(Average Precision)@0.70, 0.70, 0.70:
    bbox AP:e, m, h
    bev  AP:e, m, h
    3d   AP:e, m, h
    aos  AP:e, m, h            (only if alpha is valid)
    Car AP(Average Precision)@0.70, 0.50, 0.50:
    ...
"""
import re
from typing import Dict, Optional

_HEADER = re.compile(r'^(\S+) AP\(Average Precision\)@([\d.]+), ([\d.]+), ([\d.]+):\s*$')
_METRIC = re.compile(r'^(bbox|bev|3d|aos)\s+AP:\s*([-\d.naN]+),\s*([-\d.naN]+),\s*([-\d.naN]+)\s*$')


def parse_kitti_result(text: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Returns {'<class>@<3d iou>': {'bbox'|'bev'|'3d'|'aos': {'easy','moderate','hard'}}}.

    Blocks are keyed by their 3D IoU threshold: Car -> 'Car@0.70' (strict) and
    'Car@0.50' (loose); Pedestrian/Cyclist -> '@0.50' and '@0.25'.
    """
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    key = None
    for line in text.splitlines():
        line = line.strip()
        m = _HEADER.match(line)
        if m:
            cls, t_bbox, t_bev, t_3d = m.groups()
            key = f'{cls}@{float(t_3d):.2f}'
            # Car prints "@0.70, 0.70, 0.70" then "@0.70, 0.50, 0.50"
            out[key] = {}
            continue
        m = _METRIC.match(line)
        if m and key is not None:
            name, e, mo, h = m.groups()
            out[key][name] = dict(easy=float(e), moderate=float(mo), hard=float(h))
    return out


def car_3d_moderate(text: str, iou: float = 0.7) -> Optional[float]:
    """Car 3D AP (R40) at the given IoU, moderate difficulty; None if absent."""
    res = parse_kitti_result(text)
    blk = res.get(f'Car@{iou:.2f}', {})
    return blk.get('3d', {}).get('moderate')


def main_metric(text: str, cls: str = 'Car', metric: str = '3d', iou: float = 0.7,
                difficulty: str = 'moderate') -> Optional[float]:
    res = parse_kitti_result(text)
    return res.get(f'{cls}@{iou:.2f}', {}).get(metric, {}).get(difficulty)
