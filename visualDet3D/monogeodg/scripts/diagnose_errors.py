"""Where does 3D AP go under corruption?  Error decomposition of KITTI-format predictions.

For each prediction directory (e.g. clean and corrupted runs of eval_corruptions.py with
--keep_preds), Car predictions are matched to moderate-difficulty Car ground truth by 2D
IoU >= 0.5 (greedy by score) and we report
    * 2D recall / precision at the matching threshold   (is recognition the problem?)
    * depth error |dz|, relative |dz|/z, share with |dz|/z < 5% / 10%, per distance bin
    * dimension error (|dh|,|dw|,|dl|) and yaw error
and, with --write_oracle_dirs, oracle prediction directories in which the matched predictions
take the ground-truth depth / dimensions / yaw (one factor at a time and all together).
Evaluating those (--evaluate, needs the CUDA KITTI evaluator) gives the AP that would be
recovered by fixing each factor, i.e. which factor is the bottleneck.

Example
    python visualDet3D/monogeodg/scripts/diagnose_errors.py \
        --label_dir=data/KITTI/object/training/label_2 \
        --calib_dir=data/KITTI/object/training/calib \
        --split_file=visualDet3D/data/kitti/chen_split/val.txt \
        --pred_dirs=workdirs/X/robustness/preds/clean,workdirs/X/robustness/preds/defocus_blur_s3 \
        --out_dir=workdirs/X/diagnosis --write_oracle_dirs --evaluate
"""
import json
import os
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))

DEPTH_BINS = ((0, 20), (20, 40), (40, 60), (60, 1e9))


# ------------------------------------------------------------------ io
def read_label_file(path, with_score=False):
    objs = []
    if not os.path.isfile(path):
        return objs
    with open(path) as f:
        for line in f:
            p = line.strip().split(' ')
            if len(p) < 15:
                continue
            o = dict(type=p[0], trunc=float(p[1]), occ=int(float(p[2])), alpha=float(p[3]),
                     bbox=np.array(p[4:8], dtype=np.float64), hwl=np.array(p[8:11], dtype=np.float64),
                     xyz=np.array(p[11:14], dtype=np.float64), ry=float(p[14]),
                     score=float(p[15]) if len(p) > 15 else 1.0, raw=p)
            objs.append(o)
    return objs


def read_P2(calib_path):
    with open(calib_path) as f:
        for line in f:
            if line.startswith('P2:'):
                return np.array(line.split()[1:13], dtype=np.float64).reshape(3, 4)
    raise ValueError(f'P2 not found in {calib_path}')


def format_obj(o):
    x, y, z = o['xyz']
    h, w, l = o['hwl']
    b = o['bbox']
    return (f"{o['type']} -1 -1 {o['alpha']:.6f} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} "
            f"{h:.6f} {w:.6f} {l:.6f} {x:.6f} {y:.6f} {z:.6f} {o['ry']:.6f} {o['score']:.6f}")


# ------------------------------------------------------------------ geometry
def iou_2d(a, b):
    """a: [N,4], b: [M,4] -> [N,M]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def is_moderate(o):
    h = o['bbox'][3] - o['bbox'][1]
    return o['type'] == 'Car' and h >= 25 and o['occ'] <= 1 and o['trunc'] <= 0.3


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def move_along_ray(xyz_bottom, h, z_new, P2):
    """Keep the projected 3D-box centre fixed and move the box to depth z_new."""
    x, y, z = xyz_bottom
    c = np.array([x, y - h / 2.0, z, 1.0])
    uvw = P2 @ c
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    # P2 = [[fx,0,cx,tx],[0,fy,cy,ty],[0,0,1,tz]]  ->  u (z + tz) = fx x + cx z + tx
    zt = z_new + P2[2, 3]
    x_new = (u * zt - P2[0, 2] * z_new - P2[0, 3]) / P2[0, 0]
    yc_new = (v * zt - P2[1, 2] * z_new - P2[1, 3]) / P2[1, 1]
    return np.array([x_new, yc_new + h / 2.0, z_new])


def alpha_from_ry(ry, x, z, P2):
    offset = P2[0, 3] / P2[0, 0]  # same convention as visualDet3D.utils.utils.theta2alpha_3d
    return wrap_angle(ry - np.arctan2(x + offset, z))


# ------------------------------------------------------------------ analysis
def match_frame(gts, preds, iou_thr=0.5):
    """Greedy matching of Car predictions to moderate Car GT. Returns [(pred_idx, gt_idx)]."""
    g_idx = [i for i, g in enumerate(gts) if is_moderate(g)]
    p_idx = [i for i, p in enumerate(preds) if p['type'] == 'Car']
    p_idx.sort(key=lambda i: -preds[i]['score'])
    if not g_idx or not p_idx:
        return [], len(g_idx), len(p_idx)
    ious = iou_2d(np.stack([preds[i]['bbox'] for i in p_idx]), np.stack([gts[i]['bbox'] for i in g_idx]))
    used = set()
    pairs = []
    for a, pi in enumerate(p_idx):
        best, best_j = iou_thr, -1
        for b, gi in enumerate(g_idx):
            if b in used:
                continue
            if ious[a, b] >= best:
                best, best_j = ious[a, b], b
        if best_j >= 0:
            used.add(best_j)
            pairs.append((pi, g_idx[best_j]))
    return pairs, len(g_idx), len(p_idx)


def analyse(pred_dir, label_dir, frame_ids):
    errs = []
    n_gt = n_pred = 0
    for fid in frame_ids:
        gts = read_label_file(os.path.join(label_dir, '%06d.txt' % fid))
        preds = read_label_file(os.path.join(pred_dir, '%06d.txt' % fid))
        pairs, ng, npd = match_frame(gts, preds)
        n_gt += ng
        n_pred += npd
        for pi, gi in pairs:
            p, g = preds[pi], gts[gi]
            errs.append(dict(z_gt=g['xyz'][2], dz=p['xyz'][2] - g['xyz'][2],
                             dhwl=p['hwl'] - g['hwl'], dry=wrap_angle(p['ry'] - g['ry']),
                             score=p['score']))
    out = OrderedDict(num_gt_moderate=n_gt, num_pred=n_pred, num_matched=len(errs),
                      recall_2d=len(errs) / max(n_gt, 1), precision_2d=len(errs) / max(n_pred, 1))
    if not errs:
        return out
    z = np.array([e['z_gt'] for e in errs])
    dz = np.array([e['dz'] for e in errs])
    rel = np.abs(dz) / z
    dhwl = np.abs(np.stack([e['dhwl'] for e in errs]))
    dry = np.abs(np.array([e['dry'] for e in errs]))
    dry_flip = np.minimum(dry, np.pi - dry)  # error up to the heading flip
    out.update(OrderedDict(
        depth_abs_median=float(np.median(np.abs(dz))), depth_rel_median=float(np.median(rel)),
        depth_bias_mean=float(np.mean(dz)),
        share_rel_lt_5pct=float(np.mean(rel < 0.05)), share_rel_lt_10pct=float(np.mean(rel < 0.10)),
        dims_abs_mean_hwl=[float(v) for v in dhwl.mean(0)],
        yaw_abs_median_deg=float(np.degrees(np.median(dry))),
        yaw_abs_median_deg_modulo_flip=float(np.degrees(np.median(dry_flip))),
        share_yaw_flipped=float(np.mean(dry > np.pi / 2)),
    ))
    bins = OrderedDict()
    for lo, hi in DEPTH_BINS:
        m = (z >= lo) & (z < hi)
        if m.any():
            bins[f'{lo}-{int(hi) if hi < 1e8 else "inf"}m'] = dict(
                n=int(m.sum()), depth_abs_median=float(np.median(np.abs(dz[m]))),
                depth_rel_median=float(np.median(rel[m])), share_rel_lt_5pct=float(np.mean(rel[m] < 0.05)))
    out['per_depth_bin'] = bins
    return out


ORACLES = OrderedDict(
    oracle_z=('z',), oracle_dims=('dims',), oracle_yaw=('yaw',), oracle_all=('z', 'dims', 'yaw'))


def write_oracles(pred_dir, label_dir, calib_dir, frame_ids, out_root):
    dirs = OrderedDict()
    for name in ORACLES:
        d = os.path.join(out_root, name)
        os.makedirs(d, exist_ok=True)
        dirs[name] = d
    for fid in frame_ids:
        gts = read_label_file(os.path.join(label_dir, '%06d.txt' % fid))
        preds = read_label_file(os.path.join(pred_dir, '%06d.txt' % fid))
        P2 = read_P2(os.path.join(calib_dir, '%06d.txt' % fid))
        pairs, _, _ = match_frame(gts, preds)
        gmap = dict(pairs)
        for name, factors in ORACLES.items():
            lines = []
            for i, p in enumerate(preds):
                q = dict(p, xyz=p['xyz'].copy(), hwl=p['hwl'].copy())
                if i in gmap:
                    g = gts[gmap[i]]
                    if 'dims' in factors:
                        # keep the predicted 3D centre: the bottom (label y) moves by dh/2
                        q['xyz'][1] += (g['hwl'][0] - q['hwl'][0]) / 2.0
                        q['hwl'] = g['hwl'].copy()
                    if 'z' in factors:
                        q['xyz'] = move_along_ray(q['xyz'], q['hwl'][0], g['xyz'][2], P2)
                    if 'yaw' in factors:
                        q['ry'] = g['ry']
                    q['alpha'] = alpha_from_ry(q['ry'], q['xyz'][0], q['xyz'][2], P2)
                lines.append(format_obj(q))
            with open(os.path.join(dirs[name], '%06d.txt' % fid), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
    return dirs


def main(label_dir='./data/KITTI/object/training/label_2',
         calib_dir='./data/KITTI/object/training/calib',
         split_file='./visualDet3D/data/kitti/chen_split/val.txt',
         pred_dirs='', out_dir='./workdirs/diagnosis',
         write_oracle_dirs=False, evaluate=False, gpu=0, max_frames=None):
    pred_list = [p for p in (pred_dirs.split(',') if isinstance(pred_dirs, str) else pred_dirs) if p]
    assert pred_list, '--pred_dirs is required'
    with open(split_file) as f:
        frame_ids = [int(l) for l in f if l.strip()]
    if max_frames:
        frame_ids = frame_ids[:int(max_frames)]
    os.makedirs(out_dir, exist_ok=True)
    report = OrderedDict()
    for pd in pred_list:
        name = os.path.basename(os.path.normpath(pd))
        res = analyse(pd, label_dir, frame_ids)
        if write_oracle_dirs or evaluate:
            dirs = write_oracles(pd, label_dir, calib_dir, frame_ids, os.path.join(out_dir, name))
            if evaluate:
                from visualDet3D.evaluator.kitti.evaluate import evaluate as kitti_eval
                from visualDet3D.monogeodg.evaluation.result_parser import car_3d_moderate
                split_tmp = os.path.join(out_dir, 'split.txt')
                with open(split_tmp, 'w') as f:
                    f.write(''.join('%06d\n' % i for i in frame_ids))
                ap = OrderedDict()
                for oname, d in [('as_is', pd)] + list(dirs.items()):
                    text = kitti_eval(label_path=label_dir, result_path=d, label_split_file=split_tmp,
                                      current_classes=[0], gpu=gpu)[0]
                    ap[oname] = car_3d_moderate(text)
                res['car3d_moderate_ap_r40'] = ap
        report[name] = res
        print(f'== {name}')
        print(json.dumps(res, indent=2))
    with open(os.path.join(out_dir, 'diagnosis.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f'saved {os.path.join(out_dir, "diagnosis.json")}')


if __name__ == '__main__':
    import fire
    fire.Fire(main)
