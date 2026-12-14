"""Robustness benchmark: clean + KITTI-C style corruptions (+ optional camera shift).

Example
    python visualDet3D/monogeodg/scripts/eval_corruptions.py \
        --config=visualDet3D/monogeodg/configs/config_geodg.py \
        --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_latest.pth \
        --corruptions=kittic13 --severities=1,2,3,4,5 \
        --cache_dir=workdirs/kitti_c_cache

    # camera shift (focal length k*f, clean images)
    python visualDet3D/monogeodg/scripts/eval_corruptions.py --config=... --checkpoint_path=... \
        --corruptions=none --focal_scales=0.7,0.85,1.0,1.15,1.3

    # compare against a reference model (adds mCE)
    ... --baseline_csv=workdirs/MonoGeoDG_baseline/robustness/results.csv

Outputs (in --out_dir, default <project_path>/robustness)
    results.csv     one row per (corruption, severity) / focal scale; re-running skips rows
                    that already exist unless --overwrite
    summary.json    mAP_c, mAP_c without photometric-overlap corruptions, RR, per group,
                    per severity, mCE (with --baseline_csv), focal sweep
    summary.txt     the same, human readable
    preds/<tag>/    KITTI-format predictions

The corrupted images are produced on the fly by visualDet3D/monogeodg/data/corruptions.py
(deterministic per frame; use --cache_dir to reuse them across models).  For numbers in
a paper prefer the released KITTI-C images (point --data_override at them, see
visualDet3D/monogeodg/docs/MonoGeoDG.md).  Run from the repository root.
"""
import json
import os
import shutil
import sys
import time

import fire
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import register  # noqa: E402

register()  # repo root on sys.path + MonoGeoDG datasets / detector in the registries
from visualDet3D.monogeodg.data.corruptions import (ALL_CORRUPTIONS, BACKEND_USED,  # noqa: E402
                                                    CORRUPTIONS_13, CORRUPTION_GROUPS,
                                                    reference_available)
from visualDet3D.evaluator.kitti.evaluate import evaluate  # noqa: E402
from visualDet3D.monogeodg.evaluation.result_parser import parse_kitti_result  # noqa: E402
from visualDet3D.monogeodg.evaluation.robustness import (append_row, filter_labels_for_focal, focal_table,  # noqa: E402
                                                    format_summary, read_rows, row_from_metrics,
                                                    summarize)
from visualDet3D.networks.pipelines.evaluators import test_one  # noqa: E402
from visualDet3D.networks.utils.registry import DATASET_DICT, DETECTOR_DICT, PIPELINE_DICT  # noqa: E402
from visualDet3D.networks.utils.utils import BackProjection, BBox3dProjector  # noqa: E402
from visualDet3D.utils.utils import cfg_from_file  # noqa: E402


def _parse_list(v, cast=str):
    if v is None or v == '' or v == 'none':
        return []
    if isinstance(v, (list, tuple)):
        return [cast(x) for x in v]
    return [cast(x) for x in str(v).split(',') if str(x).strip() != '']


def _load_detector(cfg, checkpoint_path, strict):
    detector = DETECTOR_DICT[cfg.detector.name](cfg.detector).cuda()
    state = torch.load(checkpoint_path, map_location=f'cuda:{cfg.trainer.gpu}')
    state = state.get('model_state_dict', state)
    res = detector.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        msg = (f'checkpoint mismatch: {len(res.missing_keys)} missing, {len(res.unexpected_keys)} unexpected '
               f'(e.g. {res.missing_keys[:3]} / {res.unexpected_keys[:3]})')
        if strict:
            raise RuntimeError(msg + '  (use --strict=False to ignore)')
        print('[WARN] ' + msg)
    detector.eval()
    return detector


def _write_split(path, frame_ids):
    with open(path, 'w') as f:
        for i in frame_ids:
            f.write('%06d\n' % i)


def _frame_ids(dataset, indices):
    ids = []
    for i in indices:
        p = dataset.imdb[i].origin2_path
        ids.append(int(os.path.splitext(os.path.basename(p))[0]))
    return ids


def _run_one(cfg, detector, dataset, indices, result_dir, label_path, split_file):
    if os.path.isdir(result_dir):
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()
    for index in tqdm(indices, leave=False, dynamic_ncols=True):
        test_one(cfg, index, dataset, detector, test_func, backprojector, projector, result_dir)
    texts = evaluate(label_path=label_path, result_path=result_dir, label_split_file=split_file,
                     current_classes=[i for i in range(len(cfg.obj_types))],
                     gpu=min(cfg.trainer.gpu, torch.cuda.device_count() - 1))
    metrics = {}
    for t in texts:
        metrics.update(parse_kitti_result(t))
    return texts, metrics


def main(config: str = 'visualDet3D/monogeodg/configs/config_geodg.py',
         checkpoint_path: str = None,
         gpu: int = 0,
         corruptions: str = 'kittic13',        # kittic13 | all | none | comma list
         severities: str = '1,2,3,4,5',
         include_clean: bool = True,
         focal_scales: str = '',               # e.g. "0.7,0.85,1.15,1.3"
         backend: str = 'auto',                # auto | imagecorruptions | builtin
         cache_dir: str = None,
         out_dir: str = None,
         baseline_csv: str = None,
         max_images: int = None,               # quick check on the first N val images
         overwrite: bool = False,
         strict: bool = True,
         keep_preds: bool = False,
         data_override: str = None):
    """data_override: a directory with <corruption>/<severity>/<frame>.png (e.g. released
    KITTI-C images); when given, those files are used instead of generating corruptions."""
    assert checkpoint_path is not None, '--checkpoint_path is required'
    cfg = cfg_from_file(config)
    cfg.trainer.gpu = gpu
    torch.cuda.set_device(gpu)
    out_dir = out_dir or os.path.join(cfg.path.project_path, 'robustness')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'results.csv')
    if overwrite and os.path.isfile(csv_path):
        os.remove(csv_path)
    done = {r['tag'] for r in read_rows(csv_path)}

    if corruptions == 'kittic13':
        corr_list = list(CORRUPTIONS_13)
    elif corruptions == 'all':
        corr_list = list(ALL_CORRUPTIONS)
    else:
        corr_list = _parse_list(corruptions)
    sev_list = _parse_list(severities, int)
    k_list = _parse_list(focal_scales, float)
    for c in corr_list:
        assert c in ALL_CORRUPTIONS, f'unknown corruption {c}'
    if corr_list and backend == 'auto' and not reference_available() and data_override is None:
        print('[WARN] imagecorruptions is not importable: snow / frost cannot be generated '
              '(pip install imagecorruptions); the other corruptions use the builtin port.')

    detector = _load_detector(cfg, checkpoint_path, strict)
    label_path = os.path.join(cfg.path.data_path, 'label_2')
    clean_ds = DATASET_DICT['KittiMonoDataset'](cfg, 'validation')
    n = len(clean_ds) if max_images is None else min(int(max_images), len(clean_ds))
    indices = list(range(n))
    split_file = cfg.data.val_split_file
    if n < len(clean_ds):
        split_file = os.path.join(out_dir, f'val_first{n}.txt')
        _write_split(split_file, _frame_ids(clean_ds, indices))

    jobs = []
    if include_clean:
        jobs.append(('clean', 'clean', '', 1.0))
    for c in corr_list:
        for s in sev_list:
            jobs.append((f'{c}_s{s}', c, s, ''))
    for k in k_list:
        if abs(k - 1.0) < 1e-9 and include_clean:
            continue
        jobs.append((f'focal_{k:g}', 'clean', '', k))

    for tag, corr, sev, k in jobs:
        if max_images is not None:
            tag = f'{tag}_n{n}'
        if tag in done:
            print(f'[skip] {tag} (already in {csv_path})')
            continue
        t0 = time.time()
        lp = label_path
        used_backend = ''
        if corr == 'clean' and k not in ('', 1.0):
            ds = DATASET_DICT['KittiMonoVirtualCamDataset'](cfg, 'validation', focal_scale=k)
            if k > 1.0:  # objects leaving the narrower field of view become DontCare
                lp = os.path.join(out_dir, f'labels_focal_{k:g}')
                os.makedirs(lp, exist_ok=True)
                for i in indices:
                    kd = ds.frame(i)  # the original KittiData: real P2
                    fid = int(os.path.splitext(os.path.basename(kd.origin2_path))[0])
                    with open(os.path.join(label_path, '%06d.txt' % fid)) as f:
                        lines = f.readlines()
                    from PIL import Image  # header only: KITTI image sizes vary per frame
                    with Image.open(kd.origin2_path) as im:
                        shape = (im.size[1], im.size[0])
                    new = filter_labels_for_focal(lines, kd.calib.P2, k, shape)
                    with open(os.path.join(lp, '%06d.txt' % fid), 'w') as f:
                        f.write('\n'.join(new) + '\n')
        elif corr == 'clean':
            ds = clean_ds
        elif data_override is not None:
            ds = DATASET_DICT['KittiMonoImageDirDataset'](cfg, 'validation',
                                                         image_dir=os.path.join(data_override, corr, str(sev)))
            used_backend = 'files:' + data_override
        else:
            ds = DATASET_DICT['KittiMonoCorruptDataset'](cfg, 'validation', corruption=corr, severity=sev,
                                                        cache_dir=cache_dir, backend=backend)
        result_dir = os.path.join(out_dir, 'preds', tag)
        texts, metrics = _run_one(cfg, detector, ds, indices, result_dir, lp, split_file)
        if corr not in ('clean',) and not used_backend:
            used_backend = BACKEND_USED.get(corr, backend)
        row = row_from_metrics(tag, corr, sev, k, used_backend, n, metrics)
        append_row(csv_path, row)
        with open(os.path.join(out_dir, 'preds', tag + '_eval.txt'), 'w') as f:
            f.write('\n'.join(texts))
        if not keep_preds:
            shutil.rmtree(result_dir, ignore_errors=True)
        print(f"[{tag}] Car 3D AP_R40@0.7 mod = {row['car3d_m']}  "
              f"(BEV {row['carbev_m']}, 2D {row['car2d_m']})  {time.time() - t0:.0f}s")

    rows = read_rows(csv_path)
    if max_images is not None:
        rows = [r for r in rows if r['tag'].endswith(f'_n{n}')]
    base_rows = read_rows(baseline_csv) if baseline_csv else None
    summary = summarize(rows, list(CORRUPTIONS_13) if corruptions in ('kittic13', 'all') else corr_list,
                        baseline_rows=base_rows, groups=CORRUPTION_GROUPS)
    summary['focal_sweep'] = focal_table(rows)
    summary['bev'] = summarize(rows, list(CORRUPTIONS_13), key='carbev_m')
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    txt = format_summary(summary)
    if summary['focal_sweep']:
        txt += '\nfocal sweep (k: AP): ' + ', '.join(f'{k:g}: {v:.2f}' for k, v in summary['focal_sweep'].items())
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    fire.Fire(main)
