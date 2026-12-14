"""Validation function used by scripts/train.py and scripts/eval.py for MonoGeoDG configs.

Registered in PIPELINE_DICT as ``evaluate_kitti_obj_geodg`` (select it with
``cfg.trainer.evaluate_func``).  It reuses the original ``test_one`` and KITTI
evaluator; the original ``evaluate_kitti_obj`` is left untouched.  Differences:

* predictions go to ``cfg.path.result_path`` (per run) when it is set, so runs that
  share ``preprocessed_path`` do not delete each other's predictions;
* the returned metric (used by scripts/train.py to pick ``*_best.pth``) is the first
  class' 3D AP_R40 at its strict IoU (Car: 0.7), moderate.  ``evaluate_kitti_obj``
  parses the last "AP:" line of the text, i.e. the AOS of the loose block.
"""
import os
import shutil

import torch
from tqdm import tqdm

from visualDet3D.evaluator.kitti.evaluate import evaluate
from visualDet3D.networks.pipelines.evaluators import test_one
from visualDet3D.networks.utils.registry import PIPELINE_DICT
from visualDet3D.networks.utils.utils import BackProjection, BBox3dProjector
from visualDet3D.monogeodg.evaluation.result_parser import main_metric


def strict_iou(obj_type: str) -> float:
    return 0.7 if obj_type == 'Car' else 0.5


@PIPELINE_DICT.register_module
@torch.no_grad()
def evaluate_kitti_obj_geodg(cfg, model, dataset_val, writer, epoch_num, result_path_split='validation'):
    model.eval()
    result_root = cfg.path.get('result_path', cfg.path.preprocessed_path)
    result_path = os.path.join(result_root, result_path_split, os.path.basename(cfg.path.data_path.rstrip('/')))
    if os.path.isdir(result_path):
        shutil.rmtree(result_path)
    os.makedirs(result_path)
    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()
    for index in tqdm(range(len(dataset_val))):
        test_one(cfg, index, dataset_val, model, test_func, backprojector, projector, result_path)
    if cfg.get('is_running_test_set', False):
        print('Finish evaluation.')
        return None

    result_texts = evaluate(
        label_path=os.path.join(cfg.path.data_path, 'label_2'),
        result_path=result_path,
        label_split_file=cfg.data.val_split_file,
        current_classes=[i for i in range(len(cfg.obj_types))],
        gpu=min(cfg.trainer.gpu, torch.cuda.device_count() - 1),
    )
    for class_index, result_text in enumerate(result_texts):
        if writer is not None:
            writer.add_text('validation result {}'.format(class_index),
                            result_text.replace(' ', '&nbsp;').replace('\n', '  \n'), epoch_num + 1)
        print(result_text)

    save_path = os.path.join(result_root, f'results_{result_path_split}_epoch{epoch_num + 1}.txt')
    with open(save_path, 'w') as f:
        for class_index, result_text in enumerate(result_texts):
            name = cfg.obj_types[class_index] if class_index < len(cfg.obj_types) else f'class_{class_index}'
            f.write(f'[{name}]\n{result_text}\n' + '-' * 60 + '\n')
    print(f'Evaluation results saved to {save_path}')

    metric = None
    if result_texts:
        iou = strict_iou(cfg.obj_types[0])
        metric = main_metric(result_texts[0], cls=cfg.obj_types[0], metric='3d', iou=iou)
        print(f'[val metric] {cfg.obj_types[0]} 3D AP_R40@{iou} moderate = {metric}')
    return metric
