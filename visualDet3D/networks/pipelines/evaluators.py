import os
import re
from tqdm import tqdm
from easydict import EasyDict
from typing import Sized, Sequence
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from visualDet3D.networks.utils.registry import PIPELINE_DICT
from visualDet3D.evaluator.kitti.evaluate import evaluate
from visualDet3D.networks.utils.utils import BBox3dProjector, BackProjection
from visualDet3D.data.kitti.utils import write_result_to_file
from visualDet3D.networks.lib.fast_utils.hill_climbing import post_opt


_AP_HEADER = re.compile(r'^(\S+) AP\(Average Precision\)@([\d.]+), ([\d.]+), ([\d.]+):\s*$')
_AP_LINE = re.compile(r'^(bbox|bev|3d|aos)\s+AP:\s*([-\d.naN]+),\s*([-\d.naN]+),\s*([-\d.naN]+)\s*$')


def parse_3d_moderate_ap(result_text, iou_3d=None):
    """KITTI 결과 텍스트에서 첫 번째(strict) IoU 블록의 '3d AP' moderate 값을 읽는다.

    결과 텍스트 형식 (클래스당):
        Car AP(Average Precision)@0.70, 0.70, 0.70:   <- strict (Car 3D IoU 0.7)
        bbox AP:e, m, h / bev AP:... / 3d AP:... / aos AP:...
        Car AP(Average Precision)@0.70, 0.50, 0.50:   <- loose
        ...
    iou_3d를 주면 그 3D IoU 블록을, 없으면 처음 나오는 블록(strict)을 사용한다.
    """
    block_iou = None
    first_block = None
    for line in result_text.splitlines():
        line = line.strip()
        m = _AP_HEADER.match(line)
        if m:
            block_iou = float(m.group(4))
            if first_block is None:
                first_block = block_iou
            continue
        m = _AP_LINE.match(line)
        if m and m.group(1) == '3d' and block_iou is not None:
            wanted = first_block if iou_3d is None else iou_3d
            if abs(block_iou - wanted) < 1e-6:
                return float(m.group(3))
    return None


@PIPELINE_DICT.register_module
@torch.no_grad()
def evaluate_kitti_obj(cfg:EasyDict, 
                       model:nn.Module,
                       dataset_val:Sized,
                       writer:SummaryWriter,
                       epoch_num:int,
                       result_path_split='validation'
                       ):
    model.eval()
    result_path = os.path.join(cfg.path.preprocessed_path, result_path_split, cfg.path.data_path.split('/')[-1])
    if os.path.isdir(result_path):
        os.system("rm -r {}".format(result_path))
        print("clean up the recorder directory of {}".format(result_path))
    os.mkdir(result_path)
    print("rebuild {}".format(result_path))
    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()
    for index in tqdm(range(len(dataset_val))):
        test_one(cfg, index, dataset_val, model, test_func, backprojector, projector, result_path)
    if "is_running_test_set" in cfg and cfg["is_running_test_set"]:
        print("Finish evaluation.")
        return
    # [fix] noise 평가(eval.py --data_mode=noise)에서는 data_path가 noise 이미지 폴더라 label_2가 없음.
    #       cfg.path.label_path가 있으면 그것을, 없으면 data_path/label_2를 사용 (기존엔 주석을 수동으로 바꿔야 했음)
    label_path = cfg.path.get('label_path', None) or os.path.join(cfg.path.data_path, 'label_2')
    result_texts = evaluate(
        label_path=label_path,
        result_path=result_path,
        label_split_file=cfg.data.val_split_file,
        current_classes=[i for i in range(len(cfg.obj_types))],
        gpu=min(cfg.trainer.gpu, torch.cuda.device_count() - 1)
    )
    for class_index, result_text in enumerate(result_texts):
        if writer is not None:
            writer.add_text("validation result {}".format(class_index), result_text.replace(' ', '&nbsp;').replace('\n', '  \n'), epoch_num + 1)
        print(result_text)

    # --- Save evaluation result as TXT file ---
    save_dir = os.path.join(os.path.dirname(cfg.path.project_path), "eval_results")
    os.makedirs(save_dir, exist_ok=True)
    basename = os.path.basename(cfg.path.data_path.rstrip('/'))
    # print("Saving eval result for:", basename)
    # [fix] 실험(project 폴더)·epoch 구분 없이 같은 파일을 덮어쓰던 것을 분리
    project_name = os.path.basename(cfg.path.project_path.rstrip('/'))
    save_path = os.path.join(save_dir, f"results_{project_name}_{result_path_split}_{basename}_epoch{epoch_num}.txt")

    with open(save_path, "w") as f:
        for class_index, result_text in enumerate(result_texts):
            class_name = cfg.obj_types[class_index] if class_index < len(cfg.obj_types) else f"class_{class_index}"
            f.write(f"[{class_name}]\n")
            f.write(result_text)
            f.write("\n" + "-" * 60 + "\n")

    print(f"\n✅ Evaluation results saved to {save_path}\n")
    # ================================
    # Extract a numeric validation metric
    # ================================
    # 첫 번째 클래스(Car)의 strict IoU(Car 0.7) 3D AP_R40, moderate
    # [fix] 기존 코드는 결과 텍스트 전체를 ':'로 잘라 마지막 'AP:' 줄을 읽었음
    #       -> Car@0.5 블록의 aos(또는 3d@0.5) moderate가 best checkpoint 기준으로 쓰였음.
    metric = None
    if len(result_texts) > 0:
        metric = parse_3d_moderate_ap(result_texts[0])
        print(f"[val metric] {cfg.obj_types[0]} 3D AP_R40 (strict IoU) moderate = {metric}")
    return metric

def test_one(cfg, index, dataset, model, test_func, backprojector:BackProjection, projector:BBox3dProjector, result_path):
    data = dataset[index]
    frame_name = data.get('img_id', f"{index:06d}")  # '000123'
    # print(frame_name)
    if isinstance(data['calib'], list):
        P2 = data['calib'][0]
    else:
        P2 = data['calib']
    # print(f"[DEBUG] index={index} | type(P2)={type(P2)}, device={getattr(P2, 'device', 'numpy')}")

    # ✅ GPU로 올리기 (핵심 수정)
    if isinstance(P2, np.ndarray):
        P2 = torch.tensor(P2, dtype=torch.float32, device='cuda')
    elif isinstance(P2, torch.Tensor):
        P2 = P2.to('cuda')
    # print(f"[DEBUG] index={index} | type(P2)={type(P2)}, device={getattr(P2, 'device', 'numpy')}")

    original_height = data['original_shape'][0]
    collated_data = dataset.collate_fn([data])
    height = collated_data[0].shape[2]
        
    scores, bbox, obj_names = test_func(collated_data, model, None, cfg=cfg)
    bbox_2d = bbox[:, 0:4]
    if bbox.shape[1] > 4: # run 3D
        bbox_3d_state = bbox[:, 4:] #[cx,cy,z,w,h,l,alpha, bot, top]
        bbox_3d_state_3d = backprojector(bbox_3d_state, P2) #[x, y, z, w,h ,l, alpha, bot, top]

        _, _, thetas = projector(bbox_3d_state_3d, bbox_3d_state_3d.new(P2))

        original_P = data['original_P']
        scale_x = original_P[0, 0] / P2[0, 0]
        scale_y = original_P[1, 1] / P2[1, 1]
        
        shift_left = original_P[0, 2] / scale_x - P2[0, 2]
        shift_top  = original_P[1, 2] / scale_y - P2[1, 2]
        bbox_2d[:, 0:4:2] += shift_left
        bbox_2d[:, 1:4:2] += shift_top

        bbox_2d[:, 0:4:2] *= scale_x
        bbox_2d[:, 1:4:2] *= scale_y

        write_result_to_file(result_path, int(frame_name), scores, bbox_2d, bbox_3d_state_3d, thetas, obj_names)
    else:
        if "crop_top" in cfg.data.augmentation and cfg.data.augmentation.crop_top is not None:
            crop_top = cfg.data.augmentation.crop_top
        elif "crop_top_height" in cfg.data.augmentation and cfg.data.augmentation.crop_top_height is not None:
            if cfg.data.augmentation.crop_top_height >= original_height:
                crop_top = 0
            else:
                crop_top = original_height - cfg.data.augmentation.crop_top_height

        scale_2d = (original_height - crop_top) / height
        bbox_2d[:, 0:4] *= scale_2d
        bbox_2d[:, 1:4:2] += cfg.data.augmentation.crop_top
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()
        write_result_to_file(result_path, int(frame_name), scores, bbox_2d, obj_types=obj_names)
