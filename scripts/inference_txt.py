import os
import cv2
import torch
import numpy as np
from _path_init import *
from easydict import EasyDict
from tqdm import tqdm
from visualDet3D.utils.utils import cfg_from_file
from visualDet3D.networks.utils.registry import DETECTOR_DICT, PIPELINE_DICT
from visualDet3D.networks.utils import BBox3dProjector, BackProjection
from visualDet3D.data.kitti.utils import write_result_to_file


def load_P2_from_txt(calib_path):
    with open(calib_path, "r") as f:
        for line in f.readlines():
            if line.startswith("P2:"):
                vals = [float(x) for x in line.strip().split()[1:]]
                return np.array(vals).reshape(3, 4)
    raise ValueError("P2 matrix not found")


def adjust_P2_for_crop_resize(P2: np.ndarray, cfg: EasyDict) -> np.ndarray:
    """KITTI 원본 P2를 MonoWAD 학습 파이프라인 기준으로 보정"""
    Ht, Wt = cfg.data.augmentation.cropSize  # ex) (288, 1280)
    crop_top = int(cfg.data.augmentation.crop_top)  # ex) 100
    H0, W0 = 375, 1242  # KITTI 원본 크기

    sx = Wt / float(W0)
    sy = Ht / float(H0 - crop_top)

    P2_adj = P2.copy()
    P2_adj[0, 0] *= sx
    P2_adj[1, 1] *= sy
    P2_adj[0, 2] = P2_adj[0, 2] * sx
    P2_adj[1, 2] = (P2_adj[1, 2] - crop_top) * sy
    P2_adj[0, 3] *= sx
    P2_adj[1, 3] *= sy
    return P2_adj


@torch.no_grad()
def inference_monowad_save_txt(config, checkpoint, image_dir, calib_dir,
                               output_dir, eval_weather_type="clear"):
    """
    Inference-only pipeline:
      - runs MonoWAD on given KITTI-style folder
      - saves predictions as KITTI-format .txt files
      - does NOT require labels or GT
    """
    os.makedirs(output_dir, exist_ok=True)
    cfg = cfg_from_file(config)

    # --------------------------
    # 모델 로드
    # --------------------------
    print(f"[INFO] Loading model from: {checkpoint}")
    model = DETECTOR_DICT[cfg.detector.name](cfg.detector).cuda().eval()
    state_dict = torch.load(checkpoint, map_location="cuda:0")
    model.load_state_dict(state_dict, strict=False)

    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()

    # --------------------------
    # 이미지 리스트
    # --------------------------
    image_list = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg'))])

    print(f"[INFO] Start inference on {len(image_list)} images.")
    for idx, name in enumerate(tqdm(image_list)):
        img_path = os.path.join(image_dir, name)
        calib_path = os.path.join(calib_dir, name.replace(".png", ".txt").replace(".jpg", ".txt"))

        # --------------------------
        # Load image + calibration
        # --------------------------
        P2_raw = load_P2_from_txt(calib_path)
        P2_adj = adjust_P2_for_crop_resize(P2_raw, cfg)

        img = cv2.imread(img_path)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor_img = torch.from_numpy(rgb / 255.0).permute(2, 0, 1).unsqueeze(0).cuda().float()

        foggy_img = torch.zeros_like(tensor_img)

        data = [tensor_img, torch.tensor(P2_adj, dtype=torch.float32).unsqueeze(0).cuda(),
                None, None, None, foggy_img]

        # --------------------------
        # MonoWAD inference
        # --------------------------
        scores, bboxes, obj_names = test_func(
            data=data,
            module=model,
            writer=None,
            loss_logger=None,
            global_step=0,
            cfg=cfg,
            eval_weather_type=eval_weather_type
        )

        if len(scores) == 0:
            continue

        # --------------------------
        # 3D backprojection & write
        # --------------------------
        bbox_2d = bboxes[:, 0:4]
        bbox_3d_state = bboxes[:, 4:]  # cx,cy,z,w,h,l,alpha,...

        P2_t = torch.tensor(P2_adj, dtype=torch.float32, device=tensor_img.device)
        bbox_3d_state_3d = backprojector(bbox_3d_state, P2_t)
        _, _, thetas = projector(bbox_3d_state_3d, bbox_3d_state_3d.new(P2_t))

        # save as KITTI-format txt
        save_idx = int(name.split('.')[0])
        write_result_to_file(output_dir, save_idx,
                             scores, bbox_2d,
                             bbox_3d_state_3d, thetas,
                             obj_types=obj_names)

    print(f"[INFO] Inference finished. Results saved in {output_dir}")


if __name__ == "__main__":
    inference_monowad_save_txt(
        config="config/config.py",
        checkpoint="./workdirs/MonoWAD/checkpoint/MonoWAD_latest.pth",
        image_dir="./data/KITTI/object/training/origin_2",
        calib_dir="./data/KITTI/object/training/calib",
        # output_dir="./data/KITTI/object/training/pred",
        output_dir='./workdirs/MonoWAD/output/test',
        eval_weather_type="clear"
    )
