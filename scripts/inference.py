import os
import cv2
import torch
import numpy as np
from _path_init import *
from easydict import EasyDict
from visualDet3D.utils.utils import cfg_from_file, draw_3D_box
from visualDet3D.networks.utils.registry import DETECTOR_DICT, PIPELINE_DICT
from visualDet3D.networks.utils import BBox3dProjector, BackProjection

def draw_bbox2d_to_image(image, bboxes2d, color=(255, 0, 255)):
    img_copy = image.copy()
    for box2d in bboxes2d:
        cv2.rectangle(img_copy, (int(box2d[0]), int(box2d[1])),
                      (int(box2d[2]), int(box2d[3])), color, 2)
    return img_copy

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

def inv_map_to_original_coords(pts_uv: np.ndarray, cfg) -> np.ndarray:
    """
    pts_uv: shape (..., 2) in model coords (after crop+resize)
    return: mapped to original image coords (375x1242)
    """
    Ht, Wt = cfg.data.augmentation.cropSize      # e.g., (288, 1280)
    crop_top = int(cfg.data.augmentation.crop_top)  # e.g., 100
    H0, W0 = 375, 1242

    sx = Wt / float(W0)
    sy = Ht / float(H0 - crop_top)

    u_prime = pts_uv[..., 0]
    v_prime = pts_uv[..., 1]

    u = u_prime / sx
    v = v_prime / sy + crop_top

    out = np.stack([u, v], axis=-1)
    return out


@torch.no_grad()
def inference_monowad_pipeline(config, checkpoint, image_dir, calib_dir,
                               output_dir, eval_weather_type="clear", domain_name="clear"):
    os.makedirs(output_dir, exist_ok=True)
    cfg = cfg_from_file(config)

    # --------------------------
    # 모델 & 파이프라인 로드
    # --------------------------
    model = DETECTOR_DICT[cfg.detector.name](cfg.detector).cuda().eval()
    state_dict = torch.load(checkpoint, map_location="cuda:0")
    model.load_state_dict(state_dict, strict=False)

    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()

    # --------------------------
    # 이미지 루프
    # --------------------------
    image_list = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg'))])
    for name in image_list:
        img_path = os.path.join(image_dir, name)
        calib_path = os.path.join(calib_dir, name.replace(".png", ".txt").replace(".jpg", ".txt"))

        # --------------------------
        # 이미지 + 보정된 P2 로드
        # --------------------------
        P2_raw = load_P2_from_txt(calib_path)
        P2_adj = adjust_P2_for_crop_resize(P2_raw, cfg)  # crop/resize 보정

        img = cv2.imread(img_path)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ⚠️ DLA 호환을 위해 height, width를 32의 배수로 맞추기
        H, W = rgb.shape[:2]
        new_H = (H // 32) * 32
        new_W = (W // 32) * 32
        if (H, W) != (new_H, new_W):
            print(f"[INFO] Resizing {name}: ({H},{W}) → ({new_H},{new_W}) to match DLA stride.")
            rgb = cv2.resize(rgb, (new_W, new_H), interpolation=cv2.INTER_LINEAR)

        tensor_img = torch.from_numpy(rgb / 255.0).permute(2, 0, 1).unsqueeze(0).cuda().float()
        foggy_img = torch.zeros_like(tensor_img)

        # --------------------------
        # MonoWAD 테스트 함수 호출
        # --------------------------
        # ✅ torch.tensor(P2) 대신 clone().detach()로 수정
        data = [tensor_img, torch.from_numpy(P2_raw).clone().detach().unsqueeze(0).cuda().float(),
                None, None, None, foggy_img]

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

        # ── 1) 모델 좌표계에서 나온 결과 ─────────────────────────
        bbox_2d_model = bboxes[:, 0:4]                # (N,4)
        bbox_3d_state = bboxes[:, 4:]                 # (N,7)
        P2_model = torch.tensor(P2_adj, dtype=torch.float32, device=tensor_img.device)

        bbox_3d_state_3d = backprojector(bbox_3d_state, P2_model)
        _, bbox_3d_corner_homo, _ = projector(bbox_3d_state_3d, P2_model)

        # ── 2) 모델 좌표계 → 원본 좌표계로 역변환 ─────────────────
        bbox_2d_model_np = bbox_2d_model.detach().cpu().numpy()
        x1y1 = inv_map_to_original_coords(bbox_2d_model_np[:, [0,1]], cfg)
        x2y2 = inv_map_to_original_coords(bbox_2d_model_np[:, [2,3]], cfg)
        bbox_2d_orig = np.concatenate([x1y1, x2y2], axis=1)

        corners = bbox_3d_corner_homo[..., :2].detach().cpu().numpy()
        corners_orig = inv_map_to_original_coords(corners.reshape(-1,2), cfg).reshape(-1,8,2)

        # ── 3) 원본 이미지에 그리기 ───────────────────────────────
        rgb_image = (rgb.copy()).astype(np.uint8)
        for box in bbox_2d_orig:
            x1, y1, x2, y2 = box
            cv2.rectangle(rgb_image, (int(x1),int(y1)), (int(x2),int(y2)), (255,0,255), 2)

        for i in range(corners_orig.shape[0]):
            pts = corners_orig[i]
            box3x8 = np.vstack([pts.T, np.ones((1,8), dtype=np.float32)])
            rgb_image = draw_3D_box(rgb_image, box3x8)

        save_path = os.path.join(output_dir, f"{domain_name}_{name}")
        cv2.imwrite(save_path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
        print(f"[{domain_name}] Saved: {save_path}")

if __name__ == "__main__":
    inference_monowad_pipeline(
        config="config/config.py",
        checkpoint="./workdirs/MonoWAD/checkpoint/MonoWAD_latest.pth",
        image_dir="./data/KITTI/object/training/origin_2",
        calib_dir="./data/KITTI/object/training/calib",
        output_dir="./output_vis/clear",
        eval_weather_type="clear",
        domain_name="clear"
    )
