# import os
# import cv2
# import torch
# import argparse
# import numpy as np
# import torch.nn.functional as F
# from _path_init import *
# from easydict import EasyDict
# from visualDet3D.utils.utils import cfg_from_file, draw_3D_box
# from visualDet3D.networks.utils.registry import DETECTOR_DICT, PIPELINE_DICT
# from visualDet3D.networks.utils import BBox3dProjector, BackProjection


# # =============================
# # 1️⃣ KITTI용 calib loader
# # =============================
# def load_P2_from_kitti(calib_path):
#     with open(calib_path, "r") as f:
#         for line in f.readlines():
#             if line.startswith("P2:"):
#                 vals = [float(x) for x in line.strip().split()[1:]]
#                 return np.array(vals).reshape(3, 4)
#     raise ValueError(f"P2 not found in {calib_path}")


# # =============================
# # 2️⃣ Virtual KITTI용 intrinsic parser
# # =============================
# def parse_vkitti_intrinsics(intrinsic_path):
#     """Return {(frame, cam): K(3x3)} dict"""
#     K_dict = {}
#     with open(intrinsic_path, "r") as f:
#         lines = f.readlines()[1:]  # skip header
#     for line in lines:
#         parts = line.strip().split()
#         frame, cam = int(parts[0]), int(parts[1])
#         fx, fy, cx, cy = map(float, parts[2:6])
#         K = np.array([[fx, 0, cx],
#                       [0, fy, cy],
#                       [0, 0, 1]], dtype=np.float32)
#         K_dict[(frame, cam)] = K
#     return K_dict


# def compute_P2_from_vkitti(K_dict, frame_id=0, cam_id=0):
#     """Use only intrinsic (ignore extrinsic). Return [K|0] (3x4)"""
#     if (frame_id, cam_id) not in K_dict:
#         raise KeyError(f"No intrinsic for frame={frame_id}, cam={cam_id}")
#     K = K_dict[(frame_id, cam_id)]
#     P2 = np.hstack([K, np.zeros((3, 1), dtype=K.dtype)])
#     return P2


# # =============================
# # 3️⃣ 전처리 함수 (cfg.data.augmentation 기반)
# # =============================
# def preprocess_image(image, cfg):
#     mean = cfg.data.augmentation.rgb_mean
#     stds = cfg.data.augmentation.rgb_std
#     crop_top = int(cfg.data.augmentation.crop_top)
#     Ht, Wt = cfg.data.augmentation.cropSize  # (288,1280)

#     H0, W0 = image.shape[:2]

#     # Convert BGR→RGB + float + normalize(0~1)
#     rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
#     tensor_img = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()

#     # Crop top
#     if crop_top > 0 and H0 > crop_top:
#         tensor_img = tensor_img[:, :, crop_top:, :]
#         Hc, Wc = tensor_img.shape[2:]
#     else:
#         Hc, Wc = H0, W0

#     # Resize
#     tensor_img = F.interpolate(tensor_img, size=(Ht, Wt), mode='bilinear', align_corners=False)

#     # Normalize
#     mean = torch.tensor(mean, dtype=tensor_img.dtype).view(1, 3, 1, 1)
#     stds = torch.tensor(stds, dtype=tensor_img.dtype).view(1, 3, 1, 1)
#     tensor_img = (tensor_img - mean) / stds

#     # Scale factor (for P2 adjust)
#     sx = Wt / float(W0)
#     sy = Ht / float(max(1, (H0 - crop_top)))
#     return tensor_img.cuda(), sx, sy, crop_top


# # =============================
# # 4️⃣ 메인 inference 함수
# # =============================
# @torch.no_grad()
# def inference_monowad_pipeline(config,
#                                checkpoint,
#                                image_dir,
#                                calib_root,
#                                output_dir,
#                                dataset_type="kitti",
#                                eval_weather_type="clear",
#                                domain_name="clear",
#                                cam_id=0):

#     os.makedirs(output_dir, exist_ok=True)
#     cfg = cfg_from_file(config)

#     # ---- 모델 로드 ----
#     model = DETECTOR_DICT[cfg.detector.name](cfg.detector).cuda().eval()
#     state_dict = torch.load(checkpoint, map_location="cuda:0")
#     model.load_state_dict(state_dict, strict=False)
#     print(f"✅ Loaded checkpoint: {checkpoint}")

#     test_func = PIPELINE_DICT[cfg.trainer.test_func]
#     projector = BBox3dProjector().cuda()
#     backprojector = BackProjection().cuda()

#     # ---- VKITTI용 intrinsic ----
#     if dataset_type.lower() == "vkitti":
#         intrinsic_path = os.path.join(calib_root, "intrinsic.txt")
#         print(f"🔹 Loading VKITTI intrinsic: {intrinsic_path}")
#         K_dict = parse_vkitti_intrinsics(intrinsic_path)
#     else:
#         K_dict = None

#     # ---- 이미지 리스트 ----
#     image_list = sorted([f for f in os.listdir(image_dir)
#                          if f.endswith(('.png', '.jpg'))])

#     # ---- Inference Loop ----
#     for name in image_list:
#         img_path = os.path.join(image_dir, name)
#         img = cv2.imread(img_path)
#         if img is None:
#             continue

#         # === Load or Compute P2 ===
#         if dataset_type.lower() == "vkitti":
#             frame_id = int(''.join(filter(str.isdigit, name)))
#             P2 = compute_P2_from_vkitti(K_dict, frame_id=frame_id, cam_id=cam_id)
#         else:
#             calib_path = os.path.join(calib_root, name.replace(".png", ".txt").replace(".jpg", ".txt"))
#             P2 = load_P2_from_kitti(calib_path)

#         # === Preprocess ===
#         tensor_img, sx, sy, crop_top = preprocess_image(img, cfg)
#         foggy_img = torch.zeros_like(tensor_img)

#         # === Adjust P2 ===
#         P2_t = torch.tensor(P2, dtype=torch.float32)
#         P2_t[0, 0] *= sx
#         P2_t[1, 1] *= sy
#         P2_t[0, 2] = P2_t[0, 2] * sx
#         P2_t[1, 2] = (P2_t[1, 2] - crop_top) * sy
#         P2_t[0, 3] *= sx
#         P2_t[1, 3] *= sy
#         P2_t = P2_t.unsqueeze(0).cuda()

#         print(f"[INFO] fx={P2_t[0,0,0]:.2f}, fy={P2_t[0,1,1]:.2f}, cx={P2_t[0,0,2]:.2f}, cy={P2_t[0,1,2]:.2f}")
#         print(f"[INFO] P2[2,:]={P2_t[0,2,:].cpu().numpy()}")

#         # === Inference ===
#         scores, bboxes, obj_names = test_func(
#             data=[tensor_img, P2_t, None, None, None, foggy_img],
#             module=model,
#             writer=None,
#             loss_logger=None,
#             global_step=0,
#             cfg=cfg,
#             eval_weather_type=eval_weather_type
#         )

#         if len(scores) == 0:
#             print(f"[WARN] No detections for {name}")
#             continue

#         bbox_2d = bboxes[:, 0:4]
#         bbox_3d_state = bboxes[:, 4:]

#         bbox_3d_state_3d = backprojector(bbox_3d_state, P2_t.squeeze(0))
#         _, bbox_3d_corner_homo, _ = projector(bbox_3d_state_3d, P2_t.squeeze(0))

#         rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         for box in bbox_3d_corner_homo:
#             rgb_image = draw_3D_box(rgb_image, box.cpu().numpy().T)

#         save_path = os.path.join(output_dir, f"{domain_name}_{name}")
#         cv2.imwrite(save_path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
#         print(f"[{domain_name}] Saved: {save_path}")


# # =============================
# # 5️⃣ CLI
# # =============================
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="MonoWAD Inference (KITTI / Virtual KITTI)")
#     parser.add_argument("--config", type=str, default="config/config.py")
#     parser.add_argument("--checkpoint", type=str, default="./workdirs/MonoWAD/checkpoint/MonoWAD_latest.pth")
#     parser.add_argument("--image_dir", type=str, required=True)
#     parser.add_argument("--calib_root", type=str, required=True)
#     parser.add_argument("--output_dir", type=str, default="./output_vis")
#     parser.add_argument("--dataset_type", type=str, choices=["kitti", "vkitti"], default="kitti")
#     parser.add_argument("--weather", type=str, default="clear")
#     parser.add_argument("--domain", type=str, default="clear")
#     parser.add_argument("--cam_id", type=int, default=0)
#     args = parser.parse_args()

#     inference_monowad_pipeline(
#         config=args.config,
#         checkpoint=args.checkpoint,
#         image_dir=args.image_dir,
#         calib_root=args.calib_root,
#         output_dir=args.output_dir,
#         dataset_type=args.dataset_type,
#         eval_weather_type=args.weather,
#         domain_name=args.domain,
#         cam_id=args.cam_id
#     )

# v2 
import os
import cv2
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from _path_init import *
from easydict import EasyDict
from visualDet3D.utils.utils import cfg_from_file, draw_3D_box
from visualDet3D.networks.utils.registry import DETECTOR_DICT, PIPELINE_DICT
from visualDet3D.networks.utils import BBox3dProjector, BackProjection


# =============================
# 1️⃣ KITTI용 calib loader
# =============================
def load_P2_from_kitti(calib_path):
    with open(calib_path, "r") as f:
        for line in f.readlines():
            if line.startswith("P2:"):
                vals = [float(x) for x in line.strip().split()[1:]]
                return np.array(vals).reshape(3, 4)
    raise ValueError(f"P2 not found in {calib_path}")


# =============================
# 2️⃣ Virtual KITTI intrinsic / extrinsic parser
# =============================
def parse_vkitti_intrinsics(intrinsic_path):
    """Return {(frame, cam): K(3x3)} dict"""
    K_dict = {}
    with open(intrinsic_path, "r") as f:
        lines = f.readlines()[1:]  # skip header
    for line in lines:
        parts = line.strip().split()
        frame, cam = int(parts[0]), int(parts[1])
        fx, fy, cx, cy = map(float, parts[2:6])
        K = np.array([[fx, 0, cx],
                      [0, fy, cy],
                      [0, 0, 1]], dtype=np.float32)
        K_dict[(frame, cam)] = K
    return K_dict


def parse_vkitti_extrinsics(extrinsic_path):
    """Return raw text dict (each line parsed by space)"""
    RT_dict = {}
    with open(extrinsic_path, "r") as f:
        lines = f.readlines()[1:]  # skip header
    for line in lines:
        parts = line.strip().split()
        frame, cam = int(parts[0]), int(parts[1])
        RT_dict[(frame, cam)] = parts
    return RT_dict


# def compute_P2_from_vkitti(K_dict, RT_dict, frame_id=0, cam_id=0):
#     """Use intrinsic + rotation R (no translation) for proper rectified P2"""
#     if (frame_id, cam_id) not in K_dict or (frame_id, cam_id) not in RT_dict:
#         raise KeyError(f"No entry for frame={frame_id}, cam={cam_id}")

#     K = K_dict[(frame_id, cam_id)]
#     parts = RT_dict[(frame_id, cam_id)]

#     # ✅ extrinsic에서 회전행렬 R만 사용 (t는 무시)
#     R = np.array([
#         [float(parts[2]),  float(parts[3]),  float(parts[4])],
#         [float(parts[6]),  float(parts[7]),  float(parts[8])],
#         [float(parts[10]), float(parts[11]), float(parts[12])]
#     ], dtype=np.float32)

#     # rectified projection: [K @ R | 0]
#     P2 = np.hstack([K @ R, np.zeros((3, 1), dtype=np.float32)])
#     return P2

# def compute_P2_from_vkitti(K_dict, RT_dict, frame_id=0, cam_id=0):
#     """
#     Virtual KITTI intrinsic/extrinsic → KITTI style P2 변환 (MonoWAD 호환)
#     """
#     key = (frame_id, cam_id)
#     if key not in K_dict or key not in RT_dict:
#         raise KeyError(f"[VKITTI] Missing entry for frame={frame_id}, cam={cam_id}")

#     K = K_dict[key]
#     parts = RT_dict[key]

#     # camera->world extrinsic (VKITTI)
#     R_cw = np.array([
#         [float(parts[2]),  float(parts[3]),  float(parts[4])],
#         [float(parts[6]),  float(parts[7]),  float(parts[8])],
#         [float(parts[10]), float(parts[11]), float(parts[12])]
#     ], dtype=np.float32)
#     t_cw = np.array([[float(parts[5])],
#                      [float(parts[9])],
#                      [float(parts[13])]], dtype=np.float32)

#     # world->camera
#     R_wc = R_cw.T
#     t_wc = -R_wc @ t_cw

#     # ✅ 좌표계 변환 (VKITTI → KITTI)
#     R_axis = np.diag([-1, 1, -1]).astype(np.float32)  # flip X,Z
#     R_wc_fixed = R_axis @ R_wc
#     t_wc_fixed = R_axis @ t_wc

#     # ✅ projection
#     P_full = K @ np.hstack([R_wc_fixed, t_wc_fixed])

#     # ✅ rectified pinhole P2
#     P2 = np.zeros((3, 4), dtype=np.float32)
#     P2[0, 0] = abs(P_full[0, 0])
#     P2[1, 1] = abs(P_full[1, 1])
#     P2[0, 2] = P_full[0, 2]
#     P2[1, 2] = P_full[1, 2]
#     P2[0, 3] = P_full[0, 3]
#     P2[1, 3] = P_full[1, 3]
#     P2[2, 2] = 1.0

#     return P2

def compute_P2_from_vkitti(K_dict, RT_dict, frame_id=0, cam_id=0):
    """
    Virtual KITTI intrinsic/extrinsic → KITTI-style P2 변환 (MonoWAD 호환)
    완전한 좌표계 + translation 교정 포함 버전
    """
    key = (frame_id, cam_id)
    if key not in K_dict or key not in RT_dict:
        raise KeyError(f"[VKITTI] Missing entry for frame={frame_id}, cam={cam_id}")

    K = K_dict[key]
    parts = RT_dict[key]

    # camera→world extrinsic
    R_cw = np.array([
        [float(parts[2]),  float(parts[3]),  float(parts[4])],
        [float(parts[6]),  float(parts[7]),  float(parts[8])],
        [float(parts[10]), float(parts[11]), float(parts[12])]
    ], dtype=np.float32)
    t_cw = np.array([[float(parts[5])],
                     [float(parts[9])],
                     [float(parts[13])]], dtype=np.float32)

    # world→camera
    R_wc = R_cw.T
    t_wc = -R_wc @ t_cw

    # 좌표계 변환 (VKITTI → KITTI)
    R_fix = np.diag([-1, -1, 1]).astype(np.float32)  # flip X,Y only
    R_wc_fixed = R_fix @ R_wc
    t_wc_fixed = R_fix @ t_wc

    # translation 스케일 보정
    t_wc_fixed *= 0.001  # m→픽셀 스케일 조정

    # projection matrix
    P_full = K @ np.hstack([R_wc_fixed, t_wc_fixed])

    # rectified pinhole
    P2 = np.zeros((3, 4), dtype=np.float32)
    P2[0, 0] = abs(P_full[0, 0])
    P2[1, 1] = abs(P_full[1, 1])
    P2[0, 2] = P_full[0, 2]
    P2[1, 2] = P_full[1, 2]
    P2[0, 3] = P_full[0, 3]
    P2[1, 3] = P_full[1, 3]
    P2[2, 2] = 1.0

    return P2


# =============================
# 3️⃣ 전처리 함수 (cfg.data.augmentation 기반)
# =============================
def preprocess_image(image, cfg):
    mean = cfg.data.augmentation.rgb_mean
    stds = cfg.data.augmentation.rgb_std
    crop_top = int(cfg.data.augmentation.crop_top)
    Ht, Wt = cfg.data.augmentation.cropSize  # (288,1280)

    H0, W0 = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
    tensor_img = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()

    # Crop top
    if crop_top > 0 and H0 > crop_top:
        tensor_img = tensor_img[:, :, crop_top:, :]
        Hc, Wc = tensor_img.shape[2:]
    else:
        Hc, Wc = H0, W0

    # Resize
    tensor_img = F.interpolate(tensor_img, size=(Ht, Wt), mode='bilinear', align_corners=False)

    # Normalize
    mean = torch.tensor(mean, dtype=tensor_img.dtype).view(1, 3, 1, 1)
    stds = torch.tensor(stds, dtype=tensor_img.dtype).view(1, 3, 1, 1)
    tensor_img = (tensor_img - mean) / stds

    # Scale factor (for P2 adjust)
    sx = Wt / float(W0)
    sy = Ht / float(max(1, (H0 - crop_top)))
    return tensor_img.cuda(), sx, sy, crop_top


# =============================
# 4️⃣ inference main
# =============================
@torch.no_grad()
def inference_monowad_pipeline(config,
                               checkpoint,
                               image_dir,
                               calib_root,
                               output_dir,
                               dataset_type="kitti",
                               eval_weather_type="clear",
                               domain_name="clear",
                               cam_id=0):

    os.makedirs(output_dir, exist_ok=True)
    cfg = cfg_from_file(config)

    # ---- 모델 로드 ----
    model = DETECTOR_DICT[cfg.detector.name](cfg.detector).cuda().eval()
    state_dict = torch.load(checkpoint, map_location="cuda:0")
    model.load_state_dict(state_dict, strict=False)
    print(f"✅ Loaded checkpoint: {checkpoint}")

    test_func = PIPELINE_DICT[cfg.trainer.test_func]
    projector = BBox3dProjector().cuda()
    backprojector = BackProjection().cuda()

    # ---- VKITTI용 calibration ----
    if dataset_type.lower() == "vkitti":
        intrinsic_path = os.path.join(calib_root, "intrinsic.txt")
        extrinsic_path = os.path.join(calib_root, "extrinsic.txt")
        print(f"🔹 Loading VKITTI calibration: {intrinsic_path}, {extrinsic_path}")
        K_dict = parse_vkitti_intrinsics(intrinsic_path)
        RT_dict = parse_vkitti_extrinsics(extrinsic_path)
    else:
        K_dict, RT_dict = None, None

    # ---- 이미지 리스트 ----
    image_list = sorted([f for f in os.listdir(image_dir)
                         if f.endswith(('.png', '.jpg'))])

    # ---- Inference Loop ----
    for name in image_list:
        img_path = os.path.join(image_dir, name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # === Load or Compute P2 ===
        if dataset_type.lower() == "vkitti":
            frame_id = int(''.join(filter(str.isdigit, name)))
            P2 = compute_P2_from_vkitti(K_dict, RT_dict, frame_id=frame_id, cam_id=cam_id)
        else:
            calib_path = os.path.join(calib_root, name.replace(".png", ".txt").replace(".jpg", ".txt"))
            P2 = load_P2_from_kitti(calib_path)

        # === Preprocess ===
        tensor_img, sx, sy, crop_top = preprocess_image(img, cfg)
        foggy_img = torch.zeros_like(tensor_img)

        # === Adjust P2 ===
        P2_t = torch.tensor(P2, dtype=torch.float32)
        P2_t[0, 0] *= sx
        P2_t[1, 1] *= sy
        # P2_t[0, 2] = P2_t[0, 2] * sx
        # P2_t[1, 2] = (P2_t[1, 2] - crop_top) * sy
        P2_t[0, 3] *= sx
        P2_t[1, 3] *= sy
        P2_t = P2_t.unsqueeze(0).cuda()

        print(f"[INFO] fx={P2_t[0,0,0]:.2f}, fy={P2_t[0,1,1]:.2f}, cx={P2_t[0,0,2]:.2f}, cy={P2_t[0,1,2]:.2f}")
        print(f"[INFO] P2[2,:]={P2_t[0,2,:].cpu().numpy()}")

        # === Inference ===
        scores, bboxes, obj_names = test_func(
            data=[tensor_img, P2_t, None, None, None, foggy_img],
            module=model,
            writer=None,
            loss_logger=None,
            global_step=0,
            cfg=cfg,
            eval_weather_type=eval_weather_type
        )

        if len(scores) == 0:
            print(f"[WARN] No detections for {name}")
            continue

        bbox_2d = bboxes[:, 0:4]
        bbox_3d_state = bboxes[:, 4:]

        bbox_3d_state_3d = backprojector(bbox_3d_state, P2_t.squeeze(0))
        _, bbox_3d_corner_homo, _ = projector(bbox_3d_state_3d, P2_t.squeeze(0))

        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for box in bbox_3d_corner_homo:
            rgb_image = draw_3D_box(rgb_image, box.cpu().numpy().T)

        save_path = os.path.join(output_dir, f"{domain_name}_{name}")
        cv2.imwrite(save_path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
        print(f"[{domain_name}] Saved: {save_path}")


# =============================
# 5️⃣ CLI
# =============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MonoWAD Inference (KITTI / Virtual KITTI)")
    parser.add_argument("--config", type=str, default="config/config.py")
    parser.add_argument("--checkpoint", type=str, default="./workdirs/MonoWAD/checkpoint/MonoWAD_latest.pth")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--calib_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./output_vis")
    parser.add_argument("--dataset_type", type=str, choices=["kitti", "vkitti"], default="kitti")
    parser.add_argument("--weather", type=str, default="clear")
    parser.add_argument("--domain", type=str, default="clear")
    parser.add_argument("--cam_id", type=int, default=0)
    args = parser.parse_args()

    inference_monowad_pipeline(
        config=args.config,
        checkpoint=args.checkpoint,
        image_dir=args.image_dir,
        calib_root=args.calib_root,
        output_dir=args.output_dir,
        dataset_type=args.dataset_type,
        eval_weather_type=args.weather,
        domain_name=args.domain,
        cam_id=args.cam_id
    )

