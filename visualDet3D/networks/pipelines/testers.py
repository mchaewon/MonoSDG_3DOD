"""
    This script contains function snippets for different training settings
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from easydict import EasyDict
from visualDet3D.utils.utils import LossLogger, compound_annotation
from visualDet3D.networks.utils.registry import PIPELINE_DICT
from typing import Tuple, List

@PIPELINE_DICT.register_module
@torch.no_grad()
def test_mono_detection(data, module:nn.Module,
                     writer:SummaryWriter, 
                     loss_logger:LossLogger=None, 
                     global_step:int=None, 
                     cfg:EasyDict=None) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:

    images, P2 = data[0], data[1]
    scores, bbox, obj_index = module([images.cuda().float().contiguous(), torch.tensor(P2).cuda().float()])
    obj_types = [cfg.obj_types[i.item()] for i in obj_index]

    return scores, bbox, obj_types

## inference.py 를 위한 코드
# def _ensure_chw_and_float01(x: torch.Tensor) -> torch.Tensor:
#     # 허용 입력: [B,H,W,3] or [B,3,H,W] / 값 범위 0~1 또는 0~255
#     if x.dim() == 4 and x.shape[1] != 3 and x.shape[-1] == 3:
#         x = x.permute(0, 3, 1, 2)  # NHWC → NCHW
#     x = x.float()
#     if x.max() > 1.5:  # 0~255로 들어온 경우
#         x = x / 255.0
#     return x

# def _normalize(x: torch.Tensor, mean, std):
#     mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1,3,1,1)
#     std  = torch.as_tensor(std,  dtype=x.dtype, device=x.device).view(1,3,1,1)
#     return (x - mean) / std

# def _crop_top_resize_and_adjust_P2(images: torch.Tensor,
#                                    foggy_images: torch.Tensor,
#                                    P2,
#                                    cfg: EasyDict):
#     """
#     입력:
#       images, foggy_images: [B,3,H,W]
#       P2: (3,4) 또는 (1,3,4) 또는 [np(3,4)] 등 다양한 케이스
#     출력:
#       images, foggy_images: 리사이즈/노멀라이즈 완료
#       P2_t: [B,3,4]  ← 배치 차원 유지 (anchors.forward()와 호환)
#     """
#     Ht, Wt = cfg.data.augmentation.cropSize  # (288, 1280)
#     crop_top = int(cfg.data.augmentation.crop_top)
#     mean = cfg.data.augmentation.rgb_mean
#     stds = cfg.data.augmentation.rgb_std

#     # ---- 입력 정규화 ----
#     images = _ensure_chw_and_float01(images)
#     foggy_images = _ensure_chw_and_float01(foggy_images)

#     B, C, H0, W0 = images.shape

#     # ---- P2를 [B,3,4]로 강제 ----
#     # list/tuple -> 첫 요소
#     if isinstance(P2, (list, tuple)):
#         P2 = P2[0]
#     # numpy -> tensor
#     if isinstance(P2, np.ndarray):
#         P2 = torch.from_numpy(P2)

#     # tensor 보장 + dtype/device 맞춤
#     P2_t = torch.as_tensor(P2, dtype=images.dtype, device=images.device)

#     if P2_t.ndim == 2:
#         # (3,4) -> (1,3,4) -> (B,3,4)
#         P2_t = P2_t.unsqueeze(0).expand(B, -1, -1)
#     elif P2_t.ndim == 3:
#         if P2_t.shape[0] == 1 and B > 1:
#             P2_t = P2_t.expand(B, -1, -1)  # (1,3,4) -> (B,3,4)
#         elif P2_t.shape[0] != B:
#             # 배치 크기 안 맞으면 강제 브로드캐스트
#             P2_t = P2_t[:1].expand(B, -1, -1)
#     else:
#         raise ValueError(f"Unexpected P2 shape: {tuple(P2_t.shape)}")

#     # ---- CropTop ----
#     if crop_top > 0 and H0 > crop_top:
#         images = images[:, :, crop_top:, :]
#         foggy_images = foggy_images[:, :, crop_top:, :]
#         Hc, Wc = images.shape[2], images.shape[3]
#     else:
#         Hc, Wc = H0, W0

#     # ---- Resize (to Ht, Wt) ----
#     images = F.interpolate(images, size=(Ht, Wt), mode='bilinear', align_corners=False)
#     foggy_images = F.interpolate(foggy_images, size=(Ht, Wt), mode='bilinear', align_corners=False)

#     # ---- Normalize ----
#     images = _normalize(images, mean, stds)
#     foggy_images = _normalize(foggy_images, mean, stds)

#     # ---- P2 보정 (배치-aware) ----
#     sx = Wt / float(W0)
#     sy = Ht / float(max(1, (H0 - crop_top)))

#     # fx, fy
#     P2_t[:, 0, 0] = P2_t[:, 0, 0] * sx
#     P2_t[:, 1, 1] = P2_t[:, 1, 1] * sy
#     # cx, cy
#     P2_t[:, 0, 2] = P2_t[:, 0, 2] * sx
#     P2_t[:, 1, 2] = (P2_t[:, 1, 2] - crop_top) * sy
#     # tx, ty
#     P2_t[:, 0, 3] = P2_t[:, 0, 3] * sx
#     P2_t[:, 1, 3] = P2_t[:, 1, 3] * sy

#     # anchors.forward() 기준으로 [B,3,4] 보장
#     assert P2_t.ndim == 3 and P2_t.shape[1:] == (3, 4), f"P2_t must be [B,3,4], got {tuple(P2_t.shape)}"
#     return images, foggy_images, P2_t

# @PIPELINE_DICT.register_module
# @torch.no_grad()
# def test_mono_detection(data, module: nn.Module,
#                         writer: SummaryWriter,
#                         loss_logger: LossLogger = None,
#                         global_step: int = None,
#                         cfg: EasyDict = None,
#                         eval_weather_type: str = "clear") -> Tuple[torch.Tensor, torch.Tensor, List[str]]:

#     images, P2, foggy_images = data[0], data[1], data[5]  # 원형 유지

#     # GPU 이동
#     images = images.cuda(non_blocking=True)
#     foggy_images = foggy_images.cuda(non_blocking=True)

#     # 입력이 이미 (3, 288, 1280)으로 전처리되어 있으면 스킵,
#     # 아니면 config의 test 파이프라인과 동일하게 처리 + P2 보정
#     target_h, target_w = cfg.data.augmentation.cropSize  # (288,1280)
#     need_process = not (images.dim() == 4 and images.shape[2] == target_h and images.shape[3] == target_w)

#     if need_process:
#         images, foggy_images, P2_t = _crop_top_resize_and_adjust_P2(images, foggy_images, P2, cfg)
#     else:
#         # 이미 전처리됨: P2만 텐서화
#         P2_t = (P2.clone().detach() if torch.is_tensor(P2) else torch.as_tensor(P2, dtype=images.dtype))
#         # if P2_t.dim() == 2:
#         #     P2_t = P2_t.unsqueeze(0)
#         # P2_t = P2_t.cuda()

#     # 모델 호출 (경고 없애기 위해 torch.tensor → as_tensor/clone 사용)
#     # assert P2_t.shape == (3, 4), f"P2_t must be (3,4), got {tuple(P2_t.shape)}"
#     scores, bbox, obj_index = module(
#         [images.contiguous(),
#          P2_t.contiguous(),
#          foggy_images.contiguous()],
#         eval_weather_type=eval_weather_type
#     )

#     obj_types = [cfg.obj_types[i.item()] for i in obj_index]
#     return scores, bbox, obj_types
