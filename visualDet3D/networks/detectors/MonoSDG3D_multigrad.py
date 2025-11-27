import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from visualDet3D.networks.utils.registry import DETECTOR_DICT
from visualDet3D.networks.heads.detection_3d_head import AnchorBasedDetection3DHead
from visualDet3D.networks.heads.depth_losses import bin_depths, DepthFocalLoss

#MonoSDG로 변경
from visualDet3D.networks.detectors.MonoSDG_multigrad import MonoSDG_multigrad

# 파일명으로 MonoSDG3D로 변경
@DETECTOR_DICT.register_module
class MonoSDG3D_multigrad(nn.Module):
    """
    train.py가 cfg.detector 전체(edict)를 넘긴다.
    여기서:
      - MonoWAD core 호출 (DG + backbone/neck)
      - Depth/Transformer + 3D Head loss 조립
      - 총합 loss: L_cls + L_reg + L_depth + λ_cd(L_gc+L_ic) + λ_sd(L_fc+L_cc)
    """
    def __init__(self, network_cfg):
        super(MonoSDG3D_multigrad, self).__init__()
        self.network_cfg = network_cfg
        self.obj_types = network_cfg.obj_types

        # # loss weight (config.py에서 설정 가능, 기본 0.01/0.01)
        # self.lambda_cd = float(getattr(network_cfg, "lambda_cd", 0.01))
        # self.lambda_sd = float(getattr(network_cfg, "lambda_sd", 0.01))
        
        extra = getattr(network_cfg, "extra_info", dict())
        self.lambda_cd = getattr(extra, "lambda_cd", 0.003)
        self.lambda_sd = getattr(extra, "lambda_sd", 0.001)
        self.att_num_scales = getattr(extra, "att_num_scales", 3)
        self.att_learnable_weights = getattr(extra, "att_learnable_weights", False)
        self.att_use_mscp = getattr(extra, "att_use_mscp", False)

        # core (MonoWAD)
        self.mono_core = MonoSDG_multigrad(
            num_classes=len(self.obj_types),
            lambda_cd=self.lambda_cd,
            lambda_sd=self.lambda_sd,
            att_num_scales=self.att_num_scales,
            att_learnable_weights=self.att_learnable_weights,
            att_use_mscp=self.att_use_mscp
        )

        # depth / head
        self.depth_loss = DepthFocalLoss(96)
        self.bbox_head = AnchorBasedDetection3DHead(**(network_cfg.head))
        self.mono_core.bbox_head = self.bbox_head  # MonoSDG 내부에서도 head 접근 가능하도록 설정

    # -------- train forward --------
    def train_forward(self, *args):
        """
        데이터셋 collate에 따라 인자 구성이 조금 다르다.
        - len == 6: (images, P2, annotations, bbox2d, bbox3d, depth)
        - len == 5: (images, P2, annotations, bbox2d, bbox3d)  or (images, P2, annotations, bbox2d, bbox3d, depth)
        """
        if len(args) == 6:
            left_images, P2, annotations, bbox2d_list, bbox3d, depth_gt = args
        elif len(args) == 5:
            left_images, P2, annotations, bbox2d_list, bbox3d = args
            depth_gt = None
        else:
            raise ValueError(f"Unexpected input length: {len(args)}")

        # --- core + DG ---
        F_di, depth_pred, dg_losses = self.mono_core(dict(
            image=left_images, P2=P2, bbox2d=bbox2d_list, training=True
        ))
        # dg_losses: {'L_gc','L_ic','L_fc','L_cc'}
        depth_output = depth_pred
        # --- depth/transformer + head ---
        B, C, H, W = F_di.shape
        # print(f'F_di shape : {F_di.shape}') #[1, 256, 36, 160]

        # 여기서는 간단히 F_di를 head에 직접 사용 (기존 MonoWAD 헤드 설계가 256-d 특성에 맞춰져 있음)
        cls_preds, reg_preds = self.bbox_head(dict(features=F_di, P2=P2, image=left_images))
        anchors = self.bbox_head.get_anchor(left_images, P2)
        cls_loss, reg_loss, loss_dict = self.bbox_head.loss(cls_preds, reg_preds, anchors, annotations, P2)
        # print(f"depth_loss={cls_loss.item():.4f}, reg_loss={reg_loss.item():.4f}")
        
        # depth loss
        depth_gt = bin_depths(depth_gt, mode = "LID", depth_min=1, depth_max=80, num_bins=96, target=True)
        if reg_loss.mean() > 0 and not depth_gt is None and not depth_output is None:
            # print(f'depth loss : {depth_gt.shape}') #[1, 72, 320]
            depth_gt = depth_gt.unsqueeze(1)
            depth_loss = 1.0 * self.depth_loss(depth_output, depth_gt)
            reg_loss += depth_loss
            self.depth_output = depth_output.detach()
        else:
            loss_dict['depth_loss'] = torch.zeros_like(reg_loss)

        # print(f"depth_loss={depth_loss.item():.4f}, reg_loss={reg_loss.item():.4f}")

        # --- DG weighted losses (최종 합은 여기서) ---
        L_gc, L_ic = dg_losses["L_gc"], dg_losses["L_ic"]
        L_fc, L_cc = dg_losses["L_fc"], dg_losses["L_cc"]

        L_cd = self.lambda_cd * (L_gc + L_ic)
        L_sd = self.lambda_sd * (L_fc + L_cc)
        l_proposed= L_cd + L_sd 
        # total_loss = cls_loss + reg_loss + loss_depth + L_cd + L_sd

        # 로그용
        loss_dict.update({
            "depth_loss": depth_loss.detach(),
            "L_cd": L_cd.detach(),
            "L_sd": L_sd.detach(),
            "proposed_loss": l_proposed.detach(),
        })

        return cls_loss, reg_loss, l_proposed, loss_dict

    # -------- test forward --------
    @torch.no_grad()
    def test_forward(self, left_images, P2):
        feat, _ = self.mono_core(dict(image=left_images, P2=P2, training=False))
        cls_preds, reg_preds = self.bbox_head(dict(features=feat, P2=P2, image=left_images))
        anchors = self.bbox_head.get_anchor(left_images, P2)
        scores, bboxes, cls_indexes = self.bbox_head.get_bboxes(cls_preds, reg_preds, anchors, P2, left_images)
        # self.visualize_feature_map_grid(feat, 8, save_path="feature_map_grid.png")
        return scores, bboxes, cls_indexes

    # -------- wrapper --------
    def forward(self, inputs):
        # train.py에서 inputs가 list/tuple 형태로 들어옴
        if isinstance(inputs, (list, tuple)) and len(inputs) >= 4:
            return self.train_forward(*inputs)
        else:
            return self.test_forward(*inputs)

    def visualize_feature_map_grid(self, feature_map, num_cols=8, save_path="feature_map_grid.png"):
        """
        feature_map : Tensor or numpy array with shape (B, H, W, C)
                    or (H, W, C) → 둘 다 지원
        num_cols : 한 row당 몇 개의 채널을 표시할지 결정
        """

        # feature_map shape 정리
        if feature_map.ndim == 4:
            feature_map = feature_map[0]  # (H, W, C)
        H, W, C = feature_map.shape

        num_rows = math.ceil(C / num_cols)

        # 전체 크기 설정
        plt.figure(figsize=(num_cols * 2, num_rows * 2))

        for i in range(C):
            plt.subplot(num_rows, num_cols, i + 1)
            plt.imshow(feature_map[:, :, i], cmap="gray")
            plt.axis("off")
            plt.title(f"ch {i}")

        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Feature map saved to {save_path}")
