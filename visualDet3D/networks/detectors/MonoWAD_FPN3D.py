import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict

from visualDet3D.networks.utils.registry import DETECTOR_DICT
from visualDet3D.networks.heads.detection_3d_head import AnchorBasedDetection3DHead
from visualDet3D.networks.heads.depth_losses import bin_depths, DepthFocalLoss

from visualDet3D.networks.detectors.MonoWAD_FPN import MonoWAD_FPN  # 또는 MonoWAD_FPN을 import해서 사용


@DETECTOR_DICT.register_module
class MonoWAD_FPN3D(nn.Module):
    def __init__(self, network_cfg):
        super(MonoWAD_FPN3D, self).__init__()
        self.network_cfg = network_cfg
        self.obj_types = network_cfg.obj_types

        # self.lambda_cd = float(getattr(network_cfg, "lambda_cd", 0.01))
        # self.lambda_sd = float(getattr(network_cfg, "lambda_sd", 0.01))
        # self.lambda_edge = float(getattr(network_cfg, "lambda_edge", 0.01))  # edge loss 가중치
        # self.k_geom = float(getattr(network_cfg, "k_geom", 32))  
        # self.alpha_var = float(getattr(network_cfg, "alpha_var", 1.0))  
        # self.beta_grad = float(getattr(network_cfg, "beta_grad", 1.0))  
        # self.use_geom_select = getattr(network_cfg, "use_geom_select", False)

        extra = getattr(network_cfg, "extra_args", edict())

        self.lambda_cd = getattr(extra, "lambda_cd", 0.003)
        self.lambda_sd = getattr(extra, "lambda_sd", 0.001)
        self.lambda_edge = getattr(extra, "lambda_edge", 0.001)

        self.k_geom = getattr(extra, "k_geom", 32)
        self.alpha_var = getattr(extra, "alpha_var", 1.0)
        self.beta_grad = getattr(extra, "beta_grad", 1.0)
        self.use_geom_select = getattr(extra, "use_geom_select", False)
        

        # core (MonoWAD / MonoWAD_FPN)
        self.mono_core = MonoWAD_FPN(
            backbone_arguments=getattr(network_cfg, "mono_backbone", dict()),
            num_classes=len(self.obj_types),
            k_geom= self.k_geom, 
            alpha_var = self.alpha_var,
            beta_grad = self.beta_grad,
            use_geom_select = self.use_geom_select
        )

        # depth / head
        self.depth_loss = DepthFocalLoss(96)
        self.bbox_head = AnchorBasedDetection3DHead(**(network_cfg.head))

        # 채널 스코어 가중치 (edge loss용)
        self.alpha_var = getattr(network_cfg, "edge_alpha_var", 1.0)
        self.beta_grad = getattr(network_cfg, "edge_beta_grad", 1.0)

    # ---- Sobel for single-channel ----
    def sobel_single(self, x):
        # x: [B,1,H,W]
        device = x.device
        kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],
                          dtype=torch.float32, device=device).reshape(1,1,3,3)
        ky = kx.transpose(2,3)

        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.sqrt(gx*gx + gy*gy + 1e-6)

    # ---- Sobel per-channel for F_geom ----
    def sobel_per_channel(self, x):
        """
        x: [B,k,H,W]
        return: edge_maps [B,k,H,W]
        """
        B, k, H, W = x.shape
        x_flat = x.view(B * k, 1, H, W)

        device = x.device
        kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],
                          dtype=torch.float32, device=device).reshape(1,1,3,3)
        ky = kx.transpose(2,3)

        gx = F.conv2d(x_flat, kx, padding=1)
        gy = F.conv2d(x_flat, ky, padding=1)
        edge = torch.sqrt(gx * gx + gy * gy + 1e-6)

        edge = edge.view(B, k, H, W)
        return edge

    def _channel_score(self, F_geom, geom_edges):
        """
        F_geom:    [B,k,H,W]
        geom_edges:[B,k,H,W]  (Sobel 결과)
        채널별 스코어 S_i = alpha * Var_i + beta * Grad_i 계산
        """
        B, k, H, W = F_geom.shape

        # 1) 채널 분산
        ch_var = F_geom.var(dim=(0, 2, 3), unbiased=False)   # [k]

        # 2) 채널 gradient 에너지 (edge magnitude 평균)
        ch_grad = geom_edges.mean(dim=(0, 2, 3))             # [k]

        # 3) score
        score = self.alpha_var * ch_var + self.beta_grad * ch_grad   # [k]
        return score

    def train_forward(self, *args):
        if len(args) == 6:
            left_images, P2, annotations, bbox2d_list, bbox3d, depth_gt = args
        else:
            left_images, P2, annotations, bbox2d_list, bbox3d = args
            depth_gt = None

        # === MonoWAD_FPN 실행 ===
        if self.use_geom_select: # True
            F_di, depth_pred, dg_losses, extra = self.mono_core(dict(
                image=left_images,
                P2=P2,
                bbox2d=bbox2d_list,
                training=True
            ))
            F_geom = extra["F_geom"]   # [B,k_geom,H,W]
        else:
            F_di, depth_pred, dg_losses = self.mono_core(dict(
                image=left_images,
                P2=P2,
                bbox2d=bbox2d_list,
                training=True
            ))

        # === detection loss ===
        cls_preds, reg_preds = self.bbox_head(dict(features=F_di, P2=P2, image=left_images))
        anchors = self.bbox_head.get_anchor(left_images, P2)
        cls_loss, reg_loss, loss_dict = self.bbox_head.loss(
            cls_preds, reg_preds, anchors, annotations, P2
        )

        # === depth loss ===
        if depth_gt is not None:
            depth_gt_bin = bin_depths(depth_gt, mode="LID",
                                      depth_min=1, depth_max=80,
                                      num_bins=96, target=True)
            depth_gt_bin = depth_gt_bin.unsqueeze(1)   # [B,1,H,W]
            depth_loss = self.depth_loss(depth_pred, depth_gt_bin)
            reg_loss += depth_loss
            loss_dict["depth_loss"] = depth_loss.detach()
        else:
            depth_gt_bin = None
            loss_dict["depth_loss"] = torch.zeros_like(reg_loss)

        if self.use_geom_select:
            # ================================
            #      🔥 Geometry Edge Loss
            # ================================
            if depth_gt_bin is not None:
                # 1) depth edge (GT)
                depth_edge = self.sobel_single(depth_gt_bin.float())   # [B,1,H,W]

                # 2) geometry edge per-channel
                geom_edges = self.sobel_per_channel(F_geom.float())    # [B,k_geom,H,W]

                # 3) 채널 score 계산
                ch_score = self._channel_score(F_geom, geom_edges)     # [k_geom]

                # 4) softmax로 가중치 생성
                w = F.softmax(ch_score, dim=0).view(1, -1, 1, 1)       # [1,k,1,1]

                # 5) weighted sum of edge maps → [B,1,H,W]
                geom_edge = (geom_edges * w).sum(dim=1, keepdim=True)

                # 6) L1 edge consistency
                L_edge = F.l1_loss(geom_edge, depth_edge)

                reg_loss += self.lambda_edge * L_edge
                loss_dict["L_edge"] = L_edge.detach()
            else:
                loss_dict["L_edge"] = torch.zeros_like(reg_loss)

        # === DG losses ===
        L_cd = self.lambda_cd * (dg_losses["L_gc"] + dg_losses["L_ic"])
        L_sd = self.lambda_sd * (dg_losses["L_fc"] + dg_losses["L_cc"])
        l_proposed = L_cd + L_sd

        loss_dict.update({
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
        return scores, bboxes, cls_indexes

    # -------- wrapper --------
    def forward(self, inputs):
        if isinstance(inputs, (list, tuple)) and len(inputs) >= 4:
            return self.train_forward(*inputs)
        else:
            return self.test_forward(*inputs)
