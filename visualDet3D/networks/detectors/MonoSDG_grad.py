import os
import math
import torch

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from visualDet3D.networks.backbones.dla import dla102
from visualDet3D.networks.backbones.dlaup import DLAUp

# Depth / Transformer
from visualDet3D.networks.detectors.dfe import DepthAwareFE
from visualDet3D.networks.detectors.dpe import DepthAwarePosEnc
from visualDet3D.networks.detectors.dtr import DepthAwareTransformer

# Single-DGOD modules 
from visualDet3D.networks.detectors.cyclic_disentangle_monowad import CyclicDisentangleMonoWAD
from visualDet3D.networks.detectors.self_distill_monowad import SelfDistillationMonoWAD

# MonoWAD.py 상단
# from visualDet3D.networks.detectors.gradient_attention import MultiScaleGradAttention


class MonoSDG_grad(nn.Module):
    """
    MonoWAD core:
    - Backbone (DLA102, return_levels=True)
    - Neck (DLAUp)
    - Cyclic Disentanglement -> F_di, F_ds + {L_gc, L_ic}
    - Self-Distillation -> {L_fc, L_cc}
    - Depth FE / PosEnc / Transformer
    + (여기서 추가) RGB gradient 기반 spatial attention으로 F_di를 weighting해서
      depth branch(dfe) 입력으로 사용.
    """
    def __init__(self, backbone_arguments=dict(), num_classes=3,
                 lambda_cd=0.01, lambda_sd=0.01
                #  , att_num_scales: int = 3,
                #  att_learnable_weights: bool = False,
                #  att_use_mscp: bool = False
                ):
        super(MonoSDG_grad, self).__init__()

        # === Backbone / Neck ===
        self.backbone = dla102(pretrained=True, return_levels=True)
        channels = self.backbone.channels
        self.first_level = 3
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]
        self.neck = DLAUp(channels[self.first_level:], scales_list=scales)

        self.output_channel_num = 256

        # === DG modules ===
        self.cyclic = CyclicDisentangleMonoWAD(self.output_channel_num)
        self.self_distill = SelfDistillationMonoWAD(
            ch_e1=256, ch_e2=512, ch_e3=1024,
            teacher_ch=256, num_classes=num_classes
        )

        # === Depth / Transformer ===
        # (F_di, F_ds concat → 512 → 256 proj 구조와 호환 가능하게 유지)
        self.dfe = DepthAwareFE(self.output_channel_num)
        self.depth_embed = nn.Embedding(100, self.output_channel_num)
        self.dpe = DepthAwarePosEnc(self.output_channel_num)
        self.dtr = DepthAwareTransformer(self.output_channel_num)
        self.img_conv = nn.Conv2d(self.output_channel_num, self.output_channel_num, kernel_size=3, padding=1)

        # === RGB gradient-based spatial attention용 kernel 정의 ===
        # 6개의 2D gradient kernel (논문과 동일한 구성)
        sobel_x = torch.tensor(
            [[[-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]]]
        )

        sobel_y = torch.tensor(
            [[[1., 2., 1.],
            [0., 0., 0.],
            [-1., -2., -1.]]]
        )

        roberts_x = torch.tensor(
            [[[1., 0.],
            [0., -1.]]]
        ).view(1, 1, 2, 2)

        roberts_y = torch.tensor(
            [[[0., 1.],
            [-1., 0.]]]
        ).view(1, 1, 2, 2)

        laplacian = torch.tensor(
            [[[0., 1., 0.],
            [1., -4., 1.],
            [0., 1., 0.]]]
        )

        # Scharr X (Sobel의 강화 버전 – edge sensitivity 높음)
        scharr_x = torch.tensor(
            [[[-3., 0., 3.],
            [-10., 0., 10.],
            [-3., 0., 3.]]]
        )

        # 최종 6개 kernel 스택
        kernels = torch.stack([
            sobel_x,
            sobel_y,
            roberts_x,
            roberts_y,
            laplacian,
            scharr_x
        ], dim=0)  # (6,1,k,k)

        self.register_buffer("grad_kernels", kernels)

        # # === Multi-scale Gradient Attention 모듈 추가 ===
        # self.grad_att = MultiScaleGradAttention(
        #     num_scales=att_num_scales,
        #     learnable_weights=att_learnable_weights,
        #     use_mscp=att_use_mscp
        # )

        # loss weight
        self.lambda_cd = float(lambda_cd)
        self.lambda_sd = float(lambda_sd)

        # Debug flag
        self.debug_visualize = True
        self.iter_count = 0

    @torch.no_grad()
    def _get_E123(self, levels):
        """
        DLA return_levels True일 때 출력 6개(level0~5).
        논문 E1/E2/E3에 대응시켜 상위 stage 3개를 사용한다.
        """
        return levels[3], levels[4], levels[5]

    def _compute_rgb_grad_attention(self, images, target_size):
        """
        RGB image → grayscale → gradient kernels(conv) →
        gradient energy → softmax(normalize) → interpolate to F_di size.

        images: (B,3,H_in,W_in)
        target_size: (H_t, W_t) = F_di spatial size (예: 36,160)
        return: attention map A: (B,1,H_t,W_t)
        """
        B, C, H_in, W_in = images.shape
        # RGB → Grayscale (고정 가중치)
        r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b  # (B,1,H_in,W_in)

        # gradient kernels 적용: (B, K, H_in, W_in)
        G = F.conv2d(gray, self.grad_kernels, padding=1)  # (B, K, H_in, W_in)
        # print(f'G shape : {G.shape}') #[1, 6, 288, 1280])
        # gradient energy: 채널 방향 평균 + 절댓값
        grad_energy = G.abs().mean(dim=1, keepdim=True)  # (B,1,H_in,W_in)

        # F_di 해상도(예: 36x160)에 맞게 downsample
        H_t, W_t = target_size
        grad_small = F.interpolate(grad_energy, size=(H_t, W_t),
                                   mode="bilinear", align_corners=False)  # (B,1,H_t,W_t)

        # spatial softmax로 normalize (각 이미지마다 합 1)
        grad_flat = grad_small.view(B, -1)           # (B, H_t*W_t)
        att_flat = F.softmax(grad_flat, dim=1)       # (B, H_t*W_t)
        A = att_flat.view(B, 1, H_t, W_t)            # (B,1,H_t,W_t)

        return A

    def forward(self, x: dict):
        training = bool(x.get("training", False))
        images = x["image"]
        if training:
            self.iter_count += 1

        # Backbone & Neck
        levels = self.backbone(images)
        Fb = self.neck(levels[self.first_level:])  # (B,256,36,160)
        # Fb를 채널별 시각화 진행
        E1, E2, E3 = self._get_E123(levels)

        # bbox2d 체크
        bbox_2d_list = x["bbox2d"] if "bbox2d" in x else None

        # (2) Cyclic Disentanglement
        if bbox_2d_list is not None:
            F_di, F_ds, cd_loss_dict = self.cyclic(
                Fb, bbox_2d_list=bbox_2d_list, image_size=images.shape[-2:]
            )
            L_gc, L_ic = cd_loss_dict["L_gc"], cd_loss_dict["L_ic"]
        else:
            F_di, F_ds, _ = self.cyclic(Fb, bbox_2d_list=None, image_size=images.shape[-2:])
            L_gc = L_ic = torch.zeros(1, device=Fb.device)

        losses = {
            "L_gc": L_gc, "L_ic": L_ic,
            "L_fc": torch.zeros_like(L_gc),
            "L_cc": torch.zeros_like(L_gc)
        }

        # 이렇게 되면 E1, E2, E3에도 영향을 줌.
        # B, C, H, W = F_di.shape  # 보통 (B,256,36,160)

        # # RGB image로부터 attention map A: (B,1,H,W)
        # A = self._compute_rgb_grad_attention(images, target_size=(H, W))
        # F_di = F_di * A  # (B,256,36,160)

        # (3) Self-Distillation — 여기서는 기존 F_di 그대로 사용
        if bbox_2d_list is not None:
            L_fc, L_cc = self.self_distill(
                E1, E2, E3, F_di,
                bbox_2d_list, image_size=images.shape[-2:]
            )
            losses["L_fc"] = L_fc
            losses["L_cc"] = L_cc

        # ============================
        # (4) Depth + Transformer
        # --- 여기서 RGB gradient 기반 spatial attention 적용 ---
        # ============================
        B, C, H, W = F_di.shape  # 보통 (B,256,36,160)

        # RGB image로부터 attention map A: (B,1,H,W)
        A = self._compute_rgb_grad_attention(images, target_size=(H, W))
        self.visualize_grad_attention(images, A, "./feature_depth_vis/attention.png")

        # multi-scale graident
        # A = self.grad_att(images, target_size=(H, W))  # (B,1,H,W)

        # F_di에 attention 곱해서 depth용 feature F_depth 생성
        F_depth = F_di * A  # (B,256,36,160)

        # 원래는 F_di만 dfe에 넣었는데, 이제는 F_depth를 사용
        depth, depth_guide, depth_feat = self.dfe(F_depth)

        # Transformer 부분은 기존 흐름 유지하되, depth 쪽은 F_depth 기준으로 사용해도 됨
        depth_feat = depth_feat.permute(0, 2, 3, 1).view(B, H * W, C)

        depth_guide = depth_guide.argmax(1)
        depth_emb = self.depth_embed(depth_guide).view(B, H * W, C)
        depth_emb = self.dpe(depth_emb, (H, W))

        # img_feat: 여기서는 여전히 F_di 기반으로 유지 (DG 구조 영향 최소화)
        # 이렇게 되면 여기 F_di에 F_depth를 적용하는게 좋지 않을려나?
        img_feat = F_di + self.img_conv(F_di)  # (B,256,36,160)
        img_feat = img_feat.view(B, H * W, C)

        feat = self.dtr(depth_feat, img_feat, depth_emb)
        feat = feat.permute(0, 2, 1).view(B, C, H, W)

        if training:
            # MonoWAD_3D에서는 F_di를 detection feature로 사용하고,
            # depth_pred는 depth loss에 사용하므로 기존 인터페이스 유지
            return F_di, depth, losses
        else:
            return F_di, depth


    @torch.no_grad()
    def visualize_grad_attention(self, images, A, save_path):
        """
        images: (B,3,H,W)
        A: (B,1,h,w)
        """
        B = images.size(0)

        # normalize for visualization
        img_vis = (images - images.min()) / (images.max() - images.min())

        # ↑ interpolate A back to image scale for overlay
        A_up = F.interpolate(A, size=images.shape[-2:], mode="bilinear", align_corners=False)
        A_up = (A_up - A_up.min()) / (A_up.max() - A_up.min())   # normalize

        # create overlay: image + heatmap
        heat = A_up.repeat(1,3,1,1)
        overlay = (0.7 * img_vis + 0.3 * heat)

        # grid로 저장
        grid = vutils.make_grid(overlay, nrow=1)
        vutils.save_image(grid, save_path)
