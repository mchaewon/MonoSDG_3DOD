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
from visualDet3D.networks.detectors.MonoSDG import _to_box_tensors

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
	    [[[1., 0., 0.],
	      [0., -1., 0.],
	      [0., 0., 0.]]]
	)

        roberts_y = torch.tensor(
            [[[0., 1., 0.],
              [-1., 0., 0.],
              [0., 0., 0.]]]
        )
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

        # Debug flag: 시각화는 기본 off (켜면 학습 중 vis_interval iter마다 한 번만 저장)
        self.debug_visualize = False
        self.vis_interval = 1000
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
        Modified: Softmax 대신 Sigmoid 사용
        """
        B, C, H_in, W_in = images.shape
        
        # 1. RGB -> Grayscale
        # (메모리 효율을 위해 슬라이싱 대신 바로 계산 가능)
        gray = 0.2989 * images[:, 0:1] + 0.5870 * images[:, 1:2] + 0.1140 * images[:, 2:3]

        # 2. Gradient Kernels 적용
        # padding=1은 3x3 커널에 적합합니다.
        G = F.conv2d(gray, self.grad_kernels, padding=1)

        # 3. Gradient Energy (평균)
        grad_energy = G.abs().mean(dim=1, keepdim=True)

        # 4. Interpolate
        H_t, W_t = target_size
        grad_small = F.interpolate(grad_energy, size=(H_t, W_t),
                                   mode="bilinear", align_corners=False)

        # 5. [중요 수정] Normalize
        # 방법 A: Sigmoid (추천 - 독립적인 강도 유지)
        # temperature(T)를 나누어주면 분포를 조절할 수 있습니다 (T<1: sharp, T>1: soft)
        # 보통 그냥 sigmoid만 써도 충분합니다.
        A = torch.sigmoid(grad_small) 
        
        # 방법 B: Min-Max Scaling (가장 강한 에지는 1, 없는 건 0)
        # flat = grad_small.view(B, -1)
        # min_v = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        # max_v = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        # A = (grad_small - min_v) / (max_v - min_v + 1e-6)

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
        # [fix] 평가 시 bbox2d=None 순회 TypeError, 빈 프레임 (0,) shape -> (0, 4)
        new_bbox_list = _to_box_tensors(x.get("bbox2d", None), Fb.device)

        # (2) Cyclic Disentanglement
        if training and new_bbox_list is not None:
            F_di, F_ds, cd_loss_dict = self.cyclic(Fb, bbox_2d_list=new_bbox_list, image_size=images.shape[-2:])
            L_gc, L_ic = cd_loss_dict["L_gc"], cd_loss_dict["L_ic"]
            # F_di shape : torch.Size([1, 256, 36, 160])
            # F_ds shape : torch.Size([1, 256, 36, 160])

            L_fc, L_cc = self.self_distill(E1, E2, E3, F_di, new_bbox_list, roi_cls_func=self.bbox_head.forward_roi,
                                           image_size=images.shape[-2:])

            losses = {"L_gc": L_gc, "L_ic": L_ic, "L_fc": L_fc, "L_cc": L_cc}

            
        else:
            # 테스트 모드용 (no GT)
            F_di, F_ds, _ = self.cyclic(Fb, bbox_2d_list=None, image_size=images.shape[-2:])

        # ============================
        # (4) Depth + Transformer
        # --- 여기서 RGB gradient 기반 spatial attention 적용 ---
        # ============================
        B, C, H, W = F_di.shape  # 보통 (B,256,36,160)

        # RGB image로부터 attention map A: (B,1,H,W)
        A = self._compute_rgb_grad_attention(images, target_size=(H, W))
        # [fix] 매 forward마다 저장(폴더가 없으면 FileNotFoundError) -> debug 플래그 + 주기로 제한
        if self.debug_visualize and training and self.iter_count % self.vis_interval == 0:
            os.makedirs(os.path.dirname("./feature_depth_vis/attention.png"), exist_ok=True)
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

        # [fix] 기존에는 F_di를 반환해 gradient attention/DFE/DTR 결과(feat)가 head에 전달되지 않았음.
        #       (attention A는 depth loss에만 영향, DTR 파라미터는 학습되지 않음) -> feat을 head 입력으로 반환.
        if training:
            return feat, depth, losses
        else:
            return feat, depth


    @torch.no_grad()
    def visualize_grad_attention(self, images, A, save_path, cmap_name='inferno'):
        """
        images: (B, 3, H, W) - 정규화된 입력 이미지
        A: (B, 1, h, w) - Attention Map
        """
        # 1. Attention Map을 이미지 크기로 Upsampling
        # (B, 1, H, W)
        A_up = F.interpolate(A, size=images.shape[-2:], mode="bilinear", align_corners=False)

        # 2. 배치 내의 이미지들을 하나씩 처리 (Colormap 적용을 위해)
        output_images = []
        
        # CPU로 내리고 Numpy로 변환
        images_np = images.cpu().numpy()
        A_np = A_up.cpu().numpy()

        # Colormap 객체 가져오기
        cmap = plt.get_cmap(cmap_name)

        for i in range(images.size(0)):
            # --- (1) 원본 이미지 준비 ---
            img = images_np[i].transpose(1, 2, 0) # (H, W, 3)
            # Min-Max Normalize (시각화를 위해 0~1로 맞춤)
            img = (img - img.min()) / (img.max() - img.min())

            # --- (2) Attention Map 준비 ---
            attn = A_np[i, 0] # (H, W)
            # Min-Max Normalize (0~1) -> 중요: 맵 별로 상대적인 강도를 보기 위함
            attn = (attn - attn.min()) / (attn.max() - attn.min())
            
            # --- (3) Colormap 적용 (핵심!) ---
            # cmap(attn)은 RGBA (H, W, 4)를 반환하므로 RGB (H, W, 3)만 취함
            heatmap = cmap(attn)[:, :, :3] 

            # --- (4) 섞기 (Overlay) ---
            # heatmap을 50%, 원본을 50% 섞음
            overlay = 0.5 * img + 0.5 * heatmap
            
            # (H, W, 3) -> (3, H, W) 로 변환하여 리스트에 추가
            output_images.append(torch.from_numpy(overlay.transpose(2, 0, 1)))

        # 3. 텐서로 다시 합치기
        output_tensor = torch.stack(output_images)

        # 4. 저장 (make_grid 사용)
        grid = vutils.make_grid(output_tensor, nrow=4, padding=2, normalize=False)
        vutils.save_image(grid, save_path)