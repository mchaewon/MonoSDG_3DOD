import os
import math
import torch

import torch
import torchvision
import numpy as np
import torch.nn as nn
import matplotlib.cm as cm
import torch.nn.functional as F

import matplotlib.pyplot as plt

from visualDet3D.networks.backbones.dla import dla102
from visualDet3D.networks.backbones.dlaup import DLAUp

# Depth / Transformer
from visualDet3D.networks.detectors.dfe import DepthAwareFE
from visualDet3D.networks.detectors.dpe import DepthAwarePosEnc
from visualDet3D.networks.detectors.dtr import DepthAwareTransformer

# Single-DGOD modules 
from visualDet3D.networks.detectors.cyclic_disentangle_monowad import CyclicDisentangleMonoWAD
from visualDet3D.networks.detectors.self_distill_monowad import SelfDistillationMonoWAD


def _to_box_tensors(bbox_2d_list, device):
    """bbox2d (per-image list of [N,4] numpy/tensor, image coords) -> list of float [N,4] tensors on device.

    Returns None when no boxes were given (evaluation).
    """
    if bbox_2d_list is None:
        return None
    out = []
    for box in bbox_2d_list:
        if not isinstance(box, torch.Tensor):
            box = torch.from_numpy(np.asarray(box, dtype=np.float32))
        out.append(box.float().reshape(-1, 4).to(device))
    return out


# MonoSDG
class MonoSDG(nn.Module):
    """
    MonoWAD core:
    - Backbone (DLA102, return_levels=True)
    - Neck (DLAUp)
    - Cyclic Disentanglement (EDIR/EDSR) -> F_di, F_ds + {L_gc, L_ic}
    - Self-Distillation (E1/E2/E3 vs F_di, GT-2D ROI 평균 풀링) -> {L_fc, L_cc}
    - Depth FE / PosEnc / Transformer 전처리용 보조(필요시)
    """
    def __init__(self, backbone_arguments=dict(), num_classes=3,
                 lambda_cd=0.01, lambda_sd=0.01):
        #MonoSDG
        super(MonoSDG, self).__init__()

        # === Backbone / Neck ===
        self.backbone = dla102(pretrained=True, return_levels=True)
        channels = self.backbone.channels
        self.first_level = 3
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]
        # print(f"channels[self.first_level:] : {channels[self.first_level:]}") # 256, 512, 1024
        # print(f'scales : {scales}') #1,2,4
        self.neck = DLAUp(channels[self.first_level:], scales_list=scales)

        self.output_channel_num = 256

        # === DG modules ===
        self.cyclic = CyclicDisentangleMonoWAD(self.output_channel_num)
        self.self_distill = SelfDistillationMonoWAD(ch_e1=256, ch_e2=512, ch_e3=1024, teacher_ch=256, num_classes=num_classes)

        # === (선택) 이후 stage에서 쓸 모듈들 ===
        self.input_proj = nn.Conv2d(512, self.output_channel_num, kernel_size=1)
        self.dfe = DepthAwareFE(self.output_channel_num)
        self.depth_embed = nn.Embedding(100, self.output_channel_num)
        self.dpe = DepthAwarePosEnc(self.output_channel_num)
        self.dtr = DepthAwareTransformer(self.output_channel_num)
        self.img_conv = nn.Conv2d(self.output_channel_num, self.output_channel_num, kernel_size=3, padding=1)

        # loss weight 저장(여기서는 합치지 않고, 상위(MonoWAD_3D)에서 조립하도록 losses dict만 반환)
        self.lambda_cd = float(lambda_cd)
        self.lambda_sd = float(lambda_sd)
        # Debug flag: 시각화는 기본 off (켜면 학습 중 vis_interval iter마다 한 번만 저장)
        self.debug_visualize = False
        self.vis_interval = 1000
        # iteration counter
        self.iter_count = 0
        # create folder for visualization outputs
        # os.makedirs("./feature_depth_vis", exist_ok=True)

    @torch.no_grad()
    def _get_E123(self, levels):
        """
        DLA return_levels True일 때 출력 6개(level0~5).
        논문 E1/E2/E3에 대응시켜 상위 stage 3개를 사용한다.
        """
        # level3, level4, level5를 E1/E2/E3로 사용
        return levels[3], levels[4], levels[5]
        # return levels[2], levels[3], levels[4]


    def forward(self, x: dict):
        training = bool(x.get("training", False))
        images = x["image"]
        if training:
            self.iter_count += 1

        # Backbone & Neck
        levels = self.backbone(images)
        # print(f'levels shape : {levels[self.first_level].shape}') # levels[3] = [1, 256, 36, 160]

        Fb = self.neck(levels[self.first_level:]) # levels[3~5]
        # print(f'Fb shape : {Fb.shape}') # [1, 256, 36, 160]
        # [fix] 매 forward(학습/평가 모두)마다 256채널 grid를 PNG로 저장하던 것을 debug 플래그 + 주기로 제한
        if self.debug_visualize and training and self.iter_count % self.vis_interval == 0:
            self.visualize_feature_grid(Fb, './Fb_vis/Fb_visual.png', cmap_name="inferno")
        E1, E2, E3 = self._get_E123(levels)

        # (1) bbox2d 키 체크
        # [fix] 평가 시에는 bbox2d가 없어서 None을 순회하다 TypeError가 났음 -> None 유지
        # [fix] 객체가 없는 프레임의 bbox2d는 shape (0,) 이라 roi_align이 실패 -> (0, 4)로 맞춤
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

        # (4) Depth + Transformer
        depth, depth_guide, depth_feat = self.dfe(F_di) #F_di 만 넣었을 때도 보기
        # print(f'depth_feat shape : {depth_feat.shape}') #[1, 256, 36, 160]
        # >>> depth_pred 시각화 <<<
        # if self.debug_visualize and (self.iter_count % 3600 == 0):
        #     # print("depth visual")
        #     self.visualize_depth(depth, f"./feature_depth_vis/depth_iter{self.iter_count}.png")

        B, C, H, W = F_di.shape #[1, 256, 36, 160]
        depth_feat = depth_feat.permute(0, 2, 3, 1).view(B, H * W, C)

        depth_guide = depth_guide.argmax(1)
        depth_emb = self.depth_embed(depth_guide).view(B, H * W, C)
        depth_emb = self.dpe(depth_emb, (H, W))
        #왜 img_conv(F_di)랑 F_di랑 또 더하는지???
        # img_feat = F_di + self.img_conv(F_di)
        img_feat = F_di + self.img_conv(F_di) #[1, 256, 36, 160]
        # print(f'img_feat shape : {img_feat.shape}') 
        img_feat = img_feat.view(B, H * W, C) #[1, 5760, 256]

        # depth aware transformer 
        feat = self.dtr(depth_feat, img_feat, depth_emb)
        feat = feat.permute(0, 2, 1).view(B, C, H, W)

        # >>> 100 iter마다 F_di 시각화 <<<
        # if training and self.debug_visualize and (self.iter_count % 3600 == 0):
        #     self.visualize_feature(feat, images.shape[-2:], f"./feature_depth_vis/final_feat_iter{self.iter_count}.png")
            
        # [fix] 기존에는 F_di를 반환해 DFE/DTR 출력(feat)이 버려졌음 (DTR 파라미터는 gradient를 전혀 받지 못함).
        #       MonoWAD/MonoDTR과 같이 depth-aware transformer 출력 feat을 detection head 입력으로 사용.
        if training:
            return feat, depth, losses
        else:
            return feat, depth


    def visualize_feature(self, feat, img_size, save_path):
        feat = feat[0]  # (C, h, w)
        C, h, w = feat.shape
        H, W = img_size

        # 채널 평균
        feat_map = feat.mean(dim=0, keepdim=True).unsqueeze(0)
        feat_map = F.interpolate(feat_map, size=(H, W), mode="bilinear", align_corners=False)[0, 0]

        feat_map = feat_map.detach().cpu().numpy()
        feat_map -= feat_map.min()
        feat_map /= (feat_map.max() + 1e-8)

        # --- 자동 figsize 계산 ---
        aspect_ratio = W / H
        figsize_width = 4 * aspect_ratio
        figsize_height = 4

        plt.figure(figsize=(figsize_width, figsize_height))
        plt.imshow(feat_map, cmap='turbo')
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.axis('off')
        plt.savefig(save_path, dpi=250, bbox_inches='tight')
        plt.close()
        
    def visualize_depth(self, depth_pred, save_path):
        depth = depth_pred[0, 0].detach().cpu().numpy()
        h, w = depth.shape

        maxv = np.percentile(depth, 95)
        depth = np.clip(depth, 0, maxv)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        # --- 자동 figsize 계산 ---
        aspect_ratio = w / h
        figsize_width = 4 * aspect_ratio
        figsize_height = 4

        plt.figure(figsize=(figsize_width, figsize_height))
        plt.imshow(depth, cmap='grey')
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.axis('off')
        plt.savefig(save_path, dpi=250, bbox_inches='tight')
        plt.close()


    def visualize_feature_grid(self, Fb, save_path="Fb_features.png", cmap_name="viridis"):
        """
        Fb: (B, C, H, W)
        cmap_name: matplotlib colormap (e.g., 'turbo', 'viridis', 'magma', ...)
        """
        B, C, H, W = Fb.shape
        
        # 첫 번째 배치만 사용
        feat = Fb[0].detach().cpu()    # (256, 36, 160)

        # Feature normalize per-channel → 0~1
        feat = (feat - feat.amin(dim=(1,2), keepdim=True))
        feat = feat / (feat.amax(dim=(1,2), keepdim=True) + 1e-6)
        feat = feat.numpy()           # → (C, H, W)

        # grid 크기 계산: 256채널 → 16×16
        grid_cols = int(math.ceil(math.sqrt(C)))   # 16
        grid_rows = int(math.ceil(C / grid_cols))  # 16

        # colormap 가져오기
        cmap = plt.get_cmap(cmap_name)  # [fix] cm.get_cmap은 matplotlib 3.9에서 제거됨

        # 최종 출력 캔버스 생성 (RGB)
        canvas = np.zeros((grid_rows * H, grid_cols * W, 3), dtype=np.float32)

        idx = 0
        for r in range(grid_rows):
            for c in range(grid_cols):
                if idx >= C:
                    break

                # 단일 채널 (H×W)
                ch = feat[idx]

                # colormap 적용 → (H, W, 4) RGBA
                colored = cmap(ch)[..., :3]  # RGB

                # canvas에 배치
                canvas[r*H:(r+1)*H, c*W:(c+1)*W] = colored

                idx += 1

        # 저장
        plt.figure(figsize=(20, 20))
        plt.imshow(canvas)
        plt.axis('off')

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        # print(f"Saved grid visualization → {save_path}")


    # def visualize_feature_map_grid(feature_map, num_cols=8, save_path="feature_map_grid.png"):
    #     """
    #     feature_map : Tensor or numpy array with shape (B, H, W, C)
    #                 or (H, W, C) → 둘 다 지원
    #     num_cols : 한 row당 몇 개의 채널을 표시할지 결정
    #     """

    #     # feature_map shape 정리
    #     if feature_map.ndim == 4:
    #         feature_map = feature_map[0]  # (H, W, C)
    #     H, W, C = feature_map.shape

    #     num_rows = math.ceil(C / num_cols)

    #     # 전체 크기 설정
    #     plt.figure(figsize=(num_cols * 2, num_rows * 2))

    #     for i in range(C):
    #         plt.subplot(num_rows, num_cols, i + 1)
    #         plt.imshow(feature_map[:, :, i], cmap="gray")
    #         plt.axis("off")
    #         plt.title(f"ch {i}")

    #     plt.tight_layout()
    #     plt.savefig(save_path, dpi=200)
    #     plt.close()

    #     print(f"Feature map saved to {save_path}")
