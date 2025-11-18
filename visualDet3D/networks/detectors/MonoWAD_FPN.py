import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Depth / Transformer
from visualDet3D.networks.detectors.dfe import DepthAwareFE
from visualDet3D.networks.detectors.dpe import DepthAwarePosEnc
from visualDet3D.networks.detectors.dtr import DepthAwareTransformer

# Single-DGOD modules 
from visualDet3D.networks.detectors.cyclic_disentangle_monowad import CyclicDisentangleMonoWAD
from visualDet3D.networks.detectors.self_distill_monowad import SelfDistillationMonoWAD

# ResNet-FPN backbone
from visualDet3D.networks.backbones.resnet_fpn_backbone import ResNetFPNBackbone


class MonoWAD_FPN(nn.Module):
    """
    MonoWAD + ResNet-FPN backbone 버전

    - Backbone: ResNet(50/101) + FPN
      * C2,C3,C4,C5  (encoder feature)
      * P2,P3,P4,P5  (DG 모듈용 object-centric feature)
    - Cyclic Disentanglement: F_di, F_ds (P3 사용)
    - Self-Distillation: E1,E2,E3 = C3,C4,C5
    """

    def __init__(self, backbone_depth=101, num_classes=3,
                 lambda_cd=0.01, lambda_sd=0.01,
                 k_geom=32,
                 alpha_var=1.0, beta_grad=1.0, use_geom_select=True):
        super().__init__()

        # === ResNet-FPN Backbone ===
        self.backbone = ResNetFPNBackbone(depth=backbone_depth, pretrained=True)

        # FPN 출력 채널 수
        self.output_channel_num = self.backbone.out_channels  # 256
        
        # === Hyperparam ===
        self.k_geom = k_geom
        self.alpha_var = alpha_var   # 채널 분산 가중
        self.beta_grad = beta_grad   # 채널 gradient(엣지 에너지) 가중
        self.use_geom_select = use_geom_select

        # === DG modules ===
        self.cyclic = CyclicDisentangleMonoWAD(self.output_channel_num)

        # E1,E2,E3 채널: C3(512), C4(1024), C5(2048)
        self.self_distill = SelfDistillationMonoWAD(
            ch_e1=512, ch_e2=1024, ch_e3=2048,
            teacher_ch=self.output_channel_num,
            num_classes=num_classes
        )

        # === 이후 depth/transformer stage ===
        # F_di(256) + F_geom(k_geom) → 256 align
        self.input_proj = nn.Conv2d(self.output_channel_num + k_geom,
                                    self.output_channel_num, kernel_size=1)
        self.dfe = DepthAwareFE(self.output_channel_num)
        self.depth_embed = nn.Embedding(100, self.output_channel_num)
        self.dpe = DepthAwarePosEnc(self.output_channel_num)
        self.dtr = DepthAwareTransformer(self.output_channel_num)
        self.img_conv = nn.Conv2d(self.output_channel_num, self.output_channel_num, kernel_size=3, padding=1)

        self.lambda_cd = float(lambda_cd)
        self.lambda_sd = float(lambda_sd)

        self.debug_visualize = True
        self.iter_count = 0

        # last values stored for external module use (MonoWAD_3D)
        self.last_F_geom = None

    @torch.no_grad()
    def _get_E123_from_C(self, feats):
        return feats["c3"], feats["c4"], feats["c5"]

    @torch.no_grad()
    def _sobel_energy_per_channel(self, F_di):
        """
        F_di: [B,C,H,W]
        각 채널별 Sobel edge magnitude의 평균값을 리턴: [C]
        """
        B, C, H, W = F_di.shape
        x = F_di.view(B * C, 1, H, W)

        device = F_di.device
        kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],
                          dtype=torch.float32, device=device).reshape(1,1,3,3)
        ky = kx.transpose(2, 3)

        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-6)     # [B*C,1,H,W]

        mag = mag.view(B, C, H, W)
        ch_grad = mag.mean(dim=(0, 2, 3))              # [C]
        return ch_grad

    # ------------------------------------------
    # Utility: channel scoring + top-k selection
    # ------------------------------------------
    @torch.no_grad()
    def _select_geom_channels(self, F_di):
        if not self.use_geom_select:
            # ========================================================
            # OPTION OFF: geometry 채널 선택 비활성화 → 전체 256 채널 사용
            # ========================================================
            # but input_proj expects (256+k_geom). So:
            # F_geom should still be shape [B,k_geom,H,W].
            # simplest: take first k_geom channels.
            return torch.arange(self.k_geom, device=F_di.device)

        # ========================================================
        # OPTION ON: 기존 geometry-sensitive channel selection
        # ========================================================
        B, C, H, W = F_di.shape
        ch_var = F_di.var(dim=(0, 2, 3), unbiased=False)
        ch_grad = self._sobel_energy_per_channel(F_di)
        score = self.alpha_var * ch_var + self.beta_grad * ch_grad

        k = min(self.k_geom, C)
        idx = torch.topk(score, k=k, largest=True)[1]
        return idx

    def forward(self, x: dict):
        training = bool(x.get("training", False))
        images = x["image"]
        if training:
            self.iter_count += 1

        # =========================
        # 1) Backbone + FPN
        # =========================
        feats = self.backbone(images)
        Fb = feats["p3"]  # /8 scale, 256ch
        E1, E2, E3 = self._get_E123_from_C(feats)

        bbox_2d_list = x.get("bbox2d", None)

        # =========================
        # 2) Cyclic Disentanglement
        # =========================
        if bbox_2d_list is not None:
            F_di, F_ds, cd_loss_dict = self.cyclic(
                Fb, bbox_2d_list=bbox_2d_list, image_size=images.shape[-2:]
            )
        else:
            F_di, F_ds, cd_loss_dict = self.cyclic(
                Fb, bbox_2d_list=None, image_size=images.shape[-2:]
            )

        L_gc, L_ic = cd_loss_dict["L_gc"], cd_loss_dict["L_ic"]

        losses_dg = {
            "L_gc": L_gc,
            "L_ic": L_ic,
            "L_fc": torch.zeros_like(L_gc),
            "L_cc": torch.zeros_like(L_gc),
        }

        # =========================
        # 3) Self-Distillation (학습 시)
        # =========================
        if bbox_2d_list is not None:
            L_fc, L_cc = self.self_distill(E1, E2, E3, F_di, bbox_2d_list, image_size=images.shape[-2:])
            losses_dg["L_fc"] = L_fc
            losses_dg["L_cc"] = L_cc

        # =========================
        # 4) Feature Monitoring (옵션)
        # =========================
        if training and (self.iter_count % 100 == 0):
            with torch.no_grad():
                var_di = F_di.var().detach()
                var_ds = F_ds.var().detach()
                l2_dist = ((F_di - F_ds) ** 2).mean().detach()
                cos_sim = F.cosine_similarity(F_di.flatten(1), F_ds.flatten(1)).mean().detach()

                log_str = (
                    f"[MonoWAD_FPN] Iter: {self.iter_count} | "
                    f"F_di_var: {var_di.item():.4f} | "
                    f"F_ds_var: {var_ds.item():.4f} | "
                    f"Cos: {cos_sim.item():.4f} | "
                    f"L2: {l2_dist.item():.4f}"
                )
                print(log_str)

        # =========================================
        # 5) Geometry-sensitive channels = F_geom
        # =========================================
        if self.use_geom_select: #True
            geom_idx = self._select_geom_channels(F_di)      # [k_geom]
            F_geom = F_di[:, geom_idx, :, :]                 # [B,k_geom,H,W]
            self.last_F_geom = F_geom

            # =========================================
            # 6) Depth + Transformer
            # =========================================
            F_depth_in = torch.cat([F_di, F_geom], dim=1)    # [B,256+k_geom,H,W]
            F_depth_in = self.input_proj(F_depth_in)         # [B,256,H,W]

            depth, depth_guide, depth_feat = self.dfe(F_depth_in)

            B, C, H, W = F_depth_in.shape
        else:
            depth, depth_guide, depth_feat = self.dfe(F_di)

            B, C, H, W = F_di.shape

        depth_feat = depth_feat.permute(0, 2, 3, 1).reshape(B, H * W, C)

        depth_guide = depth_guide.argmax(1)
        depth_emb = self.depth_embed(depth_guide).reshape(B, H * W, C)
        depth_emb = self.dpe(depth_emb, (H, W))

        img_feat = F_di + self.img_conv(F_di)
        img_feat = img_feat.reshape(B, H * W, C)

        feat = self.dtr(depth_feat, img_feat, depth_emb)
        feat = feat.permute(0, 2, 1).reshape(B, C, H, W)

        # =========================================
        # Return outputs
        # =========================================
        if not training:
            return F_di, depth
        
        if not self.use_geom_select:
            return F_di, depth, losses_dg

        return F_di, depth, losses_dg, {
            "F_geom": F_geom,        # [B,k_geom,H,W]
            "depth_pred": depth
        }


    # ===== 시각화 함수는 기존 MonoWAD 그대로 사용 =====
    def visualize_feature(self, feat, img_size, save_path):
        feat = feat[0]
        C, h, w = feat.shape
        H, W = img_size

        feat_map = feat.mean(dim=0, keepdim=True).unsqueeze(0)
        feat_map = F.interpolate(feat_map, size=(H, W), mode="bilinear", align_corners=False)[0, 0]

        feat_map = feat_map.detach().cpu().numpy()
        feat_map -= feat_map.min()
        feat_map /= (feat_map.max() + 1e-8)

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

        aspect_ratio = w / h
        figsize_width = 4 * aspect_ratio
        figsize_height = 4

        plt.figure(figsize=(figsize_width, figsize_height))
        plt.imshow(depth, cmap='gray')
        # plt.colorbar(fraction=0.046, pad=0.04)
        plt.axis('off')
        plt.savefig(save_path, dpi=250, bbox_inches='tight')
        plt.close()
