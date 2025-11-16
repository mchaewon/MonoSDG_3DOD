import torch
import torch.nn as nn
import torch.nn.functional as F

from visualDet3D.networks.backbones.dla import dla102
from visualDet3D.networks.backbones.dlaup import DLAUp

# Depth / Transformer
from visualDet3D.networks.detectors.dfe import DepthAwareFE
from visualDet3D.networks.detectors.dpe import DepthAwarePosEnc
from visualDet3D.networks.detectors.dtr import DepthAwareTransformer

# Single-DGOD modules 
from visualDet3D.networks.detectors.cyclic_disentangle_monowad import CyclicDisentangleMonoWAD
from visualDet3D.networks.detectors.self_distill_monowad import SelfDistillationMonoWAD


class MonoWAD(nn.Module):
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
        super(MonoWAD, self).__init__()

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

        # Backbone & Neck
        levels = self.backbone(images)
        # print(f'levels shape : {levels[self.first_level].shape}') # levels[3] = [1, 256, 36, 160]

        Fb = self.neck(levels[self.first_level:]) # levels[3~5]
        # print(f'Fb shape : {Fb.shape}') # [1, 256, 36, 160]
        E1, E2, E3 = self._get_E123(levels)

        # (1) bbox2d 키 체크
        bbox_2d_list = x["bbox2d"] if "bbox2d" in x else None

        # (2) Cyclic Disentanglement
        if bbox_2d_list is not None:
            F_di, F_ds, cd_loss_dict = self.cyclic(Fb, bbox_2d_list=bbox_2d_list, image_size=images.shape[-2:])
            L_gc, L_ic = cd_loss_dict["L_gc"], cd_loss_dict["L_ic"]
            # F_di shape : torch.Size([1, 256, 36, 160])
            # F_ds shape : torch.Size([1, 256, 36, 160])
            
        else:
            # 테스트 모드용 (no GT)
            F_di, F_ds, _ = self.cyclic(Fb, bbox_2d_list=None, image_size=images.shape[-2:])
            L_gc = L_ic = torch.zeros(1, device=Fb.device)

        losses = {"L_gc": L_gc, "L_ic": L_ic,
                "L_fc": torch.zeros_like(L_gc), "L_cc": torch.zeros_like(L_gc)}

        # (3) Self-Distillation — 학습일 때만 수행
        if bbox_2d_list is not None:
            L_fc, L_cc = self.self_distill(E1, E2, E3, F_di, bbox_2d_list, image_size=images.shape[-2:])
            losses["L_fc"] = L_fc
            losses["L_cc"] = L_cc

        # (4) Depth + Transformer
        F_depth = torch.cat([F_di, F_ds], dim=1) 
        F_depth = self.input_proj(F_depth) # 512 -> 256 # f_di와 f_ds를 하나의 공간으로 alignment해줌.

        depth, depth_guide, depth_feat = self.dfe(F_depth)
        # print(f'depth_feat shape : {depth_feat.shape}') #[1, 256, 36, 160]

        B, C, H, W = F_depth.shape #[1, 512, 36, 160]
        depth_feat = depth_feat.permute(0, 2, 3, 1).view(B, H * W, C)

        depth_guide = depth_guide.argmax(1)
        depth_emb = self.depth_embed(depth_guide).view(B, H * W, C)
        depth_emb = self.dpe(depth_emb, (H, W))
        #왜 img_conv(F_di)랑 F_di랑 또 더하는지???
        # img_feat = F_di + self.img_conv(F_di)
        img_feat = F_di + self.img_conv(F_ds) #[1, 256, 36, 160]
        # print(f'img_feat shape : {img_feat.shape}') 
        img_feat = img_feat.view(B, H * W, C) #[1, 5760, 256]
        feat = self.dtr(depth_feat, img_feat, depth_emb)
        feat = feat.permute(0, 2, 1).view(B, C, H, W)

        if training:
            return F_di, depth, losses
        else:
            return F_di, depth
