import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

# def _region_avg_pool(feature_map, bbox_2d_list, image_size):
#     B, C, H, W = feature_map.shape
#     img_H, img_W=image_size
#     device = feature_map.device
#     scale_x = img_W / W
#     scale_y = img_H / H

#     pooled_out = []
#     for b in range(B):
#         boxes = bbox_2d_list[b]
#         if boxes is None or len(boxes) == 0:
#             pooled_out.append(torch.zeros(C, device=device)); continue
#         pooled_each = []
#         for box in boxes:
#             # x1, y1, x2, y2 = [int(v.item() / scale_factor) for v in box]
#             # x1 = max(0, min(W-1, x1)); x2 = max(0, min(W, x2))
#             # y1 = max(0, min(H-1, y1)); y2 = max(0, min(H, y2))

#             # Convert image pixel coords → feature map coords
#             x1 = int(box[0].item() / scale_x)
#             y1 = int(box[1].item() / scale_y)
#             x2 = int(box[2].item() / scale_x)
#             y2 = int(box[3].item() / scale_y)

#             # Clamp to valid region
#             x1 = max(0, min(W - 1, x1))
#             x2 = max(0, min(W, x2))
#             y1 = max(0, min(H - 1, y1))
#             y2 = max(0, min(H, y2))
            
#             if x2 <= x1 or y2 <= y1: continue
#             region = feature_map[b, :, y1:y2, x1:x2]
#             if region.numel() == 0: continue
#             pooled = region.mean(dim=(1,2))  # [C]
#             pooled_each.append(pooled)
#         if len(pooled_each) == 0:
#             pooled_out.append(torch.zeros(C, device=device))
#         else:
#             pooled_out.append(torch.stack(pooled_each, dim=0).mean(0))
#     return torch.stack(pooled_out, dim=0)  # [B,C]

class _T(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class SelfDistillationMonoWAD(nn.Module):
    """
    Single-DGOD의 Self-Distill (L_fc + L_cc)를 MonoWAD에 맞게 구현.
    - E1/E2/E3: backbone multi-level features
    - F_di: teacher (from EDIR)
    - bbox_2d_list: KITTI 2D GT 리스트 (per-batch)
    """
    def __init__(self, ch_e1, ch_e2, ch_e3, teacher_ch=256, num_classes=3, enable_logging=True):
        super().__init__()
        self.enable_logging = enable_logging
        # T1/T2/T3
        self.T1 = _T(ch_e1, teacher_ch)
        self.T2 = _T(ch_e2, teacher_ch)
        self.T3 = _T(ch_e3, teacher_ch)
        # Φ1/Φ2/Φ3 (1x1 projection)
        self.Phi1 = nn.Conv2d(teacher_ch, teacher_ch, 1)
        self.Phi2 = nn.Conv2d(teacher_ch, teacher_ch, 1)
        self.Phi3 = nn.Conv2d(teacher_ch, teacher_ch, 1)

        # # shared classifier for region vector
        # self.cls = nn.Sequential(
        #     # 1. Flatten된 특징을 압축하는 FC Layer (그림의 FC 역할)
        #     nn.Linear(teacher_ch * 7 * 7, teacher_ch),  # 12544 -> 256
        #     nn.ReLU(inplace=True),
        #     nn.Linear(teacher_ch, teacher_ch // 2),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(teacher_ch // 2, num_classes)
        # )
        self.kl = nn.KLDivLoss(reduction='batchmean')

        # --------- (추가) 로깅 용 리스트 ---------
        self.cosine_log = {
            "F1": [],
            "F2": [],
            "F3": [],
        }
        # ---- (추가) TSNE용 prototype 저장 ----
        self.tsne_buffer = {
            "teacher": [],
            "F1": [],
            "F2": [],
            "F3": [],
        }

    def cosine_sim(self, a, b):
        return F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()

    def forward(self, E1, E2, E3, F_di, proposals, roi_cls_func, image_size=None):
        """
        proposals: List[Tensor(N_i, 4)] — 입력 이미지(augment 후, 예: 288x1280) 좌표계의 GT 2D box
        image_size: (H_img, W_img). roi_align의 spatial_scale = W_feat / W_img (예: 160/1280 = 1/8)
        """
        # ===== L_fc =====
        # T → Φ → resize → MSE to teacher
        F1 = self.Phi1(self.T1(E1))
        F2 = self.Phi2(self.T2(E2))
        F3 = self.Phi3(self.T3(E3))

        target_sz = F_di.shape[-2:]
        F1r = F.interpolate(F1, size=target_sz, mode='bilinear', align_corners=False)
        F2r = F.interpolate(F2, size=target_sz, mode='bilinear', align_corners=False)
        F3r = F.interpolate(F3, size=target_sz, mode='bilinear', align_corners=False)

        with torch.no_grad():
            Tt = F_di.detach()  # teacher stop-grad

        L_fc = (F.mse_loss(F1r, Tt) + F.mse_loss(F2r, Tt) + F.mse_loss(F3r, Tt)) / 3.0

        # # ===== L_cc =====
        # # teacher (from F_di)
        # with torch.no_grad():
        #     P_t = roi_align(F_di, proposals, output_size=(7,7))  # n×C×7×7
        #     P_t = P_t.flatten(1)
        #     t_logit = self.cls(P_t)
        #     t_prob  = F.softmax(t_logit, dim=-1)     # teacher y

        # L_cc = 0.0
        # for Fx in [F1, F2, F3]:
        #     Px = roi_align(Fx, proposals, output_size=(7,7))
        #     Px = Px.flatten(1)
        #     s_logit = self.cls(Px)
        #     s_logprob = F.log_softmax(s_logit, dim=-1)
        #     L_cc += self.kl(s_logprob, t_prob)

        # L_cc /= 3.0

        # [fix] 박스가 하나도 없으면 KLDivLoss(batchmean)가 0으로 나눠 NaN -> L_cc = 0
        if proposals is None or sum(len(b) for b in proposals) == 0:
            return L_fc, F_di.new_zeros(())

        # [fix] 기존 roi_align 호출에 spatial_scale이 없어(=1.0) 이미지 좌표(최대 1280x288) 박스를
        #       36x160 feature map에 그대로 적용 -> 대부분의 ROI가 feature map 밖이라 0으로 채워졌음.
        #       cyclic_disentangle_monowad의 L_ic와 동일하게 W_feat / W_img 를 사용.
        if image_size is not None:
            spatial_scale = F_di.shape[-1] / float(image_size[1])
        else:
            spatial_scale = 1.0 / 8.0  # DLA102 level3 / DLAUp 출력 stride
        # 1. Teacher Logit (from F_di)
        with torch.no_grad():
            # ROI Align (Feature Map에서 GT Box 위치 특징 추출)
            # proposals는 List[Tensor] 형태여야 roi_align이 처리 가능
            P_t = roi_align(F_di, proposals, output_size=(7,7), spatial_scale=spatial_scale) # [N, C, 7, 7]
            
            # [핵심] 3D Head를 통과시켜 Class Logit 획득
            t_logit = roi_cls_func(P_t) 
            t_prob  = F.softmax(t_logit, dim=-1) # Teacher는 Softmax 확률값

        L_cc = 0.0
        
        # 2. Student Logit (from F1, F2, F3)
        for Fx in [F1, F2, F3]:
            # Student의 ROI 추출
            # (주의: Fx는 F_di와 해상도가 다를 수 있으므로 spatial_scale 조절이 필요할 수 있으나,
            #  여기서는 F1r처럼 resize된 것을 쓰지 않고 원본에서 뽑는게 일반적임. 
            #  다만 편의상 Fx(작은맵)에서 뽑을 땐 roi_align이 알아서 비율 계산 안해주므로 
            #  spatial_scale을 외부에서 맞춰주거나, 위에서 resize한 F1r 등을 쓰는 게 안전함.
            #  여기서는 간단히 위에서 resize한 F1r, F2r, F3r을 쓰는 방식을 추천함)
            
            # Resize된 Feature(F1r)에서 뽑아야 F_di와 스케일이 맞음
            if Fx is F1: Px_input = F1r
            elif Fx is F2: Px_input = F2r
            else: Px_input = F3r
            
            Px = roi_align(Px_input, proposals, output_size=(7,7), spatial_scale=spatial_scale)
            
            # [핵심] 3D Head 통과 (Shared Weights)
            s_logit = roi_cls_func(Px)
            s_logprob = F.log_softmax(s_logit, dim=-1) # Student는 Log Softmax
            
            L_cc += self.kl(s_logprob, t_prob)

        L_cc /= 3.0

        # ====================================================
        #           ★ TensorBoard 없이 로깅 (리스트 저장)
        # ====================================================
        # if self.enable_logging:
            
        #     # 1) Cosine similarity 저장
        #     cos_F1 = self.cosine_sim(F1r, Tt)
        #     cos_F2 = self.cosine_sim(F2r, Tt)
        #     cos_F3 = self.cosine_sim(F3r, Tt)

        #     self.cosine_log["F1"].append(cos_F1)
        #     self.cosine_log["F2"].append(cos_F2)
        #     self.cosine_log["F3"].append(cos_F3)

        #     # 2) TSNE buffer 저장
        #     self.tsne_buffer["teacher"].append(t_vec.cpu())
        #     self.tsne_buffer["F1"].append(s_vecs[0].cpu())
        #     self.tsne_buffer["F2"].append(s_vecs[1].cpu())
        #     self.tsne_buffer["F3"].append(s_vecs[2].cpu())


        return L_fc, L_cc
