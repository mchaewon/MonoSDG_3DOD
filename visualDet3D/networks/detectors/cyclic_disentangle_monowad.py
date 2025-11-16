# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# def _cos_sim_mean(a, b):
#     # a, b: [B, C, H, W]
#     a_n = F.normalize(a, dim=1)
#     b_n = F.normalize(b, dim=1)
#     return (a_n * b_n).mean(dim=[1,2,3])  # [B]

# def _region_avg_pool(feature_map, bbox_2d_list, scale_factor=8):
#     """
#     feature_map: [B,C,H,W] (2D feature map on image plane)
#     bbox_2d_list: list per batch, each is Tensor[[x1,y1,x2,y2], ...] in pixel coords
#     returns: [B,C] pooled vectors (averaged over all boxes of each image)
#     """
#     B, C, H, W = feature_map.shape
#     device = feature_map.device
#     pooled_out = []
#     for b in range(B):
#         boxes = bbox_2d_list[b]
#         if boxes is None or len(boxes) == 0:
#             pooled_out.append(torch.zeros(C, device=device))
#             continue

#         pooled_each = []
#         for box in boxes:
#             # 여기서 scale_factor가 의심됨.
#             x1, y1, x2, y2 = [int(v.item() / scale_factor) for v in box]
#             x1 = max(0, min(W-1, x1)); x2 = max(0, min(W, x2))
#             y1 = max(0, min(H-1, y1)); y2 = max(0, min(H, y2))
#             if x2 <= x1 or y2 <= y1:
#                 continue
#             region = feature_map[b, :, y1:y2, x1:x2]
#             if region.numel() == 0:
#                 continue
#             pooled = region.mean(dim=(1,2))  # [C]
#             pooled_each.append(pooled)
#         if len(pooled_each) == 0:
#             pooled_out.append(torch.zeros(C, device=device))
#         else:
#             pooled_out.append(torch.stack(pooled_each, dim=0).mean(0))
#     return torch.stack(pooled_out, dim=0)  # [B,C]

# class _Conv3(nn.Module):
#     def __init__(self, in_c, out_c, k=3):
#         super().__init__()
#         p = k // 2
#         self.net = nn.Sequential(
#             nn.Conv2d(in_c, out_c, k, 1, p, bias=True),
#             nn.BatchNorm2d(out_c),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_c, out_c, k, 1, p, bias=True),
#             nn.BatchNorm2d(out_c),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_c, out_c, k, 1, p, bias=True),
#             nn.BatchNorm2d(out_c),
#         )
#     def forward(self, x): return self.net(x)

# class CyclicDisentangleMonoWAD(nn.Module):
#     """
#     Single-DGOD의 Cyclic Disentanglement를 MonoWAD dense 구조에 맞춰 구현.
#     - 입력: Fb (DLAUp 출력 feature, [B, C, H, W])
#     - 출력: F_di (domain-invariant), F_ds (domain-specific), 손실 dict{L_gc, L_ic}
#     - L_ic는 GT 2D bbox 기반 region pooling으로 instance-level 대응
#     """
#     def __init__(self, channels=256, tau=1.0):
#         super().__init__()
#         self.tau = tau
#         self.EDIR = _Conv3(channels, channels)  # domain-invariant extractor
#         self.EDSR = _Conv3(channels, channels)  # domain-specific  extractor
#         # (논문은 3conv; 여기 동일 구성)

#     def forward(self, Fb, bbox_2d_list=None, scale_factor=8):
#         #Fb : [4, 256, 36, 160]
#         # 1) 1st pass
#         F_di = self.EDIR(Fb)   # [B,C,H,W]
#         F_ds = self.EDSR(Fb)   # [B,C,H,W]

#         # 2) cyclic
#         Fi2i = self.EDIR(F_di)
#         Fi2s = self.EDSR(F_di)
#         Fs2i = self.EDIR(F_ds)
#         Fs2s = self.EDSR(F_ds)

#         # 3) L_gc (global)
#         # sim(F_di, Fi2i) vs sim(F_di, Fi2s) ; sim(F_ds, Fs2s) vs sim(F_ds, Fs2i)
#         # log(exp(pos)/sum(exp(pos)+exp(neg))) 형태
#         def nce(pos, neg):
#             # pos, neg: [B]
#             num = torch.exp(pos / self.tau)
#             den = torch.exp(pos / self.tau) + torch.exp(neg / self.tau)
#             return -(torch.log(num / (den + 1e-12) + 1e-12)).mean()

#         s_di_pos = _cos_sim_mean(F_di, Fi2i)
#         s_di_neg = _cos_sim_mean(F_di, Fi2s)

#         s_ds_pos = _cos_sim_mean(F_ds, Fs2s)
#         s_ds_neg = _cos_sim_mean(F_ds, Fs2i)

#         L_gc = nce(s_di_pos, s_di_neg) + nce(s_ds_pos, s_ds_neg)

#         # 4) L_ic (instance-level, region pooled)
#         if bbox_2d_list is None:
#             L_ic = Fb.new_tensor(0.0)
#         else:
#             # teacher P from F_di, student from Fi2i/Fi2s
#             P = _region_avg_pool(F_di, bbox_2d_list, scale_factor)   # [B,C]
#             Pi2i = _region_avg_pool(Fi2i, bbox_2d_list, scale_factor)
#             Pi2s = _region_avg_pool(Fi2s, bbox_2d_list, scale_factor)

#             # cosine sim & NCE
#             def cos_vec(a, b):  # [B,C]
#                 a = F.normalize(a, dim=1); b = F.normalize(b, dim=1)
#                 return (a * b).sum(1)  # [B]
#             s_pos = cos_vec(P, Pi2i)
#             s_neg = cos_vec(P, Pi2s)
#             L_ic = nce(s_pos, s_neg)

#         loss_dict = dict(L_gc=L_gc, L_ic=L_ic)
#         return F_di, F_ds, loss_dict


import torch
import torch.nn as nn
import torch.nn.functional as F


def _cos_sim_mean(a, b):
    a_n = F.normalize(a, dim=1)
    b_n = F.normalize(b, dim=1)
    return (a_n * b_n).mean(dim=[1, 2, 3])  # [B]


def _region_avg_pool(feature_map, bbox_2d_list, image_size):
    B, C, H, W = feature_map.shape
    img_H, img_W=image_size
    scale_x = img_W / W
    scale_y = img_H / H
    device = feature_map.device

    pooled_out = []
    for b in range(B):
        boxes = bbox_2d_list[b]
        if boxes is None or len(boxes) == 0:
            pooled_out.append(torch.zeros(C, device=device))
            continue
        pooled_each = []
        for box in boxes:
            # x1, y1, x2, y2 = [int(v.item() / scale_factor) for v in box]
            # x1 = max(0, min(W - 1, x1))
            # x2 = max(0, min(W, x2))
            # y1 = max(0, min(H - 1, y1))
            # y2 = max(0, min(H, y2))
            x1 = int(box[0] / scale_x); x2 = int(box[2] / scale_x)
            y1 = int(box[1] / scale_y); y2 = int(box[3] / scale_y)
            x1 = max(0, min(W-1, x1)); x2 = max(0, min(W, x2))
            y1 = max(0, min(H-1, y1)); y2 = max(0, min(H, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            region = feature_map[b, :, y1:y2, x1:x2]
            if region.numel() == 0:
                continue
            pooled = region.mean(dim=(1, 2))  # [C]
            pooled_each.append(pooled)
        if len(pooled_each) == 0:
            pooled_out.append(torch.zeros(C, device=device))
        else:
            pooled_out.append(torch.stack(pooled_each, dim=0).mean(0))
    return torch.stack(pooled_out, dim=0)  # [B,C]


# ------------------------------
# Domain-invariant extractor (EDIR)
# ------------------------------
class _EDIR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels // 2, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------
# Domain-specific extractor (EDSR)
# ------------------------------
class _EDSR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=5, stride=1, padding=2, bias=True),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels // 2, kernel_size=5, stride=1, padding=2, bias=True),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels, kernel_size=5, stride=1, padding=2, bias=True),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------
# Cyclic Disentangle (MonoWAD + DGOD style)
# ------------------------------
class CyclicDisentangleMonoWAD(nn.Module):
    """
    DGOD의 구조를 MonoWAD에 맞게 변환한 버전.
    - EDIR: domain-invariant (3x3 conv)
    - EDSR: domain-specific (5x5 conv)
    - dropout 포함
    """
    def __init__(self, channels=256, tau=1.0):
        super().__init__()
        self.tau = tau
        self.EDIR = _EDIR(channels, dropout_p=0.5)
        self.EDSR = _EDSR(channels, dropout_p=0.5)

    # def forward(self, Fb, bbox_2d_list=None, scale_factor=8):
    def forward(self, Fb, bbox_2d_list=None, image_size=None):
        # image_size: tuple (H_img, W_img)

        # 1) 1st pass
        F_di = self.EDIR(Fb)   # [B,C,H,W]
        F_ds = self.EDSR(Fb)   # [B,C,H,W]

        # 2) cyclic
        Fi2i = self.EDIR(F_di)
        Fi2s = self.EDSR(F_di)
        Fs2i = self.EDIR(F_ds)
        Fs2s = self.EDSR(F_ds)

        # 3) L_gc (global contrastive)
        def nce(pos, neg):
            num = torch.exp(pos / self.tau)
            den = torch.exp(pos / self.tau) + torch.exp(neg / self.tau)
            return -(torch.log(num / (den + 1e-12) + 1e-12)).mean()

        s_di_pos = _cos_sim_mean(F_di, Fi2i)
        s_di_neg = _cos_sim_mean(F_di, Fi2s)
        s_ds_pos = _cos_sim_mean(F_ds, Fs2s)
        s_ds_neg = _cos_sim_mean(F_ds, Fs2i)
        L_gc = nce(s_di_pos, s_di_neg) + nce(s_ds_pos, s_ds_neg)

        # 4) L_ic (instance-level)
        if bbox_2d_list is None or image_size is None:
            L_ic = Fb.new_tensor(0.0)
        else:
            P = _region_avg_pool(F_di, bbox_2d_list, image_size)
            Pi2i = _region_avg_pool(Fi2i, bbox_2d_list, image_size)
            Pi2s = _region_avg_pool(Fi2s, bbox_2d_list, image_size)

            def cos_vec(a, b):
                a = F.normalize(a, dim=1)
                b = F.normalize(b, dim=1)
                return (a * b).sum(1)  # [B]
            s_pos = cos_vec(P, Pi2i)
            s_neg = cos_vec(P, Pi2s)
            L_ic = nce(s_pos, s_neg)

        loss_dict = dict(L_gc=L_gc, L_ic=L_ic)
        return F_di, F_ds, loss_dict
