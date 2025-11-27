import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork


def _cos_sim_mean(a, b):
    a_n = F.normalize(a, dim=1)
    b_n = F.normalize(b, dim=1)
    return (a_n * b_n).mean(dim=[1, 2, 3])  # [B]


# def _region_avg_pool(feature_map, bbox_2d_list, image_size):
#     B, C, H, W = feature_map.shape
#     img_H, img_W=image_size
#     scale_x = img_W / W
#     scale_y = img_H / H
#     device = feature_map.device

#     pooled_out = []
#     for b in range(B):
#         boxes = bbox_2d_list[b]
#         if boxes is None or len(boxes) == 0:
#             pooled_out.append(torch.zeros(C, device=device))
#             continue
#         pooled_each = []
#         for box in boxes:
#             # x1, y1, x2, y2 = [int(v.item() / scale_factor) for v in box]
#             # x1 = max(0, min(W - 1, x1))
#             # x2 = max(0, min(W, x2))
#             # y1 = max(0, min(H - 1, y1))
#             # y2 = max(0, min(H, y2))
#             x1 = int(box[0] / scale_x); x2 = int(box[2] / scale_x)
#             y1 = int(box[1] / scale_y); y2 = int(box[3] / scale_y)
#             x1 = max(0, min(W-1, x1)); x2 = max(0, min(W, x2))
#             y1 = max(0, min(H-1, y1)); y2 = max(0, min(H, y2))
#             if x2 <= x1 or y2 <= y1:
#                 continue
#             region = feature_map[b, :, y1:y2, x1:x2]
#             if region.numel() == 0:
#                 continue
#             pooled = region.mean(dim=(1, 2))  # [C]
#             pooled_each.append(pooled)
#         if len(pooled_each) == 0:
#             pooled_out.append(torch.zeros(C, device=device))
#         else:
#             pooled_out.append(torch.stack(pooled_each, dim=0).mean(0))
#     return torch.stack(pooled_out, dim=0)  # [B,C]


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

        self.anchor_generator = AnchorGenerator(
            sizes=((32, 64, 128, 256),),
            aspect_ratios=((0.5, 1.0, 2.0),)
        )

        self.rpn_head = RPNHead(channels, self.anchor_generator.num_anchors_per_location()[0])

        self.rpn = RegionProposalNetwork(
            self.anchor_generator,
            self.rpn_head,
            fg_iou_thresh=0.7,
            bg_iou_thresh=0.3,
            batch_size_per_image=256,
            positive_fraction=0.5,  
            nms_thresh=0.7,
            pre_nms_top_n={"training": 2000, "testing": 1000},
            post_nms_top_n={"training": 1000, "testing": 300}
        )

    # def forward(self, Fb, bbox_2d_list=None, scale_factor=8):
    def forward(self, Fb, images=None):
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
        if images is None:
            L_ic = Fb.new_tensor(0.0)
        else:
            tensors = images  # left_images (B,3,H,W)
            image_sizes = [image.shape[-2:] for image in images]

            image_list = ImageList(
                tensors=tensors,
                image_sizes=image_sizes
            )

            features = {"0": F_di}
            
            # ---- 여기가 핵심 패치 ----
            was_training = self.rpn.training
            self.rpn.eval()
            with torch.no_grad():
                proposals, _ = self.rpn(image_list, features)
            self.rpn.train(was_training)
            # ----------------------------

            # proposals, _ = self.rpn(image_list, features)
            # no proposals
            if len(proposals[0]) == 0:
                L_ic = Fb.new_tensor(0.0)
            else:
                # RoIAlign (each RoI → 7×7 patch)
                P    = roi_align(F_di,  proposals, output_size=(7, 7))
                Pi2i = roi_align(Fi2i, proposals, output_size=(7, 7))
                Pi2s = roi_align(Fi2s, proposals, output_size=(7, 7))

                # flatten
                def flat_norm(x):
                    x = x.flatten(1)
                    return F.normalize(x, dim=1)

                Pf    = flat_norm(P)
                Pi2if = flat_norm(Pi2i)
                Pi2sf = flat_norm(Pi2s)

                s_pos = torch.sum(Pf * Pi2if, dim=1)
                s_neg = torch.sum(Pf * Pi2sf, dim=1)

                L_ic = nce(s_pos, s_neg)

        loss_dict = dict(L_gc=L_gc, L_ic=L_ic)
        return F_di, F_ds, loss_dict, proposals
