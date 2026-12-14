"""MonoGeoDG: clean-only single-domain generalisation for monocular 3D detection.

Problem setting (visualDet3D/monogeodg/docs/MonoGeoDG.md)
    train on clean KITTI only -> test on unseen image corruptions (KITTI-C protocol),
    no target data, no test-time adaptation, training augmentations disjoint from the
    test corruption operators.

Three parts, each switchable from the config (``detector.dg``) for ablations:
    1. PPSA  : phase-preserving spectral augmentation  (monogeodg/models/spectral_aug.py)
    2. GeoDepth head: direct + geometric depth with uncertainty fusion
                       (monogeodg/models/geo_head.py)
    3. GCD   : geometry-consistency distillation.  A teacher (EMA of the student, or the
               student itself with stop-grad) sees the clean image; the student sees the
               PPSA view.  Because PPSA keeps every 3D label valid, the teacher's geometric
               outputs (dense depth distribution, per-anchor 3D box, fused depth, class
               scores) are valid targets for the perturbed view.  Invariance is required
               on *outputs that must not change*, instead of forcing a feature split into
               "domain-invariant / domain-specific" parts as in the previous MonoSDG code.

All three disabled == a correctly wired MonoDTR-style source-only baseline
(MonoWAD without the weather codebook / diffusion; the DTR output feeds the head).
"""
import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict

from visualDet3D.networks.utils.registry import DETECTOR_DICT
from visualDet3D.networks.backbones.dla import dla102
from visualDet3D.networks.backbones.dlaup import DLAUp
from visualDet3D.networks.detectors.dfe import DepthAwareFE
from visualDet3D.networks.detectors.dpe import DepthAwarePosEnc
from visualDet3D.networks.detectors.dtr import DepthAwareTransformer
from visualDet3D.networks.heads.depth_losses import bin_depths, DepthFocalLoss
from visualDet3D.monogeodg.models.geo_head import GeoAnchorBasedDetection3DHead
from visualDet3D.monogeodg.models.spectral_aug import PhasePreservingSpectralAug


class MonoDTRCore(nn.Module):
    """DLA102 + DLAUp + depth-aware feature enhancement + depth-aware transformer."""

    def __init__(self, pretrained: bool = True, output_channel_num: int = 256):
        super().__init__()
        self.backbone = dla102(pretrained=pretrained, return_levels=True)
        channels = self.backbone.channels
        self.first_level = 3
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]
        self.neck = DLAUp(channels[self.first_level:], scales_list=scales)
        C = output_channel_num
        self.output_channel_num = C
        self.dfe = DepthAwareFE(C)
        self.depth_embed = nn.Embedding(100, C)
        self.dpe = DepthAwarePosEnc(C)
        self.dtr = DepthAwareTransformer(C)
        self.img_conv = nn.Conv2d(C, C, kernel_size=3, padding=1)

    def forward(self, images: torch.Tensor):
        x = self.neck(self.backbone(images)[self.first_level:])
        N, C, H, W = x.shape
        depth_logits, depth_guide, depth_feat = self.dfe(x)
        depth_feat = depth_feat.permute(0, 2, 3, 1).reshape(N, H * W, C)
        depth_emb = self.depth_embed(depth_guide.argmax(1)).view(N, H * W, C)
        depth_emb = self.dpe(depth_emb, (H, W))
        img_feat = (x + self.img_conv(x)).view(N, H * W, C)
        feat = self.dtr(depth_feat, img_feat, depth_emb)
        feat = feat.permute(0, 2, 1).reshape(N, C, H, W)
        return feat, depth_logits  # feat goes to the head (the old code returned F_di here)


DEFAULT_DG = EasyDict(
    use_ppsa=True,
    use_consistency=True,
    teacher='ema',            # 'ema' | 'self'
    ema_momentum=0.999,
    test_with_ema=True,
    sup_on_clean=True,        # supervised loss on the clean view as well as the PPSA view
    tau=0.5,                  # teacher confidence for anchor-level consistency
    w_cls=1.0, w_reg=1.0, w_z=1.0, w_depth_dist=1.0,
    depth_temperature=1.0,
    warmup_iters=2000,        # linear ramp of the consistency weight
    w_depth_sup=1.0,
    ppsa=EasyDict(),
)


@DETECTOR_DICT.register_module
class MonoGeoDG(nn.Module):
    CONS_REG_IDX = list(range(0, 13))  # 2D box, projected centre, z, sin/cos, dims, d_kp

    def __init__(self, network_cfg):
        super().__init__()
        self.obj_types = network_cfg.obj_types
        dg = copy.deepcopy(DEFAULT_DG)
        dg.update(EasyDict(getattr(network_cfg, 'dg', EasyDict())))
        self.dg = dg

        self.core = MonoDTRCore(pretrained=getattr(network_cfg, 'pretrained_backbone', True))
        self.bbox_head = GeoAnchorBasedDetection3DHead(**network_cfg.head)
        self.depth_loss = DepthFocalLoss(96)

        self.ppsa = PhasePreservingSpectralAug(**dg.ppsa) if dg.use_ppsa else None
        self.use_consistency = bool(dg.use_consistency and dg.use_ppsa)
        if self.use_consistency and dg.teacher == 'self' and not dg.sup_on_clean:
            raise ValueError("teacher='self' needs sup_on_clean=True (the clean pass is the teacher)")

        self.register_buffer('global_step', torch.zeros((), dtype=torch.long))
        self.ema = None
        if self.use_consistency and dg.teacher == 'ema':
            self.ema = nn.ModuleDict(dict(core=copy.deepcopy(self.core), head=copy.deepcopy(self.bbox_head)))
            for p in self.ema.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _run(core, head, images, P2):
        feat, depth_logits = core(images)
        cls_preds, reg_preds = head(dict(features=feat, P2=P2, image=images))
        return cls_preds, reg_preds, depth_logits

    def _get_anchor(self, images, P2):
        anchors_module = self.bbox_head.anchors
        # visualDet3D's Anchors caches by P2 and compares tensors before shapes
        if getattr(anchors_module, 'P2', None) is not None and anchors_module.P2.shape != P2.shape:
            anchors_module.P2 = None
        return self.bbox_head.get_anchor(images, P2)

    @torch.no_grad()
    def _ema_update(self):
        step = int(self.global_step.item())
        m = min(float(self.dg.ema_momentum), (1.0 + step) / (10.0 + step))
        for ema_mod, mod in ((self.ema['core'], self.core), (self.ema['head'], self.bbox_head)):
            for pe, p in zip(ema_mod.parameters(), mod.parameters()):
                pe.mul_(m).add_(p.detach(), alpha=1.0 - m)
            for be, b in zip(ema_mod.buffers(), mod.buffers()):
                be.copy_(b)

    def _ramp(self) -> float:
        w = int(self.dg.warmup_iters)
        return 1.0 if w <= 0 else min(1.0, float(self.global_step.item()) / w)

    # ------------------------------------------------------------------ consistency
    def _consistency(self, s_cls, s_reg, s_dlog, t_cls, t_reg, t_dlog, anchors, mask, P2):
        dg, head = self.dg, self.bbox_head
        nc = head.num_classes
        zero = s_reg.sum() * 0.0
        t_prob = t_cls[..., :nc].sigmoid()
        conf, lab = t_prob.max(dim=-1)                                     # [B,N]

        # (a) class-score consistency on all useful anchors
        l_cls = F.binary_cross_entropy_with_logits(s_cls[..., :nc][mask], t_prob[mask]) if mask.any() else zero

        # (b) per-anchor 3D consistency on teacher-confident anchors
        sel = mask & (conf > dg.tau)
        l_reg, l_z = zero, zero
        n_sel = int(sel.sum().item())
        if n_sel > 0:
            w = conf[sel]
            sr, tr = s_reg[sel], t_reg[sel]
            idx = self.CONS_REG_IDX
            l_reg = (F.smooth_l1_loss(sr[:, idx], tr[:, idx], reduction='none', beta=0.1).mean(-1) * w).sum() / w.sum()
            b_idx, n_idx = sel.nonzero(as_tuple=True)
            boxes = anchors['anchors'][0][n_idx]
            prior = anchors['anchor_mean_std_3d'][n_idx, lab[sel]]          # [M,6,2]
            fy = P2[b_idx, 1, 1]
            ds = head.decode_geo(sr, boxes, prior, fy)
            dt = head.decode_geo(tr, boxes, prior, fy)
            l_z = ((ds['log_zf'] - dt['log_zf']).abs() * w).sum() / w.sum()

        # (c) dense depth-distribution consistency (label-free, every pixel)
        T = float(dg.depth_temperature)
        p_t = F.softmax(t_dlog / T, dim=1)
        l_dd = (p_t * (torch.log(p_t + 1e-8) - F.log_softmax(s_dlog / T, dim=1))).sum(dim=1).mean()

        total = dg.w_cls * l_cls + dg.w_reg * l_reg + dg.w_z * l_z + dg.w_depth_dist * l_dd
        stats = dict(cons_cls=l_cls.detach(), cons_reg=l_reg.detach(), cons_z=l_z.detach(),
                     cons_depth=l_dd.detach(), cons_num_anchor=s_reg.new_tensor(float(n_sel)))
        return total, stats

    # ------------------------------------------------------------------ train / test
    def train_forward(self, left_images, P2, annotations, bbox2d=None, bbox3d=None, depth_gt=None):
        dg = self.dg
        B = left_images.shape[0]
        if self.ema is not None:
            self._ema_update()          # lagged by one optimizer step; keeps the trainer untouched
        self.global_step += 1

        views = [left_images]
        if self.ppsa is not None:
            aug = self.ppsa(left_images)
            views = [left_images, aug] if dg.sup_on_clean else [aug]
        V = len(views)
        x = torch.cat(views, dim=0)
        P2x = P2.repeat(V, 1, 1)
        ann_x = annotations.repeat(V, 1, 1)

        cls_preds, reg_preds, depth_logits = self._run(self.core, self.bbox_head, x, P2x)
        anchors = self._get_anchor(x, P2x)
        cls_loss, reg_loss, loss_dict = self.bbox_head.loss(cls_preds, reg_preds, anchors, ann_x, P2x)

        if depth_gt is not None:
            depth_target = bin_depths(depth_gt, mode="LID", depth_min=1, depth_max=80, num_bins=96, target=True)
            depth_target = depth_target.unsqueeze(1).repeat(V, 1, 1, 1)
            depth_loss = self.depth_loss(depth_logits, depth_target)
            reg_loss = reg_loss + dg.w_depth_sup * depth_loss
            loss_dict['depth_loss'] = depth_loss.detach()

        cons = reg_loss.new_zeros(1)
        if self.use_consistency:
            s = slice((V - 1) * B, V * B)   # the PPSA half
            with torch.no_grad():
                if self.ema is not None:
                    self.ema.eval()
                    t_cls, t_reg, t_dlog = self._run(self.ema['core'], self.ema['head'], left_images, P2)
                else:
                    t_cls, t_reg, t_dlog = cls_preds[:B].detach(), reg_preds[:B].detach(), depth_logits[:B].detach()
            mask = anchors['mask'][s]
            cons_total, stats = self._consistency(cls_preds[s], reg_preds[s], depth_logits[s],
                                                  t_cls, t_reg, t_dlog, anchors, mask, P2)
            cons = (self._ramp() * cons_total).view(1)
            loss_dict.update(stats)

        loss_dict['proposed_loss'] = cons.detach()   # key read by scripts/train.py for logging
        loss_dict['total_loss'] = (cls_loss + reg_loss + cons).detach()
        return cls_loss, reg_loss, cons, loss_dict

    @torch.no_grad()
    def test_forward(self, left_images, P2):
        if self.ema is not None and self.dg.test_with_ema:
            core, head = self.ema['core'], self.ema['head']
        else:
            core, head = self.core, self.bbox_head
        cls_preds, reg_preds, _ = self._run(core, head, left_images, P2)
        anchors = self._get_anchor(left_images, P2)
        return head.get_bboxes(cls_preds, reg_preds, anchors, P2, left_images)

    def forward(self, inputs):
        if isinstance(inputs, (list, tuple)) and len(inputs) >= 4:
            return self.train_forward(*inputs)
        return self.test_forward(*inputs)
