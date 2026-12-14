"""Anchor-based monocular 3D head with a geometric depth branch (GeoDepth).

Motivation (see visualDet3D/monogeodg/docs/MonoGeoDG.md)
---------------------------------
The direct depth regression of the base head (``z = mean_a + std_a * dz``) is an
appearance -> depth mapping.  Under unseen image corruptions this mapping collapses
(MonoWAD: Clear 21.08 -> Defocus 1.33 3D AP) while the *vertical extent* of an object
in the image survives blur / noise much better.  We therefore add a second depth
estimate that is computed from geometry:

    h_kp = v_bottom - v_top            (image-plane height of the 3D box's central
                                        vertical segment)
    z_geo = f_y * H_3d / h_kp           (pinhole projection)

This is *exact* in VisualDet3D's label convention: the stored depth is the homogeneous
depth ``z + P2[2,3]`` (see ``KittiMonoDataset._reproject``), and for two points that
differ only in camera-Y by H at that depth, ``v_b - v_t = f_y * H / (z + P2[2,3])``.
So the regression target is ``h_kp* = f_y * h_3d* / z*`` and needs no extra labels.

z_geo is also *equivariant to the focal length* (z scales with f_y), which the direct,
anchor-prior based depth is not.  This is the property one needs for camera shifts.

Both estimates carry a learned Laplacian log-scale (in log-depth, i.e. relative error),
and are fused with inverse-scale weights.  If the appearance branch becomes unreliable
on perturbed views, the fusion can move weight to the geometric branch.

Extra regression channels per anchor (appended after the 12 base channels):
    12: d_kp  = log(h_kp / anchor_h) / KP_STD
    13: s_dir = log scale of log(z_dir)
    14: s_geo = log scale of log(z_geo)
"""
import copy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict
from torchvision.ops import nms

from visualDet3D.networks.heads.detection_3d_head import AnchorBasedDetection3DHead

KP_STD = 0.2           # same normalisation as the 2D box height delta
S_MIN, S_MAX = -6.0, 3.0
MIN_DEPTH = 0.5


def sigmoid_focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float,
                       balance_weights: torch.Tensor) -> torch.Tensor:
    """Device-agnostic copy of visualDet3D SigmoidFocalLoss (targets: -1 ignore, 0, 1)."""
    probs = torch.sigmoid(logits)
    focal_weight = torch.where(targets == 1., 1. - probs, probs).pow(gamma)
    bce = -(targets * F.logsigmoid(logits)) * balance_weights - ((1 - targets) * F.logsigmoid(-logits))
    loss = focal_weight * bce
    loss = torch.where(targets != -1.0, loss, torch.zeros_like(loss))
    loss = torch.where(loss < 1e-5, torch.zeros_like(loss), loss)
    return loss


class GeoAnchorBasedDetection3DHead(AnchorBasedDetection3DHead):
    NUM_BASE_REG = 12
    NUM_EXTRA_REG = 3
    IDX_Z, IDX_H3D = 6, 10
    IDX_KP, IDX_SD, IDX_SG = 12, 13, 14

    def __init__(self, geo_cfg: Dict = None, **kwargs):
        layer_cfg = EasyDict(copy.deepcopy(dict(kwargs.get('layer_cfg', EasyDict()))))
        layer_cfg['num_reg_output'] = self.NUM_BASE_REG + self.NUM_EXTRA_REG
        kwargs['layer_cfg'] = layer_cfg
        super().__init__(**kwargs)
        geo_cfg = EasyDict(geo_cfg if geo_cfg is not None else {})
        self.use_geo = geo_cfg.get('enable', True)
        self.w_kp = float(geo_cfg.get('w_kp', 1.0))
        self.w_nll = float(geo_cfg.get('w_nll', 0.5))
        self.w_fuse = float(geo_cfg.get('w_fuse', 1.0))
        self.depth_mode = geo_cfg.get('depth_mode', 'fused')      # fused | direct | geo
        self.score_depth_conf = bool(geo_cfg.get('score_depth_conf', False))

    # ------------------------------------------------------------------ geometry
    def decode_geo(self, reg: torch.Tensor, anchor_boxes: torch.Tensor, mean_std: torch.Tensor,
                   fy) -> Dict[str, torch.Tensor]:
        """reg: [N,15]; anchor_boxes: [N,4]; mean_std: [N,6,2] prior of the chosen class;
        fy: float / 0-d tensor / [N] tensor (focal length of the *network input* P2)."""
        z_dir = reg[:, self.IDX_Z] * mean_std[:, 0, 1] + mean_std[:, 0, 0]
        h3d = reg[:, self.IDX_H3D] * mean_std[:, 4, 1] + mean_std[:, 4, 0]
        anchor_h = (anchor_boxes[:, 3] - anchor_boxes[:, 1]).clamp(min=1.0)
        h_kp = anchor_h * torch.exp(KP_STD * reg[:, self.IDX_KP].clamp(-20, 20))
        z_geo = fy * h3d.clamp(min=0.1) / h_kp.clamp(min=1e-2)
        log_zd = torch.log(z_dir.clamp(min=MIN_DEPTH))
        log_zg = torch.log(z_geo.clamp(min=MIN_DEPTH))
        s_d = reg[:, self.IDX_SD].clamp(S_MIN, S_MAX)
        s_g = reg[:, self.IDX_SG].clamp(S_MIN, S_MAX)
        w_d, w_g = torch.exp(-s_d), torch.exp(-s_g)
        log_zf = (w_d * log_zd + w_g * log_zg) / (w_d + w_g)
        s_f = -torch.log(w_d + w_g)
        return dict(z_dir=z_dir, z_geo=z_geo, h_kp=h_kp, h3d=h3d, log_zd=log_zd, log_zg=log_zg,
                    s_d=s_d, s_g=s_g, log_zf=log_zf, s_f=s_f, w_geo=w_g / (w_d + w_g))

    def _geo_losses(self, reg: torch.Tensor, pos_anchors: torch.Tensor, sel_mean_std: torch.Tensor,
                    fy, pos_gt: torch.Tensor) -> torch.Tensor:
        """Returns [4] = (kp, nll_dir, nll_geo, fuse) averaged over positives."""
        z_gt = pos_gt[:, 7].clamp(min=MIN_DEPTH)
        h_gt = pos_gt[:, 9]
        anchor_h = (pos_anchors[:, 3] - pos_anchors[:, 1]).clamp(min=1.0)
        hkp_gt = (fy * h_gt / z_gt).clamp(min=1e-2)
        dkp_target = torch.log(hkp_gt / anchor_h) / KP_STD
        l_kp = self.loss_bbox(dkp_target[:, None], reg[:, self.IDX_KP:self.IDX_KP + 1])[:, 0]
        d = self.decode_geo(reg, pos_anchors, sel_mean_std, fy)
        log_zt = torch.log(z_gt)
        nll_d = (d['log_zd'] - log_zt).abs() * torch.exp(-d['s_d']) + d['s_d']
        nll_g = (d['log_zg'] - log_zt).abs() * torch.exp(-d['s_g']) + d['s_g']
        fuse = (d['log_zf'] - log_zt).abs()
        return torch.stack([l_kp.mean(), nll_d.mean(), nll_g.mean(), fuse.mean()])

    # ------------------------------------------------------------------ loss
    def loss(self, cls_scores, reg_preds, anchors, annotations, P2s):
        batch_size = cls_scores.shape[0]
        anchor = anchors['anchors'][0]
        anchor_mean_std_3d = anchors['anchor_mean_std_3d']
        cls_loss, reg_loss, geo_loss, number_of_positives = [], [], [], []
        n_terms = self.num_regression_loss_terms

        for j in range(batch_size):
            reg_pred = reg_preds[j]
            cls_score = cls_scores[j][..., 0:self.num_classes]
            alpha_score = cls_scores[j][..., self.num_classes:self.num_classes + 1]

            useful_mask = anchors['mask'][j]
            anchor_j = anchor[useful_mask]
            anchor_mean_std_3d_j = anchor_mean_std_3d[useful_mask]
            reg_pred = reg_pred[useful_mask]
            cls_score = cls_score[useful_mask]
            alpha_score = alpha_score[useful_mask]

            bbox_annotation = annotations[j, :, :]
            bbox_annotation = bbox_annotation[bbox_annotation[:, 4] != -1]
            if len(bbox_annotation) == 0:
                cls_loss.append(cls_score.sum() * 0.0)
                reg_loss.append(reg_preds.new_zeros(n_terms))
                geo_loss.append(reg_preds.new_zeros(4))
                number_of_positives.append(0)
                continue

            assign = self._assign(anchor_j, bbox_annotation, **self.loss_cfg)
            samp = self._sample(assign, anchor_j, bbox_annotation)
            labels = anchor_j.new_full((anchor_j.shape[0], self.num_classes), -1, dtype=torch.float)
            pos_inds, neg_inds = samp['pos_inds'], samp['neg_inds']

            appended = False
            if len(pos_inds) > 0:
                pos_assigned_gt_label = bbox_annotation[samp['pos_assigned_gt_inds'], 4].long()
                selected_mask, selected_anchor_3d = self._get_anchor_3d(
                    samp['pos_bboxes'], anchor_mean_std_3d_j[pos_inds], pos_assigned_gt_label)
                if len(selected_anchor_3d) > 0:
                    pos_inds = pos_inds[selected_mask]
                    pos_bboxes = samp['pos_bboxes'][selected_mask]
                    pos_gt_bboxes = samp['pos_gt_bboxes'][selected_mask]
                    targets, targets_alpha = self._encode(pos_bboxes, pos_gt_bboxes, selected_anchor_3d)
                    label_index = pos_assigned_gt_label[selected_mask]
                    labels[pos_inds, :] = 0
                    labels[pos_inds, label_index] = 1

                    rp = reg_pred[pos_inds]
                    reg_l = self.loss_bbox(targets, rp[:, :self.NUM_BASE_REG])
                    alpha_l = self.alpha_loss(alpha_score[pos_inds], targets_alpha)
                    reg_loss.append((torch.cat([reg_l, alpha_l], dim=1) * self.regression_weight).mean(dim=0))
                    if self.use_geo:
                        geo_loss.append(self._geo_losses(rp, pos_bboxes, selected_anchor_3d, P2s[j, 1, 1], pos_gt_bboxes))
                    else:
                        geo_loss.append(reg_preds.new_zeros(4))
                    number_of_positives.append(bbox_annotation.shape[0])
                    appended = True
            if not appended:
                # same convention as the base head: zero regression loss, still counted
                reg_loss.append(reg_preds.new_zeros(n_terms))
                geo_loss.append(reg_preds.new_zeros(4))
                number_of_positives.append(bbox_annotation.shape[0])

            if len(neg_inds) > 0:
                labels[neg_inds, :] = 0
            denom = max(len(pos_inds) + len(neg_inds), 1)
            cls_loss.append(sigmoid_focal_loss(cls_score, labels, self.focal_loss_gamma,
                                               self.balance_weights).sum() / denom)

        weights = reg_preds.new_tensor(number_of_positives, dtype=torch.float).unsqueeze(1)  # [B,1]
        norm = weights.sum() + 1e-6
        cls_loss = torch.stack(cls_loss).mean(dim=0, keepdim=True)
        reg_loss = torch.sum(weights * torch.stack(reg_loss) / norm, dim=0).mean(dim=0, keepdim=True)
        geo = torch.sum(weights * torch.stack(geo_loss) / norm, dim=0)  # [4]
        geo_total = (self.w_kp * geo[0] + self.w_nll * (geo[1] + geo[2]) + self.w_fuse * geo[3]).view(1)
        total_reg = reg_loss + geo_total
        loss_dict = dict(cls_loss=cls_loss.detach(), reg_loss=reg_loss.detach(),
                         geo_kp=geo[0].detach(), geo_nll_dir=geo[1].detach(),
                         geo_nll_geo=geo[2].detach(), geo_fuse=geo[3].detach(),
                         total_loss=(cls_loss + total_reg).detach())
        return cls_loss, total_reg, loss_dict

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def get_bboxes(self, cls_scores, reg_preds, anchors, P2s, img_batch=None):
        assert cls_scores.shape[0] == 1  # batch == 1
        cls_scores = cls_scores.sigmoid()
        cls_score = cls_scores[0][..., 0:self.num_classes]
        alpha_score = cls_scores[0][..., self.num_classes:self.num_classes + 1]
        reg_pred = reg_preds[0]

        anchor = anchors['anchors'][0]
        anchor_mean_std_3d = anchors['anchor_mean_std_3d']
        useful_mask = anchors['mask'][0]
        anchor = anchor[useful_mask]
        cls_score = cls_score[useful_mask]
        alpha_score = alpha_score[useful_mask]
        reg_pred = reg_pred[useful_mask]
        anchor_mean_std_3d = anchor_mean_std_3d[useful_mask]

        score_thr = getattr(self.test_cfg, 'score_thr', 0.5)
        max_score, label = cls_score.max(dim=-1)
        keep = max_score > score_thr
        anchor, anchor_mean_std_3d = anchor[keep], anchor_mean_std_3d[keep]
        alpha_score, reg_pred = alpha_score[keep], reg_pred[keep]
        max_score, label = max_score[keep], label[keep]

        bboxes, mask = self._decode(anchor, reg_pred[:, :self.NUM_BASE_REG], anchor_mean_std_3d, label, alpha_score)
        if self.use_geo and self.depth_mode != 'direct' and len(bboxes) > 0:
            one_hot = F.one_hot(label, anchor_mean_std_3d.shape[1]).bool()
            sel = anchor_mean_std_3d[one_hot]  # [N,6,2]
            d = self.decode_geo(reg_pred, anchor, sel, P2s[0, 1, 1])
            bboxes[:, 6] = torch.exp(d['log_zf'] if self.depth_mode == 'fused' else d['log_zg'])
            if self.score_depth_conf:
                max_score = max_score * torch.exp(-torch.exp(d['s_f']))
        if img_batch is not None:
            bboxes = self.clipper(bboxes, img_batch)
        # (the base head masks only the scores here; keep boxes/labels aligned)
        bboxes, max_score, label = bboxes[mask], max_score[mask], label[mask]

        nms_iou_thr = getattr(self.test_cfg, 'nms_iou_thr', 0.5)
        if getattr(self.test_cfg, 'cls_agnostic', True) or len(bboxes) == 0:
            keep_inds = nms(bboxes[:, :4], max_score, nms_iou_thr)
        else:
            offset = bboxes[:, :4].max() + 1
            keep_inds = nms(bboxes[:, :4] + label.float().unsqueeze(1) * offset, max_score, nms_iou_thr)
        bboxes, max_score, label = bboxes[keep_inds], max_score[keep_inds], label[keep_inds]

        if getattr(self.test_cfg, 'post_optimization', False):
            max_score, bboxes, label = self._post_process(max_score, bboxes, label, P2s)
        return max_score, bboxes, label
