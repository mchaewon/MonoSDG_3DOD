"""CPU tests for the MonoGeoDG pipeline (no GPU, no KITTI data needed).

    python -m pytest visualDet3D/monogeodg/tests -q        (from the repository root)

The compiled DCN extension and the CUDA KITTI evaluator are not needed: the DCN layer
is replaced by a plain conv when the extension cannot be loaded, and numba runs its
CUDA kernels in the simulator.  Anchor priors are written to a temporary directory.
"""
import glob
import importlib
import math
import os
import sys
import tempfile
import types

os.environ.setdefault('NUMBA_ENABLE_CUDASIM', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))       # repository root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))           # monogeodg/scripts

import numpy as np
import pytest
import torch
import torch.nn as nn
from easydict import EasyDict as edict


def _install_dcn_stub():
    try:
        importlib.import_module('visualDet3D.networks.lib.ops.dcn.deform_conv_ext')
        return False
    except Exception:
        pass

    class _PlainConv(nn.Conv2d):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     dilation=1, groups=1, deformable_groups=1, bias=True):
            super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    ops = types.ModuleType('visualDet3D.networks.lib.ops')
    ops.ModulatedDeformConvPack = _PlainConv
    ops.DeformConvPack = _PlainConv
    sys.modules['visualDet3D.networks.lib.ops'] = ops
    return True


_install_dcn_stub()
torch.manual_seed(0)

import visualDet3D.monogeodg  # noqa: E402,F401  (registers MonoGeoDG components)
from visualDet3D.monogeodg.data import corruptions as C  # noqa: E402
from visualDet3D.monogeodg.data.datasets import KittiMonoCorruptDataset, virtual_camera_matrix  # noqa: E402
from visualDet3D.monogeodg.evaluation import robustness as R  # noqa: E402
from visualDet3D.monogeodg.evaluation.result_parser import car_3d_moderate, parse_kitti_result  # noqa: E402
from visualDet3D.monogeodg.models.geo_head import KP_STD, GeoAnchorBasedDetection3DHead  # noqa: E402
from visualDet3D.monogeodg.models.spectral_aug import PhasePreservingSpectralAug  # noqa: E402
from visualDet3D.networks.utils.registry import DETECTOR_DICT  # noqa: E402

H_IN, W_IN = 96, 320          # small network input for CPU
SCALE = W_IN / 1242.0


def kitti_P2(scale=SCALE, crop_top=100 * SCALE):
    P = np.array([[721.5377, 0, 609.5593, 44.85728],
                  [0, 721.5377, 172.854, 0.2163791],
                  [0, 0, 1, 0.002745884]], dtype=np.float64)
    P[0:2] *= scale
    P[1, 2] -= crop_top
    return P


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope='module')
def pre_dir():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, 'training'))
    n_scales, n_ratios = 16, 3
    mean = np.zeros((n_scales, n_ratios, 6))
    std = np.ones((n_scales, n_ratios, 6))
    sizes = 24 * np.array([2 ** (i / 4.0) for i in range(16)])
    for i, s in enumerate(sizes):           # depth prior shrinks with the anchor size
        mean[i, :, 0] = np.clip(721.5 * SCALE * 1.5 / (s * SCALE + 1e-6) * SCALE, 5, 60)
        std[i, :, 0] = 8.0
    mean[..., 3], mean[..., 4], mean[..., 5] = 1.6, 1.5, 3.9
    std[..., 3:6] = 0.2
    np.save(os.path.join(d, 'training', 'anchor_mean_Car.npy'), mean)
    np.save(os.path.join(d, 'training', 'anchor_std_Car.npy'), std)
    return d


def head_cfg(pre_dir, geo=True, score_thr=0.0):
    anchors = edict(obj_types=['Car'], pyramid_levels=[3], strides=[8], sizes=[24],
                    ratios=np.array([0.5, 1, 2.0]), scales=np.array([2 ** (i / 4.0) for i in range(16)]))
    return edict(
        num_regression_loss_terms=13, preprocessed_path=pre_dir, num_classes=1, anchors_cfg=anchors,
        layer_cfg=edict(num_features_in=256, num_cls_output=2, num_reg_output=12,
                        cls_feature_size=64, reg_feature_size=64),
        loss_cfg=edict(fg_iou_threshold=0.5, bg_iou_threshold=0.4, L1_regression_alpha=25,
                       focal_loss_gamma=2.0, balance_weight=[20.0],
                       regression_weight=[1, 1, 1, 1, 1, 1, 12, 1, 1, 0.5, 0.5, 0.5, 1]),
        test_cfg=edict(score_thr=score_thr, cls_agnostic=False, nms_iou_thr=0.4, post_optimization=False),
        geo_cfg=edict(enable=geo, depth_mode='fused' if geo else 'direct'),
    )


def make_annotation(P2, objs):
    """objs: list of (x, y_bottom, z, w, h, l, ry) -> [1, N, 12] visualDet3D annotation."""
    rows = []
    for (x, y, z, w, h, l, ry) in objs:
        # 2D box from the 8 projected corners
        xs = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
        zs = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
        ys = np.array([0, 0, 0, 0, -h, -h, -h, -h])
        Rm = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        pts = Rm @ np.stack([xs, ys, zs]) + np.array([[x], [y], [z]])
        uvw = P2 @ np.vstack([pts, np.ones((1, 8))])
        u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
        c = P2 @ np.array([x, y - h / 2, z, 1.0])
        alpha = ry - math.atan2(x + P2[0, 3] / P2[0, 0], z)
        rows.append([u.min(), v.min(), u.max(), v.max(), 0, c[0] / c[2], c[1] / c[2], c[2], w, h, l, alpha])
    return torch.tensor([rows], dtype=torch.float32)


DET_OBJS = [(1.0, 1.65, 12.0, 1.6, 1.5, 3.9, 0.3), (-4.0, 1.7, 20.0, 1.7, 1.6, 4.2, -1.2)]


# ------------------------------------------------------------------ PPSA
def test_ppsa_preserves_phase_and_shape():
    torch.manual_seed(1)
    aug = PhasePreservingSpectralAug(p_mix=1.0, mix_max=0.5, p_envelope=1.0, max_log_gain=0.15)
    mean, std = aug.rgb_mean, aug.rgb_std
    base = 0.5 + 0.08 * torch.randn(2, 3, 64, 96)           # stays inside [0,1]: no clamping
    x = (base - mean) / std
    out, info = aug(x, return_info=True)
    assert out.shape == x.shape and info['mixed'].all() and info['enveloped'].all()
    rgb_in, rgb_out = x * std + mean, out * std + mean
    assert rgb_out.min() > 0 and rgb_out.max() < 1
    s_in, s_out = torch.fft.fft2(rgb_in), torch.fft.fft2(rgb_out)
    strong = s_in.abs() > 1.0                                # skip near-zero bins (phase undefined)
    dphi = torch.angle(s_out[strong] * torch.conj(s_in[strong])).abs()
    assert dphi.max() < 1e-3, dphi.max()
    assert not torch.allclose(out, x)


def test_ppsa_identity_when_disabled_and_queue_bs1():
    aug = PhasePreservingSpectralAug(p_mix=0.0, p_envelope=0.0)
    x = torch.randn(1, 3, 32, 48) * 3                        # values outside the clamp range
    assert torch.equal(aug(x), x)                            # untouched, no clamp side effect
    aug2 = PhasePreservingSpectralAug(p_mix=1.0, p_envelope=0.0, mix_max=0.5)
    a = aug2(torch.randn(1, 3, 32, 48) * 0.2)                # first call: empty queue -> identity
    b, info = aug2(torch.randn(1, 3, 32, 48) * 0.2, return_info=True)
    assert info['mixed'].all()                               # batch size 1 uses the queue


# ------------------------------------------------------------------ geometry
def test_zgeo_is_exact_in_visualdet3d_label_convention():
    P2 = kitti_P2()
    rng = np.random.RandomState(0)
    for _ in range(20):
        x, yb, z, h = rng.uniform(-10, 10), rng.uniform(1, 2), rng.uniform(5, 70), rng.uniform(1.2, 2.0)
        top = P2 @ np.array([x, yb - h, z, 1.0])
        bot = P2 @ np.array([x, yb, z, 1.0])
        h_kp = bot[1] / bot[2] - top[1] / top[2]
        z_annot = (P2 @ np.array([x, yb - h / 2, z, 1.0]))[2]  # what _reproject stores
        assert abs(P2[1, 1] * h / h_kp - z_annot) < 1e-6 * z_annot
        # P2[1,3] != 0 does not matter, P2[2,3] does: z_annot = z + P2[2,3]
        assert abs(z_annot - (z + P2[2, 3])) < 1e-9


def test_decode_geo_recovers_depth_and_is_focal_equivariant(pre_dir):
    head = GeoAnchorBasedDetection3DHead(**head_cfg(pre_dir))
    N = 5
    anchors = torch.tensor([[100., 40., 140., 70.]]).repeat(N, 1)
    prior = torch.zeros(N, 6, 2)
    prior[:, 0] = torch.tensor([20., 8.])
    prior[:, 4] = torch.tensor([1.5, 0.2])
    z_true = torch.tensor([8., 15., 25., 40., 60.])
    h_true = torch.tensor([1.4, 1.5, 1.6, 1.5, 1.8])
    fy = 721.5 * SCALE
    reg = torch.zeros(N, 15)
    reg[:, 10] = (h_true - 1.5) / 0.2
    reg[:, 12] = torch.log(fy * h_true / z_true / 30.0) / KP_STD
    d = head.decode_geo(reg, anchors, prior, fy)
    assert torch.allclose(d['z_geo'], z_true, rtol=1e-4)
    d2 = head.decode_geo(reg, anchors, prior, 2 * fy)       # same image, focal x2 -> depth x2
    assert torch.allclose(d2['z_geo'], 2 * z_true, rtol=1e-4)
    assert torch.allclose(d2['z_dir'], d['z_dir'])           # the direct branch is not


# ------------------------------------------------------------------ head
def test_head_loss_backward_and_decoding(pre_dir):
    head = GeoAnchorBasedDetection3DHead(**head_cfg(pre_dir, score_thr=0.0))
    head.train()
    P2 = torch.tensor(kitti_P2(), dtype=torch.float32)[None]
    img = torch.zeros(1, 3, H_IN, W_IN)
    feat = torch.randn(1, 256, H_IN // 8, W_IN // 8, requires_grad=True)
    cls, reg = head(dict(features=feat, P2=P2, image=img))
    assert reg.shape[-1] == 15
    anchors = head.get_anchor(img, P2)
    ann = make_annotation(kitti_P2(), DET_OBJS)
    cls_loss, reg_loss, ld = head.loss(cls, reg, anchors, ann, P2)
    assert torch.isfinite(cls_loss).all() and torch.isfinite(reg_loss).all()
    for k in ('geo_kp', 'geo_nll_dir', 'geo_nll_geo', 'geo_fuse'):
        assert k in ld and torch.isfinite(ld[k])
    assert float(ld['geo_kp']) > 0, 'no positive anchors were assigned'
    (cls_loss + reg_loss).sum().backward()
    # the base head zero-initialises its output convs, so check their weight gradients
    for seq in (head.cls_feature_extraction, head.reg_feature_extraction):
        g = seq[-2].weight.grad
        assert g is not None and g.abs().sum() > 0
    # the three GeoDepth channels receive gradient too
    g_reg = head.reg_feature_extraction[-2].weight.grad.view(-1, 15, *head.reg_feature_extraction[-2].weight.shape[1:])
    assert g_reg[:, 12:15].abs().sum() > 0

    # empty annotations
    empty = torch.full((1, 1, 12), -1.0)
    c2, r2, _ = head.loss(cls.detach(), reg.detach(), anchors, empty, P2)
    assert float(r2.sum()) == 0.0

    head.eval()
    scores, boxes, labels = head.get_bboxes(cls.detach(), reg.detach(), head.get_anchor(img, P2), P2, img)
    assert boxes.shape[0] == scores.shape[0] == labels.shape[0]
    if len(boxes):
        assert boxes.shape[1] == 11 and (boxes[:, 6] > 0).all()


# ------------------------------------------------------------------ detector
def det_cfg(pre_dir, variant):
    presets = dict(baseline=dict(use_ppsa=False, use_consistency=False, geo=False),
                   full=dict(use_ppsa=True, use_consistency=True, geo=True, teacher='ema'),
                   full_self=dict(use_ppsa=True, use_consistency=True, geo=True, teacher='self'),
                   ppsa=dict(use_ppsa=True, use_consistency=False, geo=False))
    p = presets[variant]
    return edict(name='MonoGeoDG', obj_types=['Car'], pretrained_backbone=False,
                 head=head_cfg(pre_dir, geo=p['geo'], score_thr=0.0),
                 dg=edict(use_ppsa=p['use_ppsa'], use_consistency=p['use_consistency'],
                          teacher=p.get('teacher', 'ema'), warmup_iters=0, tau=0.0,
                          ppsa=edict(p_mix=1.0, p_envelope=1.0)))


@pytest.mark.parametrize('variant', ['baseline', 'ppsa', 'full', 'full_self'])
def test_detector_train_and_test_forward(pre_dir, variant):
    torch.manual_seed(0)
    det = DETECTOR_DICT['MonoGeoDG'](det_cfg(pre_dir, variant))
    det.train()
    B = 2
    img = torch.randn(B, 3, H_IN, W_IN)
    P2 = torch.tensor(kitti_P2(), dtype=torch.float32)[None].repeat(B, 1, 1)
    ann = make_annotation(kitti_P2(), DET_OBJS).repeat(B, 1, 1)
    depth = torch.rand(B, H_IN // 4, W_IN // 4) * 50 + 2
    opt = torch.optim.SGD([p for p in det.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(2):                                        # two steps: anchor cache + EMA
        cls_loss, reg_loss, cons, ld = det([img, P2, ann, None, None, depth])
        loss = (cls_loss + reg_loss + cons).mean()
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert 'proposed_loss' in ld and 'depth_loss' in ld
    if variant.startswith('full'):
        assert float(cons.detach()) > 0 and 'cons_depth' in ld
    if variant == 'full':
        ema_p = dict(det.ema['core'].named_parameters())
        stu_p = dict(det.core.named_parameters())
        name = next(iter(stu_p))
        assert not torch.equal(ema_p[name], stu_p[name])      # EMA lags the student
        assert all(not p.requires_grad for p in det.ema.parameters())

    det.eval()
    with torch.no_grad():
        scores, boxes, labels = det([img[:1], P2[:1]])
    assert boxes.ndim == 2 and len(scores) == len(boxes) == len(labels)


def test_ema_update_rule(pre_dir):
    det = DETECTOR_DICT['MonoGeoDG'](det_cfg(pre_dir, 'full'))
    with torch.no_grad():
        for p in det.core.parameters():
            p.add_(1.0)
    before = [p.clone() for p in det.ema['core'].parameters()]
    det.global_step.fill_(0)
    det._ema_update()                      # m = min(0.999, 1/10) = 0.1 at step 0
    after = list(det.ema['core'].parameters())
    stud = list(det.core.parameters())
    assert torch.allclose(after[0], 0.1 * before[0] + 0.9 * stud[0], atol=1e-6)


# ------------------------------------------------------------------ corruptions / datasets
@pytest.mark.parametrize('name', sorted(C._BUILTIN))
def test_builtin_corruptions(name):
    rng = np.random.RandomState(0)
    img = (np.clip(np.cumsum(rng.randn(60, 90, 3), axis=1) / 20 + 0.5, 0, 1) * 255).astype(np.uint8)
    out = C.corrupt_image(img, name, 3, seed=7, backend='builtin')
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out, C.corrupt_image(img, name, 3, seed=7, backend='builtin'))
    assert np.abs(out.astype(int) - img.astype(int)).mean() > 0.5
    s1 = np.abs(C.corrupt_image(img, name, 1, seed=7, backend='builtin').astype(int) - img).mean()
    s5 = np.abs(C.corrupt_image(img, name, 5, seed=7, backend='builtin').astype(int) - img).mean()
    if name != 'saturate':  # ImageNet-C saturate desaturates at s1-2 and oversaturates at s3-5
        assert s5 >= s1 * 0.9, (name, s1, s5)


def test_corruption_protocol_helpers():
    assert len(C.CORRUPTIONS_13) == 13
    with pytest.raises(ValueError):
        C.check_disjoint_from_test(['fog', 'ppsa'])
    C.check_disjoint_from_test(['ppsa_amplitude_mix', 'ppsa_envelope', 'mirror'])
    assert C.corruption_seed('fog', 3, 10) == C.corruption_seed('fog', 3, 10)
    assert C.corruption_seed('fog', 3, 10) != C.corruption_seed('fog', 3, 11)


class _FakeKittiData:
    def __init__(self, img, path):
        self._img, self.origin2_path = img, path

    def read_data(self):
        return None, self._img.copy(), None, None


def test_corrupt_dataset_load_image_and_cache(tmp_path):
    ds = object.__new__(KittiMonoCorruptDataset)
    ds.data_path, ds.corruption, ds.severity, ds.backend, ds.base_seed = 'x', 'contrast', 4, 'builtin', 0
    ds.cache_dir = str(tmp_path)
    img = (np.random.RandomState(0).rand(40, 60, 3) * 255).astype(np.uint8)
    kd = _FakeKittiData(img, '/a/origin_2/000123.png')
    out = ds._load_image(kd, 0)
    assert out.shape == img.shape and not np.array_equal(out, img)
    cached = os.path.join(str(tmp_path), 'builtin', 'contrast', '4', '000123.png')
    assert os.path.isfile(cached)
    kd._img = np.zeros_like(img)                              # cache must be used now
    assert np.array_equal(ds._load_image(kd, 0), out)


def test_virtual_camera_matrix_matches_image_warp():
    P2 = kitti_P2(scale=1.0, crop_top=0.0)
    for k in (0.7, 1.3):
        A, P2n = virtual_camera_matrix(P2, k)
        X = np.array([3.0, 1.2, 25.0, 1.0])
        uv = P2 @ X
        uv = uv[:2] / uv[2]
        uvn = P2n @ X
        uvn = uvn[:2] / uvn[2]
        assert np.allclose(A @ np.array([uv[0], uv[1], 1.0]), uvn, atol=1e-6)
        assert np.isclose(P2n[1, 1], k * P2[1, 1]) and np.isclose(P2n[2, 3], P2[2, 3])


# ------------------------------------------------------------------ evaluation helpers
SAMPLE = """Car AP(Average Precision)@0.70, 0.70, 0.70:
bbox AP:90.10, 80.20, 70.30
bev  AP:30.00, 22.50, 19.00
3d   AP:25.00, 18.25, 15.00
aos  AP:89.00, 79.00, 69.00
Car AP(Average Precision)@0.70, 0.50, 0.50:
bbox AP:95.00, 85.00, 75.00
bev  AP:60.00, 45.00, 40.00
3d   AP:55.00, 41.00, 36.00
aos  AP:94.00, 84.00, 74.00
"""


def test_result_parser():
    r = parse_kitti_result(SAMPLE)
    assert r['Car@0.70']['3d']['moderate'] == 18.25
    assert r['Car@0.50']['bev']['easy'] == 60.0
    assert car_3d_moderate(SAMPLE) == 18.25


def test_robustness_summary_and_focal_labels():
    rows = [R.row_from_metrics('clean', 'clean', '', 1.0, '', 10, parse_kitti_result(SAMPLE))]
    base = list(rows)
    for c in C.CORRUPTIONS_13:
        for s in range(1, 6):
            rows.append(dict(tag=f'{c}_s{s}', corruption=c, severity=s, car3d_m=str(10.0 - s)))
            base.append(dict(tag=f'{c}_s{s}', corruption=c, severity=s, car3d_m=str(8.0 - s)))
    sm = R.summarize(rows, C.CORRUPTIONS_13, baseline_rows=base, groups=C.CORRUPTION_GROUPS)
    assert abs(sm['mAP_c'] - 7.0) < 1e-9 and abs(sm['RR'] - 7.0 / 18.25) < 1e-9
    assert sm['mCE'] < 1.0 and len(sm['complete']) == 13
    assert R.format_summary(sm)

    P2 = kitti_P2(scale=1.0, crop_top=0.0)
    lines = ['Car 0.00 0 -1.5 0.0 150.0 60.0 200.0 1.5 1.6 3.9 -20.0 1.7 15.0 -1.6',
             'Car 0.00 0 -1.5 580.0 160.0 640.0 200.0 1.5 1.6 3.9 0.0 1.7 30.0 -1.6']
    out = R.filter_labels_for_focal(lines, P2, 1.5, (375, 1242))
    assert out[0].startswith('DontCare') and out[1].startswith('Car')
    assert R.filter_labels_for_focal(lines, P2, 0.8, (375, 1242)) == lines


def test_diagnose_oracle_geometry(tmp_path):
    import diagnose_errors as D
    P2 = kitti_P2(scale=1.0, crop_top=0.0)
    xyz = np.array([2.0, 1.6, 20.0])
    moved = D.move_along_ray(xyz, 1.5, 30.0, P2)
    c0 = P2 @ np.array([xyz[0], xyz[1] - 0.75, xyz[2], 1])
    c1 = P2 @ np.array([moved[0], moved[1] - 0.75, moved[2], 1])
    assert np.allclose(c0[:2] / c0[2], c1[:2] / c1[2]) and moved[2] == 30.0

    lab, pred, cal = (tmp_path / d for d in ('lab', 'pred', 'cal'))
    for d in (lab, pred, cal):
        d.mkdir()
    (lab / '000001.txt').write_text('Car 0.00 0 -1.5 500.0 150.0 600.0 230.0 1.5 1.6 3.9 1.0 1.7 15.0 -1.6\n')
    (pred / '000001.txt').write_text('Car -1 -1 -1.5 502.0 151.0 601.0 229.0 1.4 1.6 4.0 1.2 1.7 18.0 -1.5 0.9\n')
    (cal / '000001.txt').write_text('P2: ' + ' '.join(f'{v:.6e}' for v in P2.reshape(-1)) + '\n')
    res = D.analyse(str(pred), str(lab), [1])
    assert res['num_matched'] == 1 and abs(res['depth_abs_median'] - 3.0) < 1e-6
    dirs = D.write_oracles(str(pred), str(lab), str(cal), [1], str(tmp_path / 'or'))
    oz = D.read_label_file(os.path.join(dirs['oracle_z'], '000001.txt'))[0]
    oa = D.read_label_file(os.path.join(dirs['oracle_all'], '000001.txt'))[0]
    assert abs(oz['xyz'][2] - 15.0) < 1e-6 and np.allclose(oa['hwl'], [1.5, 1.6, 3.9])
    assert abs(oa['ry'] - (-1.6)) < 1e-9
