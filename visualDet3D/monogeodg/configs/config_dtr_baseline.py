"""Source-only baseline (VARIANT='baseline' of config_geodg.py; keep the two files in sync).

VARIANT selects the ablation (all variants share the network, data and schedule):
    'baseline'  correctly wired MonoDTR-style source-only model (no PPSA, no GeoDepth, no GCD)
    'geo'       + GeoDepth head                     (no augmentation)
    'ppsa'      + PPSA, supervised on clean and PPSA views, no consistency
    'ppsa_geo'  + PPSA + GeoDepth
    'full'      + PPSA + GeoDepth + GCD (EMA teacher)       <- MonoGeoDG
    'full_self' like 'full' but the teacher is the student's own clean pass (stop-grad)

configs/config_dtr_baseline.py is this file with VARIANT = 'baseline'.
Run everything through the wrappers in visualDet3D/monogeodg/scripts (they register the
MonoGeoDG components), from the repository root.

Settings follow the official MonoWAD/MonoDTR config (Car only, batch 4, RandomMirror,
120 epochs) instead of the old MonoSDG config (3 classes, batch 1, no mirror, 180
epochs), so that the comparison with the published baseline is fair.
Note: with PPSA and sup_on_clean=True the effective batch is 2 x batch_size.  If the GPU
runs out of memory, lower data.batch_size to 2 and keep it identical across variants.
"""
import os

import numpy as np
from easydict import EasyDict as edict

VARIANT = 'baseline'

_PRESETS = {
    'baseline':  dict(use_ppsa=False, use_consistency=False, geo=False),
    'geo':       dict(use_ppsa=False, use_consistency=False, geo=True),
    'ppsa':      dict(use_ppsa=True,  use_consistency=False, geo=False),
    'ppsa_geo':  dict(use_ppsa=True,  use_consistency=False, geo=True),
    'full':      dict(use_ppsa=True,  use_consistency=True,  geo=True, teacher='ema'),
    'full_self': dict(use_ppsa=True,  use_consistency=True,  geo=True, teacher='self'),
}
_P = _PRESETS[VARIANT]

cfg = edict()
cfg.obj_types = ['Car']

## trainer
cfg.trainer = edict(
    gpu=0,
    max_epochs=120,
    disp_iter=100,
    save_iter=10,
    test_iter=10,
    training_func="train_mono_detection",
    test_func="test_mono_detection",
    evaluate_func="evaluate_kitti_obj_geodg",   # registered by visualDet3D.monogeodg
    random_seed=44,
)

## path
path = edict()
path.data_path = "./data/KITTI/object/training"
path.test_path = "./data/KITTI/object/testing"
path.label_path = "./data/KITTI/object/training/label_2"
path.visualDet3D_path = "./visualDet3D"
# preprocessed data (imdb, anchor priors, depth GT) depends only on obj_types and the split,
# so every variant shares it: run imdb_precompute_3d.py / depth_gt_compute.py once.
path.preprocessed_path = "./workdirs/MonoGeoDG_data/output"
path.project_path = os.path.join("./workdirs", "MonoGeoDG_" + VARIANT)
path.log_path = os.path.join(path.project_path, "log")
path.checkpoint_path = os.path.join(path.project_path, "checkpoint")
path.result_path = os.path.join(path.project_path, "results")   # per-variant eval output
path.resume_checkpoint = os.path.join(path.checkpoint_path, 'MonoGeoDG_latest.pth')
path.train_imdb_path = os.path.join(path.preprocessed_path, "training")
path.val_imdb_path = os.path.join(path.preprocessed_path, "validation")
for _d in (path.project_path, path.log_path, path.checkpoint_path, path.result_path,
           path.train_imdb_path, path.val_imdb_path):
    os.makedirs(_d, exist_ok=True)
cfg.path = path

## optimizer / scheduler (official MonoWAD values)
cfg.optimizer = edict(
    type_name='adam',
    keywords=edict(lr=1e-4, weight_decay=0),
    clipped_gradient_norm=0.1,
)
cfg.scheduler = edict(
    type_name='CosineAnnealingLR',
    keywords=edict(T_max=cfg.trainer.max_epochs, eta_min=5e-6),
)

## data
data = edict(
    batch_size=4,
    num_workers=4,
    rgb_shape=(288, 1280, 3),
    train_dataset="KittiMonoDataset",
    val_dataset="KittiMonoDataset",
    test_dataset="KittiMonoTestDataset",
    train_split_file=os.path.join(cfg.path.visualDet3D_path, 'data', 'kitti', 'chen_split', 'train.txt'),
    val_split_file=os.path.join(cfg.path.visualDet3D_path, 'data', 'kitti', 'chen_split', 'val.txt'),
)
data.augmentation = edict(
    rgb_mean=np.array([0.485, 0.456, 0.406]),
    rgb_std=np.array([0.229, 0.224, 0.225]),
    cropSize=(data.rgb_shape[0], data.rgb_shape[1]),
    crop_top=100,
)
# Standard photometric distortion is kept for every variant (it is part of the published
# baseline).  It overlaps with the brightness / contrast / saturate test corruptions, so
# scripts/eval_corruptions.py also reports the mean over the other corruptions.
data.train_augmentation = [
    edict(type_name='ConvertToFloat'),
    edict(type_name='PhotometricDistort', keywords=edict(distort_prob=1.0, contrast_lower=0.5, contrast_upper=1.5,
                                                         saturation_lower=0.5, saturation_upper=1.5,
                                                         hue_delta=18.0, brightness_delta=32)),
    edict(type_name='CropTop', keywords=edict(crop_top_index=data.augmentation.crop_top)),
    edict(type_name='Resize', keywords=edict(size=data.augmentation.cropSize)),
    edict(type_name='RandomMirror', keywords=edict(mirror_prob=0.5)),
    edict(type_name='Normalize', keywords=edict(mean=data.augmentation.rgb_mean, stds=data.augmentation.rgb_std)),
]
data.test_augmentation = [
    edict(type_name='ConvertToFloat'),
    edict(type_name='CropTop', keywords=edict(crop_top_index=data.augmentation.crop_top)),
    edict(type_name='Resize', keywords=edict(size=data.augmentation.cropSize)),
    edict(type_name='Normalize', keywords=edict(mean=data.augmentation.rgb_mean, stds=data.augmentation.rgb_std)),
]
cfg.data = data

## detector
detector = edict()
detector.name = 'MonoGeoDG'
detector.obj_types = cfg.obj_types
detector.pretrained_backbone = True

head_loss = edict(
    fg_iou_threshold=0.5,
    bg_iou_threshold=0.4,
    L1_regression_alpha=5 ** 2,
    focal_loss_gamma=2.0,
    balance_weight=[20.0],
    regression_weight=[1, 1, 1, 1, 1, 1, 12, 1, 1, 0.5, 0.5, 0.5, 1],
)
head_test = edict(
    score_thr=0.75,
    cls_agnostic=False,
    nms_iou_thr=0.4,
    post_optimization=False,
)
anchors = edict(
    obj_types=cfg.obj_types,
    pyramid_levels=[3],
    strides=[2 ** 3],
    sizes=[24],
    ratios=np.array([0.5, 1, 2.0]),
    scales=np.array([2 ** (i / 4.0) for i in range(16)]),
)
head_layer = edict(
    num_features_in=256,
    num_cls_output=len(cfg.obj_types) + 1,
    num_reg_output=12,          # the GeoDepth head appends its 3 channels itself
    cls_feature_size=256,
    reg_feature_size=256,
)
detector.head = edict(
    num_regression_loss_terms=13,
    preprocessed_path=path.preprocessed_path,
    num_classes=len(cfg.obj_types),
    anchors_cfg=anchors,
    layer_cfg=head_layer,
    loss_cfg=head_loss,
    test_cfg=head_test,
    geo_cfg=edict(
        enable=_P['geo'],
        w_kp=1.0,               # keypoint-height regression
        w_nll=0.5,              # Laplace NLL of both log-depths (learns the fusion weights)
        w_fuse=1.0,             # L1 on the fused log-depth
        depth_mode='fused' if _P['geo'] else 'direct',   # fused | direct | geo
        score_depth_conf=False,
    ),
)
detector.dg = edict(
    use_ppsa=_P['use_ppsa'],
    use_consistency=_P['use_consistency'],
    teacher=_P.get('teacher', 'ema'),
    ema_momentum=0.999,
    test_with_ema=True,
    sup_on_clean=True,
    tau=0.5,
    w_cls=1.0, w_reg=1.0, w_z=1.0, w_depth_dist=1.0,
    depth_temperature=1.0,
    warmup_iters=2000,
    w_depth_sup=1.0,
    ppsa=edict(
        rgb_mean=data.augmentation.rgb_mean.tolist(),
        rgb_std=data.augmentation.rgb_std.tolist(),
        p_mix=0.5, mix_max=0.5,
        p_envelope=0.5, max_log_gain=0.7, num_basis=4,
        queue_size=8,
        use_mix=True, use_envelope=True,
    ),
)
detector.anchors = anchors
detector.loss = head_loss
cfg.detector = detector
