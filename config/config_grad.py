from easydict import EasyDict as edict
import os 
import numpy as np

cfg = edict()
# [fix] baseline(MonoWAD 공식 config)과 같은 프로토콜: Car 단일 클래스, batch 4, RandomMirror, 120 epoch
#       (기존: 3 클래스, batch 1, mirror 없음, 180 epoch -> baseline 수치와 직접 비교 불가)
cfg.obj_types = ['Car']
# cfg.obj_types = ['Car', 'Pedestrian', 'Cyclist']

## trainer
trainer = edict(
    gpu = 0,
    max_epochs = 120,
    disp_iter = 100,
    save_iter = 5,
    test_iter = 5,
    training_func = "train_mono_detection",
    test_func = "test_mono_detection",
    evaluate_func = "evaluate_kitti_obj",
    random_seed = 44,
)
cfg.trainer = trainer

## path
path = edict()
# path.data_path = "./generate_noise_data/noise_KITTI/compression/jpeg_q10" 
path.data_path = "./data/KITTI/object/training" 
path.test_path = "./data/KITTI/object/testing" 
path.visualDet3D_path = "./visualDet3D"
path.project_path = "./workdirs"
if not os.path.isdir(path.project_path):
    os.mkdir(path.project_path)
# [fix] 수정된 코드/프로토콜의 checkpoint·log는 별도 폴더에 저장
#       (기존 폴더의 *_latest.pth가 자동 resume되어 이전 run을 이어받는 것을 방지; 기존 결과는 보존)
path.project_path = os.path.join(path.project_path, 'MonoSDG_multigrad_fix')
if not os.path.isdir(path.project_path):
    os.mkdir(path.project_path)
path.log_path = os.path.join(path.project_path, "log")
if not os.path.isdir(path.log_path):
    os.mkdir(path.log_path)
path.checkpoint_path = os.path.join(path.project_path, "checkpoint")
if not os.path.isdir(path.checkpoint_path):
    os.mkdir(path.checkpoint_path)
path.resume_checkpoint=os.path.join(path.checkpoint_path, 'MonoSDG3D_multigrad_latest.pth')
# 전처리 결과(imdb / anchor prior / depth GT)는 데이터·split·클래스별로만 정해지므로 기존 폴더를 그대로 재사용
# (anchor prior는 클래스별 파일 anchor_mean_Car.npy 등이라 3클래스로 만든 것도 Car 설정에서 그대로 쓸 수 있음)
path.preprocessed_path = os.path.join("./workdirs", 'MonoSDG_multigrad', "output")
os.makedirs(path.preprocessed_path, exist_ok=True)
path.train_imdb_path = os.path.join(path.preprocessed_path, "training")
if not os.path.isdir(path.train_imdb_path):
    os.mkdir(path.train_imdb_path)
path.val_imdb_path = os.path.join(path.preprocessed_path, "validation")
if not os.path.isdir(path.val_imdb_path):
    os.mkdir(path.val_imdb_path)
cfg.path = path

## optimizer
optimizer = edict(
    type_name = 'adam',
    keywords = edict(
        lr        = 1e-4,
        weight_decay = 0,
    ),
    clipped_gradient_norm = 0.1
)
cfg.optimizer = optimizer

## scheduler
scheduler = edict(
    type_name = 'CosineAnnealingLR',
    keywords = edict(
        T_max     = cfg.trainer.max_epochs,
        eta_min   = 5e-6,
    )
)
cfg.scheduler = scheduler

## data
data = edict(
    batch_size = 4,
    num_workers = 2,
    rgb_shape = (288, 1280, 3),
    train_dataset = "KittiMonoDataset",
    val_dataset   = "KittiMonoDataset",
    test_dataset  = "KittiMonoTestDataset",
    train_split_file = os.path.join(cfg.path.visualDet3D_path, 'data', 'kitti', 'chen_split', 'train.txt'),
    val_split_file   = os.path.join(cfg.path.visualDet3D_path, 'data', 'kitti', 'chen_split', 'val.txt'),
)

data.augmentation = edict(
    rgb_mean = np.array([0.485, 0.456, 0.406]),
    rgb_std  = np.array([0.229, 0.224, 0.225]),
    cropSize = (data.rgb_shape[0], data.rgb_shape[1]),
    crop_top = 100,
)
data.train_augmentation = [
    edict(type_name='ConvertToFloat'),
    edict(type_name='PhotometricDistort', keywords=edict(distort_prob=1.0, contrast_lower=0.5, contrast_upper=1.5, saturation_lower=0.5, saturation_upper=1.5, hue_delta=18.0, brightness_delta=32)),
    edict(type_name='CropTop', keywords=edict(crop_top_index=data.augmentation.crop_top)),
    edict(type_name='Resize', keywords=edict(size=data.augmentation.cropSize)),
    edict(type_name='RandomMirror', keywords=edict(mirror_prob=0.5)),
    edict(type_name='Normalize', keywords=edict(mean=data.augmentation.rgb_mean, stds=data.augmentation.rgb_std))
]
data.test_augmentation = [
    edict(type_name='ConvertToFloat'),
    edict(type_name='CropTop', keywords=edict(crop_top_index=data.augmentation.crop_top)),
    edict(type_name='Resize', keywords=edict(size=data.augmentation.cropSize)),
    edict(type_name='Normalize', keywords=edict(mean=data.augmentation.rgb_mean, stds=data.augmentation.rgb_std))
]
cfg.data = data

## networks
detector = edict()
detector.obj_types = cfg.obj_types
detector.name = 'MonoSDG3D_multigrad'
detector.mono_backbone = edict()

# ===== [★ 추가] DG 손실 가중치 =====
extra_info = edict(
    lambda_cd = 0.003,
    lambda_sd = 0.001,
    att_num_scales = 3,
    att_learnable_weights = False,
    att_use_mscp = False
)
detector.extra_info = extra_info  # [fix] 정의만 되고 detector에 연결되지 않아 항상 코드 기본값이 쓰였음
# detector.lambda_cd = 0.003   # (L_gc + L_ic): cyclic disentanglement weight
# detector.lambda_sd = 0.001   # (L_fc + L_cc): self-distillation weight
# ================================

head_loss = edict(
    fg_iou_threshold = 0.5,
    bg_iou_threshold = 0.4,
    L1_regression_alpha = 5 ** 2,
    focal_loss_gamma = 2.0,
    balance_weight   = [20.0],
    regression_weight = [1, 1, 1, 1, 1, 1, 12, 1, 1, 0.5, 0.5, 0.5, 1],
)
head_test = edict(
    score_thr=0.75,
    cls_agnostic = False,
    nms_iou_thr=0.4,
    post_optimization=False
)

anchors = edict(
    {
        'obj_types': cfg.obj_types,
        'pyramid_levels':[3],
        'strides': [2 ** 3],
        'sizes' : [24],
        'ratios': np.array([0.5, 1, 2.0]),
        'scales': np.array([2 ** (i / 4.0) for i in range(16)]),
    }
)
head_layer = edict(
    num_features_in=256,
    num_cls_output=len(cfg.obj_types)+1,
    num_reg_output=12,
    cls_feature_size=256,
    reg_feature_size=256,
)
detector.head = edict(
    num_regression_loss_terms=13,
    preprocessed_path=path.preprocessed_path,
    num_classes     = len(cfg.obj_types),
    anchors_cfg     = anchors,
    layer_cfg       = head_layer,
    loss_cfg        = head_loss,
    test_cfg        = head_test
)
detector.anchors = anchors
detector.loss = head_loss
cfg.detector = detector
