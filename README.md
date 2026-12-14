# MonoSDG: Single-Domain Generalized Monocular 3D Object Detection

이 레포에는 두 가지 모델이 있다.

| | 모델 | 아이디어 | config | 결과 폴더 |
|---|---|---|---|---|
| **A** | MonoSDG (원래 버전, 버그 수정판) | MonoWAD + Single-DGOD (cyclic disentangle + self-distillation) | `config/config.py`<br>`config/config_grad.py` (gradient attention) | `workdirs/MonoSDG_fix/`<br>`workdirs/MonoSDG_multigrad_fix/` |
| **B** | MonoGeoDG (새 아이디어) | 깨끗한 KITTI만으로 학습 → 처음 보는 열화(KITTI-C)에서 평가 | `visualDet3D/monogeodg/configs/config_geodg.py`<br>`.../config_dtr_baseline.py` (비교 기준) | `workdirs/MonoGeoDG_<VARIANT>/` |

- 더 자세한 실행 옵션: [RUN_GUIDE.md](RUN_GUIDE.md)
- MonoGeoDG 방법 설명과 원래 코드에서 고친 내용: [visualDet3D/monogeodg/docs/MonoGeoDG.md](visualDet3D/monogeodg/docs/MonoGeoDG.md)

---

## 모델 구조

### A. MonoSDG (MonoWAD + Single-DGOD)

```
input clear image
   ↓
backbone (DLA102)
   ↓
DLAUp
   ↓
CyclicDisentanglement (EDIR + EDSR) ──→ L_gc, L_ic
   ↓ F_di
Self-Distillation (T1/T2/T3 + Φ1/Φ2/Φ3) ──→ L_fc, L_cc
   ↓
depth feature encoder (DFE) ──→ L_depth
   ↓
3D transformer (DTR)
   ↓
3D detection head ──→ L_cls, L_reg

# loss : L_cls + L_reg + L_depth + λ_cd (L_gc + L_ic) + λ_sd (L_fc + L_cc)
```

### B. MonoGeoDG (Clean → Corruption SDG)

```
input clean image (KITTI only, 열화 이미지는 학습에 사용 안 함)
   │
   ├──────────────────────────────┐
   ↓                              ↓
clean view                    PPSA (Phase-Preserving Spectral Augmentation)
   │                              : Fourier 진폭(스타일)만 바꾸고 위상(구조)은 유지
   │                              → 2D/3D 라벨 그대로 사용
   ↓                              ↓
[Teacher: EMA of Student]     [Student]
backbone (DLA102)             backbone (DLA102)
   ↓                              ↓
DLAUp                         DLAUp
   ↓                              ↓
DFE (depth bins)              DFE (depth bins) ──→ L_depth
   ↓                              ↓
DTR                           DTR (depth-aware transformer)
   ↓                              ↓
GeoDepth head                 GeoDepth head ──→ L_cls, L_reg, L_kp, L_nll, L_fuse
   │                              ├ z_dir   : anchor 기반 직접 회귀 깊이
   │                              ├ z_geo   : f_y · H / h_kp (기하 깊이)
   │                              └ z_fused : 불확실도 가중 융합
   │                              │
   └──────────→ GCD ←─────────────┘
       (Geometry-Consistency Distillation)
       cls, 3D reg, log z_fused, depth KL ──→ L_GCD

# loss : L_cls + L_reg (clean + PPSA) + L_kp + L_nll + L_fuse + L_depth + L_GCD
# test : clean / 열화 이미지 → backbone → DLAUp → DFE → DTR → GeoDepth head (EMA 가중치)
```

- **PPSA**: 진폭만 바꾸므로 박스, 깊이, 크기, 각도 라벨이 그대로 유효하다. 테스트할 열화(노이즈, 블러, JPEG, 날씨)는 학습에 쓰지 않는다.
- **GeoDepth head**: 외관 단서가 무너져도 남는 기하 단서(물체 실제 높이 H와 이미지 높이 h_kp)로 깊이를 한 번 더 추정한다. 초점거리 f_y가 바뀌어도 맞게 변한다(등변).
- **GCD**: 특징을 불변/특이로 억지로 나누지 않고, 바뀌면 안 되는 출력(클래스, 3D 박스, 깊이)이 clean과 PPSA에서 같도록 맞춘다.
- `VARIANT`로 구성 요소를 켜고 끈다: `baseline`(MonoDTR 구조만), `geo`, `ppsa`, `ppsa_geo`, `full`(전부), `full_self`(교사 = 학생 자신).

---

## 1. 환경 세팅 (A, B 공통)

```bash
# cuda 11.8
conda create -n monowad python=3.10
conda activate monowad

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
pip install -r requirements.txt
pip install imagecorruptions scipy pytest   # B의 열화 평가 / 테스트용

./make.sh   # DCN, iou3d CUDA 확장 빌드
```

## 2. 데이터 (A, B 공통)

KITTI 3D object detection에서 left color images, calib, label_2, velodyne을 받는다.

```
data/KITTI/object/
└── training/
    ├── calib/
    ├── image_2/
    ├── origin_2 -> image_2     # 이 레포는 origin_2 폴더에서 이미지를 읽는다
    ├── label_2/
    └── velodyne/               # depth GT 계산용
```

```bash
ln -s image_2 data/KITTI/object/training/origin_2
```

train/val split(Chen split, 3712 / 3769)은 `visualDet3D/data/kitti/chen_split/`에 들어 있다.

---

## 3. A. MonoSDG 실행 (원래 버전)

### 3.1 전처리

```bash
./launchers/det_precompute.sh config/config.py train          # imdb + anchor prior
python scripts/depth_gt_compute.py --config=config/config.py  # LiDAR depth GT
```

gradient attention 버전은 같은 두 줄을 `config/config_grad.py`로 실행한다.

### 3.2 학습

```bash
bash train.sh 0 exp1             # <gpu> <experiment_name>, config/config.py
bash train_multigrad.sh 0 exp1   # config/config_grad.py
```

- 설정: Car, batch 4, RandomMirror, 120 epoch (공식 MonoWAD 프로토콜)
- checkpoint: `workdirs/MonoSDG_fix/checkpoint/MonoSDG3D_{best,latest,4,9,...,119}.pth`
- best 기준: Car 3D AP R40 @IoU 0.7, moderate

### 3.3 평가

```bash
bash test.sh 0 best              # <gpu> <epoch|best|latest> [split=validation] [data_mode] [noise_type] [config]
bash test.sh 0 best validation origin "" config/config_grad.py
```

---

## 4. B. MonoGeoDG 실행 (새 아이디어)

모든 명령은 레포 루트에서 실행한다.

```bash
G=visualDet3D/monogeodg
```

### 4.1 전처리 (모든 VARIANT 공유, 한 번만)

```bash
python $G/scripts/precompute.py imdb  --config=$G/configs/config_geodg.py
python $G/scripts/precompute.py depth --config=$G/configs/config_geodg.py
```

### 4.2 학습

```bash
# 비교 기준 (MonoDTR 구조)
python $G/scripts/train.py --config=$G/configs/config_dtr_baseline.py --experiment_name=baseline
# MonoGeoDG (PPSA + GeoDepth + GCD)
python $G/scripts/train.py --config=$G/configs/config_geodg.py --experiment_name=full
```

다른 VARIANT는 config를 복사해 `VARIANT` 줄만 바꾼다.

```bash
sed "s/^VARIANT = 'full'/VARIANT = 'ppsa'/" $G/configs/config_geodg.py > $G/configs/config_ppsa.py
```

### 4.3 평가

```bash
# clean val
python $G/scripts/eval.py --config=$G/configs/config_geodg.py --epoch=best

# KITTI-C: 13종 열화 x 5 강도 (baseline 먼저)
python $G/scripts/eval_corruptions.py --config=$G/configs/config_dtr_baseline.py \
    --checkpoint_path=workdirs/MonoGeoDG_baseline/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache
python $G/scripts/eval_corruptions.py --config=$G/configs/config_geodg.py \
    --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache \
    --baseline_csv=workdirs/MonoGeoDG_baseline/robustness/results.csv
```

- 결과: `workdirs/MonoGeoDG_<VARIANT>/robustness/results.csv`, `summary.json` (mAP_c, RR, mCE)
- 빠른 확인: `--max_images=200 --severities=3`
- 원래 버전(A)도 같은 기준으로 평가할 수 있다:
  ```bash
  python $G/scripts/eval_corruptions.py --config=config/config.py \
      --checkpoint_path=workdirs/MonoSDG_fix/checkpoint/MonoSDG3D_best.pth \
      --cache_dir=workdirs/kitti_c_cache
  ```

### 4.4 CPU 테스트

```bash
python -m pytest visualDet3D/monogeodg/tests -q
```

---

## 5. 시각화

```bash
python ./kitti_object_vis/kitti_object.py -d ./data/KITTI/object -p --split training/testing -r ./path/pred_result \
        --save_dir ./path/vis_output --show_image_with boxes
```
