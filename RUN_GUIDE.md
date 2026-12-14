# 실행 가이드

이 레포에는 두 가지를 실행할 수 있다.

| | 무엇 | config | 결과 폴더 |
|---|---|---|---|
| A | 버그를 고친 원본 MonoSDG (MonoWAD + Single-DGOD) | `config/config.py` (gradient attention 버전: `config/config_grad.py`) | `workdirs/MonoSDG_fix/`, `workdirs/MonoSDG_multigrad_fix/` |
| B | MonoGeoDG (새 방법, clean→corruption SDG) | `visualDet3D/monogeodg/configs/config_geodg.py`, `config_dtr_baseline.py` | `workdirs/MonoGeoDG_<VARIANT>/` |

모든 명령은 **레포 루트에서** 실행한다. 전처리·학습·평가는 CUDA GPU가 필요하다.

---

## 0. 환경 (A, B 공통)

```bash
conda create -n monosdg python=3.10 -y
conda activate monosdg

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
pip install -r requirements.txt
pip install imagecorruptions scipy pytest   # B의 열화 평가(snow/frost 생성)와 CPU 테스트용

./make.sh   # DCN, iou3d CUDA 확장 빌드
```

- 레포에 있는 `.so`는 Python 3.10용으로 미리 빌드된 것이다. torch/CUDA 버전이 다르면 `./make.sh`로 다시 빌드한다.
- `imagecorruptions`가 없어도 B는 동작한다. 13종 중 snow, frost만 만들 수 없다(나머지는 내장 포팅 사용).

## 1. 데이터 (A, B 공통)

[KITTI 3D object detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)에서
left color images, camera calibration, training labels, velodyne point clouds를 받는다.

```
data/KITTI/object/
├── training/
│   ├── calib/       000000.txt ...
│   ├── image_2/     000000.png ...
│   ├── origin_2 -> image_2      # 이 레포는 이미지를 origin_2 폴더에서 읽는다
│   ├── label_2/     000000.txt ...
│   └── velodyne/    000000.bin ...   # depth GT 계산에만 사용
└── testing/                          # KITTI 테스트 서버 제출할 때만
    ├── calib/
    ├── image_2/
    └── origin_2 -> image_2
```

```bash
ln -s image_2 data/KITTI/object/training/origin_2
ln -s image_2 data/KITTI/object/testing/origin_2    # testing을 쓸 때만
```

train/val split(Chen split, 3712 / 3769장)은 `visualDet3D/data/kitti/chen_split/`에 들어 있다.

---

## 2. A: 버그를 고친 원본 MonoSDG

### 2.1 전처리 (config마다 한 번)

```bash
# imdb + anchor prior  -> workdirs/MonoSDG/output/{training,validation}
./launchers/det_precompute.sh config/config.py train
# LiDAR depth GT       -> workdirs/MonoSDG/output/training/depth
python scripts/depth_gt_compute.py --config=config/config.py
```

gradient attention 버전은 같은 두 줄을 `config/config_grad.py`로 실행한다(`workdirs/MonoSDG_multigrad/output`).

### 2.2 학습

```bash
bash train.sh 0 exp1             # GPU 0, config/config.py      -> workdirs/MonoSDG_fix/
bash train_multigrad.sh 0 exp1   # GPU 0, config/config_grad.py -> workdirs/MonoSDG_multigrad_fix/
```

- 설정: Car, batch 4, RandomMirror, 120 epoch(공식 MonoWAD 프로토콜).
- checkpoint: `workdirs/MonoSDG_fix/checkpoint/MonoSDG3D_{latest,best,4,9,...,119}.pth`
  - 5 epoch마다 저장하고 val 평가를 한다.
  - `best`는 Car 3D AP R40 @IoU 0.7, moderate 기준이다.
- 로그: `logs/train/log_roi_3d_cls_exp1.txt`, TensorBoard는 `workdirs/MonoSDG_fix/log/`.
- 같은 명령을 다시 실행하면 `*_latest.pth`에서 이어서 학습한다. 처음부터 다시 하려면 latest 파일을 지우거나 옮긴다.
- GPU 메모리가 부족하면 config의 `data.batch_size = 4`를 2로 낮춘다.

### 2.3 평가

```bash
# clean val (Chen split)
bash test.sh 0 best
# gradient attention 버전
bash test.sh 0 best validation origin "" config/config_grad.py
# 특정 epoch / 직접 경로
python scripts/eval.py --config=config/config.py --epoch=119
python scripts/eval.py --config=config/config.py --checkpoint_path=<path.pth>
```

- `test.sh` 인자: `<gpu> <epoch|best|latest> [split=validation] [data_mode=origin|noise] [noise_type] [config]`
- 결과: `workdirs/eval_results/results_MonoSDG_fix_*.txt`, 로그는 `logs/test/<data_mode>/`.
- 기존 noise 평가는 `generate_noise_data/noise_KITTI/<종류>/<레벨>/000xxx.png`(jpeg 종류는 `.jpg`) 이미지가 미리 있어야 한다. 생성 스크립트는 레포에 없다.
  ```bash
  bash test_noise_all.sh 0 best                 # 9종 (motion/defocus blur, jpeg q10~70, gaussian/s&p/uniform)
  bash test.sh 0 best validation noise blur/defocus_L2
  ```
- MonoGeoDG와 같은 KITTI-C 기준으로 비교하려면 3.4를 본다.

---

## 3. B: MonoGeoDG

```bash
G=visualDet3D/monogeodg
```

### 3.1 전처리 (모든 VARIANT가 공유, 한 번만)

```bash
python $G/scripts/precompute.py imdb  --config=$G/configs/config_geodg.py   # -> workdirs/MonoGeoDG_data/output
python $G/scripts/precompute.py depth --config=$G/configs/config_geodg.py
```

이미 2.1을 했다면 다시 계산하지 않아도 된다. 클래스(Car), crop/resize, anchor 설정이 `config/config.py`와 같다. 이 경우 위 두 줄 대신 아래처럼 링크한다.

```bash
mkdir -p workdirs/MonoGeoDG_data
rmdir workdirs/MonoGeoDG_data/output 2>/dev/null   # config를 한 번 읽었으면 빈 폴더가 생겨 있음
ln -s ../MonoSDG/output workdirs/MonoGeoDG_data/output
```

MonoGeoDG는 평가 결과를 각 VARIANT 폴더의 `results/`에 쓰므로 링크해도 충돌하지 않는다.

### 3.2 학습

VARIANT는 6가지다.

| VARIANT | 구성 |
|---|---|
| `baseline` | MonoDTR 구조. 비교 기준이며 `config_dtr_baseline.py`가 이것이다 |
| `geo` | baseline + GeoDepth head |
| `ppsa` | baseline + PPSA 증강 |
| `ppsa_geo` | baseline + PPSA + GeoDepth |
| `full` | PPSA + GeoDepth + GCD(EMA 교사 증류). `config_geodg.py`의 기본값 |
| `full_self` | `full`과 같지만 교사가 EMA가 아니라 학생 자신의 clean pass(stop-grad) |

```bash
python $G/scripts/train.py --config=$G/configs/config_dtr_baseline.py --experiment_name=baseline  # -> workdirs/MonoGeoDG_baseline/
python $G/scripts/train.py --config=$G/configs/config_geodg.py       --experiment_name=full      # -> workdirs/MonoGeoDG_full/
```

다른 VARIANT는 config를 복사해서 `VARIANT` 줄만 바꾼다.

```bash
sed "s/^VARIANT = 'full'/VARIANT = 'ppsa'/" $G/configs/config_geodg.py > $G/configs/config_ppsa.py
python $G/scripts/train.py --config=$G/configs/config_ppsa.py --experiment_name=ppsa
```

- checkpoint: `workdirs/MonoGeoDG_<VARIANT>/checkpoint/MonoGeoDG_{latest,best,...}.pth`
- PPSA를 쓰는 VARIANT는 clean과 증강 이미지를 함께 넣으므로 실제 batch가 2배다. 메모리가 부족하면 모든 VARIANT의 `batch_size`를 똑같이 2로 낮춘다.

### 3.3 평가

```bash
# clean val
python $G/scripts/eval.py --config=$G/configs/config_geodg.py --epoch=best

# KITTI-C: 13종 x 5 강도 (먼저 baseline, 그다음 비교 대상)
python $G/scripts/eval_corruptions.py --config=$G/configs/config_dtr_baseline.py \
    --checkpoint_path=workdirs/MonoGeoDG_baseline/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache
python $G/scripts/eval_corruptions.py --config=$G/configs/config_geodg.py \
    --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache \
    --baseline_csv=workdirs/MonoGeoDG_baseline/robustness/results.csv
```

- 결과: `workdirs/MonoGeoDG_<VARIANT>/robustness/results.csv`(조건별 Car 3D/BEV/2D AP)와 `summary.json`.
  - `summary.json`에는 `mAP_c`, `mAP_c_no_photometric`(brightness/contrast/saturate 제외), `RR`, `mCE`(`--baseline_csv`를 줄 때)가 들어 있다.
  - 다시 실행하면 이미 끝난 조건은 건너뛴다(`--overwrite=True`로 재계산).
- 빠른 확인: `--max_images=200 --severities=3`
- 공개 KITTI-C 이미지 사용: `--data_override=<root>` (`<root>/<corruption>/<severity>/<frame>.png`)
- `--cache_dir`에 열화 이미지를 PNG로 저장해 두므로, 다른 모델을 평가할 때 같은 이미지를 재사용한다.

```bash
# 카메라 초점거리 변화(등변성)
python $G/scripts/eval_corruptions.py --config=$G/configs/config_geodg.py \
    --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth \
    --corruptions=none --focal_scales=0.7,0.85,1.15,1.3

# 오차 분해 (eval_corruptions를 --keep_preds=True로 돌린 뒤)
python $G/scripts/diagnose_errors.py \
    --pred_dirs=workdirs/MonoGeoDG_baseline/robustness/preds/clean,workdirs/MonoGeoDG_baseline/robustness/preds/defocus_blur_s3 \
    --out_dir=workdirs/MonoGeoDG_baseline/diagnosis --evaluate=True
```

### 3.4 수정판 MonoSDG(A)를 같은 KITTI-C 기준으로 평가

`eval_corruptions.py`는 config에 적힌 detector를 그대로 불러오므로 A의 config도 받는다.

```bash
python $G/scripts/eval_corruptions.py --config=config/config.py \
    --checkpoint_path=workdirs/MonoSDG_fix/checkpoint/MonoSDG3D_best.pth \
    --cache_dir=workdirs/kitti_c_cache \
    --baseline_csv=workdirs/MonoGeoDG_baseline/robustness/results.csv
# -> workdirs/MonoSDG_fix/robustness/
```

### 3.5 CPU 테스트 (GPU, DCN 빌드 없이)

```bash
python -m pytest visualDet3D/monogeodg/tests -q    # 28 passed
```

---

## 4. 주의

- 수정 전 checkpoint(`workdirs/MonoSDG/checkpoint/`, `workdirs/MonoSDG_multigrad/checkpoint/`)는 쓰지 않는다.
  - 3클래스 head라서 Car 설정과 shape이 맞지 않는다.
  - head 입력이 DTR 출력으로 바뀌었으므로 다시 학습해야 한다.
- 원본 코드에서 고친 내용은 `visualDet3D/monogeodg/docs/MonoGeoDG.md` 3.1절에 정리되어 있다. 방법 설명도 같은 문서에 있다.
- 두 모델의 기본 평가 지표는 같다: Car 3D AP R40, IoU 0.7, moderate.
