# MonoGeoDG: 깨끗한 KITTI만으로 학습하는 열화 강건 단안 3D 검출

> 상태: 코드와 CPU 단위 테스트까지 완료. **GPU 학습/평가는 아직 하지 않았다** (이 작업 환경에는 GPU와 KITTI 데이터가 없다).
> 아래의 "기대 효과"는 가설이며, 숫자는 직접 학습해서 확인해야 한다.

## 1. 문제 정의 (재정의)

### 1.1 기존 MonoSDG 설정의 문제
- "도메인"이 날씨(foggy KITTI), 영상 열화(JPEG, blur, noise), 카메라 파라미터에 한꺼번에 걸쳐 있었다. 실패 원인을 분리할 수 없고, 무엇이 SDG인지도 흐려진다.
- 출발점인 MonoWAD는 **clear/foggy 쌍 이미지**로 학습한다. 엄밀히는 single-domain이 아니다.
- 평가셋(`generate_noise_data/noise_KITTI/...`)은 자체 생성본이다. 다른 논문과 비교할 수 없다.

### 1.2 새 정의: Clean→Corruption Single-Domain Generalization
| 항목 | 정의 |
|---|---|
| 학습 | KITTI chen split train (3,712장)의 **깨끗한 이미지와 라벨만** 사용 |
| 금지 | 타깃 이미지, 쌍(paired) 날씨 이미지, 테스트 시 적응(TTA), 외부 생성모델 |
| 테스트 | KITTI val (3,769장) × KITTI-C 13 corruption × 5 severity |
| 13 corruption | noise(gaussian, shot, impulse), blur(defocus, glass, motion), weather(snow, frost, fog), digital(brightness, contrast, pixelate, saturate) |
| 주지표 | Car 3D AP\|R40 @IoU0.7, moderate |
| 요약지표 | AP_clean, mAP_c(13×5 평균), RR = mAP_c / AP_clean, mCE(기준 모델 대비), 그룹별·severity별 평균 |
| 규칙 | 학습 augmentation은 테스트 corruption 연산을 포함하지 않는다 (AugMix 원칙) |

학습 파이프라인의 표준 PhotometricDistort는 모든 베이스라인이 쓰므로 그대로 둔다. 하지만 brightness, contrast, saturate와 겹치므로 이 셋을 뺀 평균(`mAP_c_no_photometric`)도 함께 보고한다.

### 1.3 왜 이 타깃인가
1. **라벨이 보존되는 시프트다.** corruption은 기하를 바꾸지 않는다. 그래서 성능 하락은 "외관 → 깊이" 매핑의 붕괴 때문이라고 깔끔하게 귀속시킬 수 있다.
2. **노션의 MonoWAD 측정치가 이를 보여준다.** Car 3D AP는 Clear 21.08 → Gaussian 17.42 → Motion 12.28 → JPEG Q10 8.79 → Defocus 1.33이다. 개선 여지가 크다.
3. **공개 벤치마크가 있다.** KITTI-C(Dong et al., CVPR'23)를 MonoTTA(ECCV'24)와 DUO(ICCV'25)가 단안 3D에 쓴다. 다만 둘 다 TTA다. 학습 시점 방법으로는 DriveGEN/DriveFlow가 있지만, 사전학습 T2I 생성모델로 테스트와 같은 종류(눈 등)의 날씨를 합성해 학습한다. **외부 지식과 테스트 corruption 없이 clean만 쓰는 SDG** 설정은 비어 있다.
4. **데이터 부족 문제와 맞는다.** KITTI 하나만 쓴다. nuScenes 규모 문제(12/17 슬라이드)를 피한다.

### 1.4 카메라 시프트: 불변성이 아니라 등변성
초점거리가 바뀌면 같은 외관의 물체라도 정답 깊이가 바뀐다. 그래서 "도메인 불변 특징"으로는 풀 수 없고, 깊이가 초점거리를 따라 변해야 한다(equivariance). 이것은 주 문제가 아니라 보조 평가로 둔다(`--focal_scales`). 기하 깊이 분기가 이 성질을 갖는다(아래 2.2).

## 2. 방법

모든 구성요소는 `configs/config_geodg.py`의 `VARIANT`로 켜고 끌 수 있다. (경로는 `visualDet3D/monogeodg/` 기준)

### 2.0 올바르게 연결된 베이스라인
기존 `MonoSDG.py`는 DTR 출력을 계산만 하고 버린 뒤 `F_di`(EDIR 출력)를 head에 넣었다. `MonoDTRCore`는 DLA102 → DLAUp → DFE → DPE → DTR 순서를 거쳐 **DTR 출력을 head로** 보낸다. 모든 DG 요소를 끄면(`VARIANT='baseline'`) MonoDTR 계열의 source-only 모델이 된다. 이 모델의 clean AP가 공개 베이스라인 수준으로 재현되는지부터 확인해야 한다.

### 2.1 PPSA: Phase-Preserving Spectral Augmentation (`models/spectral_aug.py`)
- Fourier 위상은 구조(위치)를, 진폭은 스타일을 담는다. 진폭만 바꾸므로 2D 박스, 투영 중심, 깊이, 크기, 각도 라벨이 모두 그대로 유효하다.
- (a) FACT식 진폭 혼합: 배치 내 다른 이미지나 큐의 진폭과 섞는다. batch 1에서도 동작한다.
- (b) 무작위 방사형 log-진폭 envelope g(r): g(0)=0이라 평균 밝기는 유지된다.
- noise, blur 커널, JPEG, 날씨 렌더링은 구현하지 않는다. 다만 envelope가 고주파를 줄일 수 있으므로 `use_envelope=False` ablation을 반드시 보고한다.

### 2.2 GeoDepth head (`models/geo_head.py`)
- 직접 회귀 깊이 z_dir(앵커 prior 기반)에 더해 **기하 깊이** z_geo = f_y · H_3d / h_kp를 추가한다. h_kp는 3D 박스 중심 수직선분의 이미지 높이다.
- VisualDet3D 라벨의 깊이는 `z + P2[2,3]`(동차 깊이)다. 그래서 중심 수직선분에 대해 위 식이 **정확히** 성립한다(`tests/test_geodg.py::test_zgeo_is_exact...`). 추가 라벨이 필요 없다.
- 2D 박스 높이 h_2D를 쓰는 z ≈ fH/h_2D는 앞면 편향이 있다고 MonoPCA(NeurIPS'26)가 지적한다. h_kp는 투영 정의상 그 편향이 없다(MonoPCA의 정식화와의 관계는 논문을 읽고 확인할 것).
- 두 깊이는 log 공간 Laplace 불확실도(s_dir, s_geo)를 갖고 역분산 가중으로 융합된다. 외관 단서가 무너지면 기하 쪽으로 가중이 옮겨갈 수 있다.
- z_geo는 f_y에 대해 등변이다(테스트로 확인했다). z_dir은 그렇지 않다.
- 회귀 채널은 12개에서 15개로 늘어난다: d_kp, s_dir, s_geo.

### 2.3 GCD: Geometry-Consistency Distillation (`models/detector.py`)
- 교사(학생의 EMA, 또는 stop-grad한 학생)는 clean 이미지를 보고, 학생은 PPSA 이미지를 본다.
- PPSA가 라벨을 보존하므로 교사의 기하 출력은 그대로 학생의 목표가 된다:
  - 전 픽셀 깊이 분포 KL(라벨 없이 dense)
  - 교사가 확신하는 앵커(conf > τ)의 3D 회귀값과 융합 깊이
  - 클래스 점수
- 기존 코드처럼 특징을 "불변/특이"로 강제 분해하지 않는다. **바뀌면 안 되는 출력**에 불변성을 건다.

### 2.4 손실
| 항 | 위치 | 기본 가중 |
|---|---|---|
| focal cls + smooth-L1 reg(13항) | head, clean+PPSA 두 뷰 | config의 `regression_weight` |
| keypoint 높이 d_kp | head | `w_kp=1.0` |
| log-depth Laplace NLL(dir, geo) | head | `w_nll=0.5` |
| 융합 깊이 L1 | head | `w_fuse=1.0` |
| dense depth focal loss(LID 96 bins) | DFE | `w_depth_sup=1.0` |
| GCD: cls BCE, reg, log z_f, depth KL | 교사 대 학생 | 각 1.0, 2000 iter 선형 warm-up |

## 3. 기존 실패 원인과 대응
왼쪽 열은 **수정 전** 원본 MonoSDG 코드 기준이다. 원본 코드의 버그는 이후 제자리에서 고쳤다(3.1).

| 기존 문제(코드 근거) | MonoGeoDG에서 |
|---|---|
| DTR 출력 폐기, EDIR(Dropout 0.5×2, residual 없음) 출력이 head로 감 | DTR 출력이 head로 감 |
| 옛 `_cos_sim_mean`이 상수(≈0.69)여서 L_gc가 무의미 | 특징 분해 손실 없음 |
| `roi_align`에 spatial_scale이 없어 ROI 특징이 전부 0 | ROI 기반 손실 없음. 앵커 단위 일관성 사용 |
| 3클래스, batch 1, RandomMirror 없음, 180 epoch | Car, batch 4, RandomMirror, 120 epoch(공식 MonoWAD와 동일) |
| best 모델을 AOS(@0.5 블록)로 선택 | Car 3D AP R40 @0.7 moderate로 선택(`evaluation/evaluator.py`. 원본 `evaluators.py`도 같은 기준으로 수정함) |
| Single-DGOD 원 논문은 분해/증류 모듈을 테스트 경로에서 쓰지 않음(supplement) | 테스트 경로에는 core와 head만 있음(EMA 가중치) |

### 3.1 원본 MonoSDG 코드에 적용한 수정 (제자리 수정, 모듈·state_dict key는 그대로)
| 파일 | 수정 |
|---|---|
| `networks/detectors/MonoSDG.py`, `MonoSDG_grad.py`, `MonoSDG_multigrad.py` | head 입력을 F_di → DTR 출력 `feat`으로; 평가 시 bbox2d=None 순회 오류; 빈 프레임 box (0,)→(0,4); 매 forward 시각화 저장 off(`debug_visualize`); `cm.get_cmap` 제거 대응 |
| `MonoSDG3D.py`, `MonoSDG3D_multigrad.py` | reg_loss==0일 때 `depth_loss` 미정의 오류; depth_gt=None일 때 `bin_depths(None)` |
| `self_distill_monowad.py` | `roi_align`에 `spatial_scale`(W_feat/W_img=1/8) 추가; 박스 0개일 때 KLDiv NaN → L_cc=0 |
| `heads/detection_3d_head.py` | `cls_agnositc` 오타로 `cls_agnostic` 무시; class-aware NMS의 `unsqueeze()` 오류 → `batched_nms`; `_decode` mask를 box/label에도 적용; `.cuda()` 하드코딩 |
| `heads/anchors.py`, `heads/losses.py` | P2 캐시: shape 먼저 비교, 이미지 크기·filtering 변경 시 재계산; `device="cuda"`/`.cuda()` 하드코딩 |
| `pipelines/evaluators.py` | best 기준을 마지막 'AP:' 줄(@0.5 aos)에서 strict IoU 3D AP moderate로; `cfg.path.label_path` 우선; 결과 txt에 project/epoch 포함 |
| `scripts/train.py`, `scripts/eval.py` | metric None일 때 출력 오류, 끝난 run resume 경고; `strict=False` → 기본 strict + 불일치 key 출력, `--epoch`로 config에서 checkpoint 경로 유도 |
| `config/config.py`, `config_grad.py` | Car·batch 4·RandomMirror·120 epoch(공식 MonoWAD); checkpoint 폴더 `*_fix`로 분리(전처리 output은 기존 폴더 재사용); `config_grad`의 `extra_info` 연결 |
| `test.sh`, `test_noise_all.sh`, `train*.sh` | 하드코딩된 `workdirs/MonoWAD/...` 경로, 없는 `--weather` 인자, 로그 폴더 생성 |

## 4. 파일 구성
MonoGeoDG 코드는 모두 `visualDet3D/monogeodg/` 아래에 있고, 기존 `__init__.py`/등록 코드는 건드리지 않는다.
등록(DETECTOR_DICT / DATASET_DICT / PIPELINE_DICT)은 `import visualDet3D.monogeodg` 시점에 이 폴더 안에서 처리된다.
학습·평가는 `scripts/`의 wrapper가 먼저 등록한 뒤, 원본 `scripts/train.py`, `scripts/eval.py`, 전처리 스크립트를 그대로 실행한다.
```
visualDet3D/monogeodg/
  __init__.py                  import 시 등록
  models/
    detector.py                MonoGeoDG, MonoDTRCore            (DETECTOR_DICT)
    geo_head.py                GeoAnchorBasedDetection3DHead
    spectral_aug.py            PhasePreservingSpectralAug
  data/
    corruptions.py             KITTI-C 13종 + jpeg (imagecorruptions, 없으면 builtin 포팅)
    datasets.py                KittiMonoCorruptDataset / KittiMonoVirtualCamDataset /
                               KittiMonoImageDirDataset          (DATASET_DICT)
                               원본 KittiMonoDataset.__getitem__을 그대로 쓰고,
                               imdb 프레임을 감싸서 이미지·P2만 바꾼다
  evaluation/
    evaluator.py               evaluate_kitti_obj_geodg          (PIPELINE_DICT)
                               run별 result_path, Car 3D AP@0.7 moderate로 best 선택
    result_parser.py           평가 텍스트 파서
    robustness.py              mAP_c, RR, mCE, 초점 스윕용 라벨 필터
  configs/
    config_geodg.py            VARIANT: baseline | geo | ppsa | ppsa_geo | full | full_self
    config_dtr_baseline.py     위와 같고 VARIANT='baseline'
  scripts/
    train.py / eval.py         wrapper -> 원본 scripts/train.py / scripts/eval.py
    precompute.py              wrapper -> imdb_precompute_3d / depth_gt_compute / imdb_precompute_test
    eval_corruptions.py        robustness 벤치마크
    diagnose_errors.py         오차 분해 + oracle(z / dims / yaw) AP
  tests/test_geodg.py          CPU 테스트 28개
  docs/MonoGeoDG.md            이 문서
```

## 5. 실행 (모두 레포 루트에서)
```bash
# 0) 데이터: 이 레포는 이미지를 data/KITTI/object/training/origin_2/에서 읽는다(MonoWAD 관례)
ln -s image_2 data/KITTI/object/training/origin_2      # 필요하면

G=visualDet3D/monogeodg            # 편의를 위한 변수
# 1) 전처리 (모든 VARIANT가 workdirs/MonoGeoDG_data/output을 공유하므로 한 번만)
python $G/scripts/precompute.py imdb  --config=$G/configs/config_geodg.py
python $G/scripts/precompute.py depth --config=$G/configs/config_geodg.py

# 2) 학습 (VARIANT별로 config를 복사하거나 VARIANT 줄을 바꿔서)
python $G/scripts/train.py --config=$G/configs/config_dtr_baseline.py --experiment_name=baseline
python $G/scripts/train.py --config=$G/configs/config_geodg.py       --experiment_name=full

# 2-1) clean val 평가만 (원본 eval.py)
python $G/scripts/eval.py --config=$G/configs/config_geodg.py \
    --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth

# 3) robustness 평가 (빠른 확인: --max_images=200 --severities=3)
python $G/scripts/eval_corruptions.py --config=$G/configs/config_dtr_baseline.py \
    --checkpoint_path=workdirs/MonoGeoDG_baseline/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache --keep_preds=True
python $G/scripts/eval_corruptions.py --config=$G/configs/config_geodg.py \
    --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth \
    --cache_dir=workdirs/kitti_c_cache \
    --baseline_csv=workdirs/MonoGeoDG_baseline/robustness/results.csv
#    공개 KITTI-C 이미지를 쓸 때: --data_override=<root>  (<root>/<corruption>/<severity>/<frame>.png)

# 4) 카메라 시프트
python $G/scripts/eval_corruptions.py ... --corruptions=none --focal_scales=0.7,0.85,1.15,1.3

# 5) 오차 분해 (가설 검증: 열화 시 깊이가 병목인가)
python $G/scripts/diagnose_errors.py \
    --pred_dirs=workdirs/MonoGeoDG_baseline/robustness/preds/clean,workdirs/MonoGeoDG_baseline/robustness/preds/defocus_blur_s3 \
    --out_dir=workdirs/MonoGeoDG_baseline/diagnosis --evaluate=True

# 테스트 (CPU, DCN 확장 없이도 동작)
python -m pytest visualDet3D/monogeodg/tests -q
```

## 6. 실험 계획
1. **베이스라인 재현**: clean Car 3D AP R40 moderate가 MonoWAD 측정치(21.08)와 비슷한 수준인지 본다. 아니면 다른 실험 전에 원인부터 잡는다.
2. **진단**: 베이스라인으로 13×5를 돌리고 `diagnose_errors.py`를 실행한다. 2D recall은 유지되는데 oracle_z AP만 크게 회복되면 "깊이가 병목"이라는 가설이 맞다. 이 결과에 따라 GeoDepth의 우선순위를 정한다. (합성 검증: 2D가 완벽해도 깊이가 10% 틀리면 AP3D@0.7은 0이었고, oracle_z로 100이 됐다.)
3. **Ablation 표**: baseline / geo / ppsa / ppsa_geo / full / full_self, 그리고 full에서 envelope 끄기. 지표는 AP_clean, mAP_c, mAP_c_no_photometric, RR, 그룹별 평균.
4. **카메라 시프트**: k ∈ {0.7, 0.85, 1.15, 1.3}에서 baseline 대 geo를 비교한다. 예측: baseline은 깊이가 약 k배 편향되고, geo는 유지된다.
5. 튜닝 후보: `tau`, `w_depth_dist`, `max_log_gain`, `warmup_iters`, `w_nll`, `score_depth_conf`.
6. 비교 대상(논문화 시): MonoWAD(paired, 참고용), DriveFlow/DriveGEN(생성모델 증강), MonoTTA/DUO(TTA, 설정이 다름을 명시).

## 7. 한계와 주의
- 학습 결과는 없다. 모든 효과는 가설이다.
- `corruptions.py`는 개발용이다. builtin 포팅은 imagecorruptions와 결정적 연산이 ≤0.5 grey level, pixelate/jpeg는 완전히 일치한다(난수 기반은 분포만 같다). 논문 숫자는 공개 KITTI-C 이미지(`--data_override`)로 낸다.
- PPSA envelope와 blur는 둘 다 고주파를 감쇠할 수 있다. ablation으로 분리해야 한다.
- `sup_on_clean=True`면 실효 배치가 2배다. 메모리가 부족하면 모든 VARIANT에서 batch를 같이 줄인다.
- EMA 교사 때문에 파라미터 메모리가 2배(54.5M → 109M)다. 학습 파라미터는 54.5M 그대로다.
- baseline에도 GeoDepth의 3개 채널이 존재한다(손실 없음, 무시해도 되는 크기).
- 초점 스윕에서 k > 1이면 시야 밖 물체를 DontCare로 바꿔 평가한다. k < 1이면 경계를 검은색으로 채우는데, 이것 자체가 약간의 외관 변화다.
- CPU 테스트는 DCN을 일반 conv로 대체하고, KITTI 평가기를 numba CUDA 시뮬레이터로 돌린다.

## 참고
- KITTI-C: Dong et al., CVPR 2023, [arXiv:2303.11040](https://arxiv.org/abs/2303.11040)
- MonoTTA: ECCV 2024, [arXiv:2405.19682](https://arxiv.org/abs/2405.19682)
- DUO: ICCV 2025, [arXiv:2508.20488](https://arxiv.org/abs/2508.20488)
- DriveFlow: AAAI 2026, [arXiv:2511.18713](https://arxiv.org/abs/2511.18713)
- MonoWAD: ECCV 2024, [arXiv:2407.16448](https://arxiv.org/abs/2407.16448)
- MonoPCA (geometric depth의 앞면 편향): NeurIPS 2026, [arXiv:2611.11607](https://arxiv.org/abs/2611.11607)
- Single-DGOD: Wu & Deng, CVPR 2022, [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Wu_Single-Domain_Generalized_Object_Detection_in_Urban_Scene_via_Cyclic-Disentangled_Self-Distillation_CVPR_2022_paper.html), [supplement](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Wu_Single-Domain_Generalized_Object_CVPR_2022_supplemental.pdf)
- FACT: Xu et al., CVPR 2021, [arXiv:2105.11120](https://arxiv.org/abs/2105.11120)
- AugMix: [arXiv:1912.02781](https://arxiv.org/abs/1912.02781) / ImageNet-C: [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- MonoDTR: [arXiv:2203.10981](https://arxiv.org/abs/2203.10981) / Mean Teacher: [arXiv:1703.01780](https://arxiv.org/abs/1703.01780)
- Lian et al., geometric consistency, CVPR 2022: [CVF](https://openaccess.thecvf.com/content/CVPR2022/papers/Lian_Exploring_Geometric_Consistency_for_Monocular_3D_Object_Detection_CVPR_2022_paper.pdf)
