## MonoWAD + Single DGOD

> 데이터 세팅, 수정판 MonoSDG와 MonoGeoDG의 전처리·학습·평가 명령은 [RUN_GUIDE.md](RUN_GUIDE.md)를 본다.

```
input clear image
   ↓
backbone (DLA102)
   ↓
DLAUp
   ↓
CyclicDisentanglement (EDIR + EDSR)
   ↓
Self-Distillation (T1/T2/T3 + Φ1/Φ2/Φ3, L_fc + L_cc)
   ↓
depth feature encoder (DFE)
   ↓
3D transformer (DTR)
   ↓
3D detection head

# loss : L_cls + L_eg + L_depth  + (L_gc + L_ic + L_fc + L_cc)
```

### 1. 환경 세팅

```
#cuda 11.8
conda create -n monowad python=3.10
conda activate monowad

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

pip install -r requirements.txt

./make.sh
```

### 2. data preprocessing

```
./launchers/det_precompute.sh config/config.py train
python scripts/depth_gt_compute.py --config=config/config.py
```

### 3. Train / Validation

```
./train.sh 0 trainval
./test.sh 0 best   # <gpu> <epoch|best|latest> [split=validation] (자세한 인자: RUN_GUIDE.md)
```

### 4. visualization

```
python ./kitti_object_vis/kitti_object.py -d ./data/KITTI/object -p --split training/testing -r ./path/pred_result
        --save_dir ./path/vis_output --show_image_with boxes
```

