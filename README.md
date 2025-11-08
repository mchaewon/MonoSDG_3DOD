## MonoWAD + Single DGOD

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
./test.sh 0 latest training # or testing
```

### 4. visualization

```
python ./kitti_object_vis/kitti_object.py -d ./data/KITTI/object -p --split training/testing -r ./path/pred_result
        --save_dir ./path/vis_output --show_image_with boxes
```

