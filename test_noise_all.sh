#!/bin/bash
# usage: bash test_noise_all.sh <gpu> <epoch|best|latest> [split_to_test=validation] [config=config/config.py]
# (기존: --weather 인자를 넘겼지만 scripts/eval.py에는 weather 인자가 없어 fire가 실패했고,
#  data_mode를 origin으로 주면 9번 모두 clean 데이터로 평가됐음 -> data_mode=noise 고정)
device=$1
epoch=$2
split_to_test=${3:-validation}
config=${4:-config/config.py}

log_dir=logs/test/noise
mkdir -p "$log_dir"
tag=$(basename "$config" .py)_ep${epoch}
for noise_type in blur/motion_L2 blur/defocus_L2 \
                  compression/jpeg_q10 compression/jpeg_q30 compression/jpeg_q50 compression/jpeg_q70 \
                  basic_noise/gaussian_L3 basic_noise/saltpepper_L3 basic_noise/uniform_L3; do
    name=$(echo "$noise_type" | tr '/' '_')
    CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config="$config" --epoch="$epoch" --data_mode=noise --noise_type="$noise_type" --split_to_test="$split_to_test" 2>&1 | tee "$log_dir/${tag}_${name}.txt"
done
