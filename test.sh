#!/bin/bash
# usage: bash test.sh <gpu> <epoch|best|latest> [split_to_test=validation] [data_mode=origin|noise] [noise_type] [config=config/config.py]
# checkpoint = {config의 path.checkpoint_path}/{detector.name}_{epoch}.pth  (scripts/eval.py가 config에서 경로를 만든다)
# (기존: ./workdirs/MonoWAD/checkpoint/MonoWAD_$epoch.pth 하드코딩 -> config.py가 저장하는 경로/파일명과 불일치)
device=$1
epoch=$2
split_to_test=${3:-validation}
data_mode=${4:-origin}
noise_type=${5:-compression/jpeg_q10}
config=${6:-config/config.py}

log_dir=logs/test/${data_mode}
mkdir -p "$log_dir"
log_name=$(basename "$config" .py)_ep${epoch}_${split_to_test}
if [ "$data_mode" = "noise" ]; then
    log_name=${log_name}_$(echo "$noise_type" | tr '/' '_')
fi
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config="$config" --epoch="$epoch" --data_mode="$data_mode" --noise_type="$noise_type" --split_to_test="$split_to_test" 2>&1 | tee "$log_dir/$log_name.txt"
