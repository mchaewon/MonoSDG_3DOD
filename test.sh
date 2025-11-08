#!/bin/bash
device=$1
epoch=$2
split_to_test=$3
data_mode=$4
noise_type=$5
checkpoint_path=./workdirs/MonoWAD/checkpoint/MonoWAD_$epoch.pth
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --data_mode=$data_mode --noise_type=$noise_type --split_to_test=$split_to_test 2>&1 | tee logs/test/origin/log.txt