#!/bin/bash
device=$1
epoch=$2
weather=$3
split_to_test=$4
data_mode=$5
noise_type=$6
checkpoint_path=./workdirs/MonoWAD/checkpoint/MonoWAD_$epoch.pth
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=$noise_type --split_to_test=$split_to_test 2>&1 | tee test_log.txt