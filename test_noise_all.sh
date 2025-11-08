#!/bin/bash
device=$1
epoch=$2
weather=$3
split_to_test=$4
data_mode=$5
# noise_type=$6
checkpoint_path=./workdirs/MonoWAD/checkpoint/MonoWAD_$epoch.pth
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=blur/motion_L2 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_motion_L2.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=blur/defocus_L2 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_defocus.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=compression/jpeg_q10 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_jpeg10.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=compression/jpeg_q30 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_jpeg30.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=compression/jpeg_q50 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_jpeg50.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=compression/jpeg_q70 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_jpeg70.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=basic_noise/gaussian_L3 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_gaussian.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=basic_noise/saltpepper_L3 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_saltpepper.txt
CUDA_VISIBLE_DEVICES=$device python3 scripts/eval.py --config=config/config.py --checkpoint_path=$checkpoint_path --weather=$weather --data_mode=$data_mode --noise_type=basic_noise/uniform_L3 --split_to_test=$split_to_test 2>&1 | tee logs/test/noise/log_uniform.txt