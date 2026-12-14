
import importlib
import fire
import os
import copy
import torch

from _path_init import *
from visualDet3D.networks.utils.registry import DETECTOR_DICT, DATASET_DICT, PIPELINE_DICT
from visualDet3D.utils.utils import cfg_from_file

print('CUDA available: {}'.format(torch.cuda.is_available()))

# def main(config:str="config/config.py",
#         gpu:int=0, 
#         checkpoint_path:str="retinanet_79.pth",
#         weather:str="clear",
#         split_to_test:str='validation'):
#     # Read Config
#     cfg = cfg_from_file(config)
    
#     # Force GPU selection in command line
#     cfg.trainer.gpu = gpu
#     torch.cuda.set_device(cfg.trainer.gpu)
    
#     # Set up dataset and dataloader
#     # print(split_to_test)
#     is_test_train = split_to_test == 'training'
#     if split_to_test == 'training':
#         dataset_name = cfg.data.train_dataset
#     elif split_to_test == 'test':
#         dataset_name = cfg.data.test_dataset
#         # print(dataset_name)
#         cfg.is_running_test_set = True
#     else:
#         dataset_name = cfg.data.val_dataset
#     dataset = DATASET_DICT[dataset_name](cfg, split_to_test)

#     # Create the model
#     detector = DETECTOR_DICT[cfg.detector.name](cfg.detector)
#     detector = detector.cuda()

#     state_dict = torch.load(checkpoint_path, map_location='cuda:{}'.format(cfg.trainer.gpu))
#     new_dict = state_dict.copy()
#     detector.load_state_dict(new_dict, strict=False)
#     detector.eval()

#     if 'evaluate_func' in cfg.trainer:
#         evaluate_detection = PIPELINE_DICT[cfg.trainer.evaluate_func]
#         print("Found evaluate function")
#     else:
#         raise KeyError("evluate_func not found in Config")

#     # Run evaluation
    
#     evaluate_detection(cfg, detector, dataset, None, 0, result_path_split=split_to_test, eval_weather_type=weather)
#     print('finish')
# if __name__ == '__main__':
#     fire.Fire(main)


def main(config:str="config/config.py",
        gpu:int=0, 
        checkpoint_path:str=None,
        split_to_test:str='validation',
        data_mode:str='origin',       # 🆕 origin | noise
        noise_type:str='compression/jpeg_q10',  # 🆕 noise 종류 (compression, blur 등)
        epoch:str=None,               # checkpoint_path 미지정 시 {checkpoint_path}/{detector.name}_{epoch}.pth (예: 119, best, latest)
        strict:bool=True,             # state_dict key 불일치 시 실패 (기존엔 strict=False로 조용히 무시)
        ):
    # Read Config
    cfg = cfg_from_file(config)
    # [fix] test.sh가 config와 다른 경로(workdirs/MonoWAD/...)를 하드코딩하던 문제 -> config에서 경로를 유도
    if checkpoint_path is None:
        if epoch is None:
            raise ValueError("Give --checkpoint_path or --epoch (e.g. --epoch=119 / best / latest)")
        checkpoint_path = os.path.join(cfg.path.checkpoint_path, f"{cfg.detector.name}_{epoch}.pth")
    print(f"[INFO] checkpoint: {checkpoint_path}")
    cfg.trainer.gpu = gpu
    torch.cuda.set_device(cfg.trainer.gpu)
    
    # ======================
    # 🧭 데이터 경로 전환 로직
    # ======================
    if data_mode == 'noise':
        base_noise_dir = f"./generate_noise_data/noise_KITTI/{noise_type}"
        cfg.path.data_path = base_noise_dir
        cfg.path.test_path = base_noise_dir
        # 🧩 label은 항상 원본 KITTI에서 가져오도록 고정
        cfg.path.label_path = "./data/KITTI/object/training/label_2"
        print(f"[INFO] Using NOISE dataset: {base_noise_dir}")
        # print(f"[INFO] Using ORIGINAL LABELS from: {cfg.path.label_path}")
    else:
        cfg.path.data_path = "./data/KITTI/object/training"
        cfg.path.test_path = "./data/KITTI/object/testing"
        cfg.path.label_path = "./data/KITTI/object/training/label_2"
        print("[INFO] Using ORIGINAL KITTI dataset")

    # ======================
    # 🧩 Dataset build
    # ======================
    is_test_train = split_to_test == 'training'
    if split_to_test == 'training':
        dataset_name = cfg.data.train_dataset
    elif split_to_test == 'test':
        dataset_name = cfg.data.test_dataset
        cfg.is_running_test_set = True
    else:
        dataset_name = cfg.data.val_dataset

    dataset = DATASET_DICT[dataset_name](cfg, split_to_test)

    # Create the model
    detector = DETECTOR_DICT[cfg.detector.name](cfg.detector)
    detector = detector.cuda()

    state_dict = torch.load(checkpoint_path, map_location=f'cuda:{cfg.trainer.gpu}')
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    # [fix] strict=False로 key 불일치(다른 config/클래스 수의 checkpoint)를 조용히 무시하던 것 -> 기본 strict, 불일치 key 출력
    missing, unexpected = detector.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        print(f"[WARN] load_state_dict(strict=False): {len(missing)} missing keys, {len(unexpected)} unexpected keys")
        for k in list(missing)[:20]:
            print(f"    missing   : {k}")
        for k in list(unexpected)[:20]:
            print(f"    unexpected: {k}")
    detector.eval()

    if 'evaluate_func' in cfg.trainer:
        evaluate_detection = PIPELINE_DICT[cfg.trainer.evaluate_func]
        print("Found evaluate function")
    else:
        raise KeyError("evaluate_func not found in Config")

    # Run evaluation
    evaluate_detection(
        cfg, detector, dataset, None, 0,
        result_path_split=split_to_test
    )
    print('finish')


if __name__ == '__main__':
    fire.Fire(main)