# networks package

## backbones

Scripts for backbone networks.

## detectors

Define classes for object detector and network structure.

MonoWAD_DG3D : MonoWAD backbone, neck (DLA, DLAUp) + Single-DGOD cyclic_disentangle + self distillation, MonoWAD depth + 3D OD header

MonoWAD_FPN : Single-DGOD backbone (FPN), cyclic_disentangle + self distillation, MonoWAD depth + 3D OD header

-> sobel edge loss는 True, False 끄고 켤 수 있게 코드 수정.

FPN만 적용 : MonoWAD_FPN + MonoWAD_DG3D, config

FPN + edge 적용 : MonoWAD_FPN + MonoWAD_FPN3D, config_edge

## heads

Define classes for losses function and anchors.

## lib

Useful blocks for network building or numba optimized utils in fast_utils.

## pipelines

Define functions defining training and testing process.

## utils

Define utils related to pytorch computation. Registry for string selection of various modules.
