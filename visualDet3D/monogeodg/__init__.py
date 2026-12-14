"""MonoGeoDG: clean-only single-domain generalisation for monocular 3D detection.

Self-contained add-on: nothing outside this folder is modified.  Importing the package
registers its components in the shared visualDet3D registries:

    DETECTOR_DICT  MonoGeoDG
    DATASET_DICT   KittiMonoCorruptDataset, KittiMonoVirtualCamDataset, KittiMonoImageDirDataset
    PIPELINE_DICT  evaluate_kitti_obj_geodg

The wrappers in ``visualDet3D/monogeodg/scripts`` import it and then run the original
``scripts/train.py`` / ``scripts/eval.py``.  See ``docs/MonoGeoDG.md``.

Layout
    models/      MonoGeoDG detector, GeoDepth head, phase-preserving spectral augmentation
    data/        KITTI-C style corruptions, corruption / virtual-camera datasets
    evaluation/  validation function, result parser, robustness metrics
    configs/     config_geodg.py (VARIANT switch), config_dtr_baseline.py
    scripts/     train / eval / precompute wrappers, eval_corruptions, diagnose_errors
    tests/       CPU tests
    docs/        MonoGeoDG.md
"""
from . import models      # noqa: F401  registers MonoGeoDG
from . import data        # noqa: F401  registers the evaluation datasets
from . import evaluation  # noqa: F401  registers evaluate_kitti_obj_geodg
