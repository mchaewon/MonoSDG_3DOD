"""Clean validation / test-set inference with the original scripts/eval.py (unchanged).

    python visualDet3D/monogeodg/scripts/eval.py \
        --config=visualDet3D/monogeodg/configs/config_geodg.py \
        --checkpoint_path=workdirs/MonoGeoDG_full/checkpoint/MonoGeoDG_best.pth

For the corruption / camera-shift benchmark use eval_corruptions.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_original_script  # noqa: E402

if __name__ == '__main__':
    run_original_script('eval.py')
