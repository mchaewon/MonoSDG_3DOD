"""Train a MonoGeoDG config with the original scripts/train.py (unchanged).

    python visualDet3D/monogeodg/scripts/train.py \
        --config=visualDet3D/monogeodg/configs/config_geodg.py --experiment_name=full
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_original_script  # noqa: E402

if __name__ == '__main__':
    run_original_script('train.py')
