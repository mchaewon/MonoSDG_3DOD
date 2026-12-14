"""Data preprocessing with the original scripts (unchanged).

    python visualDet3D/monogeodg/scripts/precompute.py imdb  --config=visualDet3D/monogeodg/configs/config_geodg.py
    python visualDet3D/monogeodg/scripts/precompute.py depth --config=visualDet3D/monogeodg/configs/config_geodg.py
    python visualDet3D/monogeodg/scripts/precompute.py test  --config=...   # KITTI test split imdb

All VARIANTs share workdirs/MonoGeoDG_data/output, so this is needed only once.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import run_original_script  # noqa: E402

STEPS = {'imdb': 'imdb_precompute_3d.py', 'depth': 'depth_gt_compute.py', 'test': 'imdb_precompute_test.py'}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit(f'usage: precompute.py {{{"|".join(STEPS)}}} --config=<config.py>')
    step = sys.argv[1]
    run_original_script(STEPS[step], argv=sys.argv[2:])
