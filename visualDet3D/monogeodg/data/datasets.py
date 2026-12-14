"""Evaluation datasets for the robustness protocol, built on the unchanged KittiMonoDataset.

``KittiMonoDataset.__getitem__`` (visualDet3D/data/kitti/dataset/mono_dataset.py) reads
each frame through ``kitti_data.read_data()`` and ``kitti_data.calib``.  Instead of
adding hooks to that file, every imdb entry is wrapped in a ``_PerturbedFrame`` that
returns a perturbed image (and, for the virtual camera, a perturbed P2) while
delegating everything else to the original ``KittiData``.  The original
``__getitem__`` therefore runs unmodified: same augmentation pipeline, same
re-projection, same output dict.

    KittiMonoCorruptDataset     KITTI-C style corruption of the full-resolution image
                                (before CropTop / Resize), deterministic per frame
    KittiMonoVirtualCamDataset  camera with focal length k * f (zoom about the
                                principal point), clean image
    KittiMonoImageDirDataset    images read from another folder (released KITTI-C)

All are registered in DATASET_DICT when ``visualDet3D.monogeodg`` is imported.
"""
import os
from copy import deepcopy

import cv2
import numpy as np

from visualDet3D.data.kitti.dataset.mono_dataset import KittiMonoDataset
from visualDet3D.networks.utils.registry import DATASET_DICT
from visualDet3D.monogeodg.data.corruptions import ALL_CORRUPTIONS, corrupt_image, corruption_seed

_IMAGE_ONLY = {"calib": False, "image": True, "label": False, "velodyne": False}
_PROXY_FIELDS = ('_frame', '_owner', '_index')


def _frame_id(kitti_data, index):
    try:
        return int(os.path.splitext(os.path.basename(kitti_data.origin2_path))[0])
    except (ValueError, AttributeError, TypeError):
        return int(index)


class _PerturbedFrame:
    """Stands in for one ``KittiData`` of the imdb.

    * ``read_data()`` returns the owner's perturbed image in the image slot; the other
      slots come from the original frame (whatever its ``output_dict`` asks for);
    * ``calib`` is the owner's (possibly perturbed) calibration;
    * every other attribute is read from / written to the original frame.
    """

    def __init__(self, frame, owner, index):
        object.__setattr__(self, '_frame', frame)
        object.__setattr__(self, '_owner', owner)
        object.__setattr__(self, '_index', index)

    def __getattr__(self, name):           # only called when normal lookup fails
        if name.startswith('__') or name in _PROXY_FIELDS:
            raise AttributeError(name)
        return getattr(self._frame, name)

    def __setattr__(self, name, value):
        setattr(self._frame, name, value)

    def __getstate__(self):                # picklable for DataLoader workers
        return (self._frame, self._owner, self._index)

    def __setstate__(self, state):
        for k, v in zip(_PROXY_FIELDS, state):
            object.__setattr__(self, k, v)

    @property
    def calib(self):
        return self._owner._calib_for(self._frame, self._index)

    def read_data(self):
        frame = self._frame
        od = getattr(frame, 'output_dict', None) or {}
        image = self._owner._load_image(frame, self._index) if od.get('image', True) else None
        frame.output_dict = dict(od, image=False)
        try:
            out = list(frame.read_data())
        finally:
            frame.output_dict = od
        out[1] = image
        return tuple(out)


class _PerturbedKittiMonoDataset(KittiMonoDataset):
    """KittiMonoDataset whose frames go through ``_load_image`` / ``_calib_for``."""

    def __init__(self, cfg, split='validation'):
        super().__init__(cfg, split)
        self.imdb = [_PerturbedFrame(f, self, i) for i, f in enumerate(self.imdb)]

    # ---- hooks (identity by default) ----
    def _read_clean_image(self, frame):
        od = getattr(frame, 'output_dict', None)
        frame.output_dict = dict(_IMAGE_ONLY)
        try:
            return frame.read_data()[1]
        finally:
            frame.output_dict = od

    def _load_image(self, frame, index):
        return self._read_clean_image(frame)

    def _calib_for(self, frame, index):
        return frame.calib

    # ---- helpers ----
    def frame(self, index):
        """The original KittiData (real calibration) of imdb entry ``index``."""
        return self.imdb[index % len(self.imdb)]._frame

    def __getitem__(self, index):
        out = super().__getitem__(index)
        # 2D boxes are mapped back to the *real* image frame in test_one(): keep the real P2
        out['original_P'] = self.frame(index).calib.P2.copy()
        return out


@DATASET_DICT.register_module
class KittiMonoCorruptDataset(_PerturbedKittiMonoDataset):
    """Validation images with a KITTI-C style corruption, deterministic per frame.

    Built by ``monogeodg/scripts/eval_corruptions.py`` with explicit arguments, or via the
    registry as ``DATASET_DICT['KittiMonoCorruptDataset'](cfg, 'validation')`` with
    ``cfg.data.corruption = edict(name=..., severity=..., cache_dir=None, backend='auto')``.
    Labels and calibration are untouched: corruptions are label-preserving.
    """

    def __init__(self, cfg, split='validation', corruption=None, severity=None,
                 cache_dir=None, backend=None, base_seed=0):
        super().__init__(cfg, split)
        ccfg = getattr(cfg.data, 'corruption', None) or {}
        self.corruption = corruption if corruption is not None else ccfg.get('name')
        self.severity = int(severity if severity is not None else ccfg.get('severity', 3))
        self.cache_dir = cache_dir if cache_dir is not None else ccfg.get('cache_dir', None)
        self.backend = backend if backend is not None else ccfg.get('backend', 'auto')
        self.base_seed = base_seed
        if self.corruption is None:
            raise ValueError('KittiMonoCorruptDataset needs a corruption name')
        if self.corruption not in ALL_CORRUPTIONS:
            raise ValueError(f'unknown corruption {self.corruption}')

    def _cache_file(self, frame_id):
        if self.cache_dir is None:
            return None
        d = os.path.join(self.cache_dir, self.backend, self.corruption, str(self.severity))
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, '%06d.png' % frame_id)

    def _load_image(self, kitti_data, index):
        fid = _frame_id(kitti_data, index)
        cache = self._cache_file(fid)
        if cache is not None and os.path.isfile(cache):
            image = cv2.imread(cache, cv2.IMREAD_COLOR)
            if image is not None:
                return image
        clean = self._read_clean_image(kitti_data)
        seed = corruption_seed(self.corruption, self.severity, fid, self.base_seed)
        image = corrupt_image(clean, self.corruption, self.severity, seed=seed, backend=self.backend)
        if cache is not None:
            cv2.imwrite(cache, image)  # png: lossless, keeps jpeg artefacts exactly
        return image


@DATASET_DICT.register_module
class KittiMonoImageDirDataset(_PerturbedKittiMonoDataset):
    """Validation frames whose images are read from ``image_dir/<frame>.png|jpg`` (e.g. the
    released KITTI-C images of one corruption / severity); labels and calibration are the
    usual KITTI ones."""

    def __init__(self, cfg, split='validation', image_dir=None):
        super().__init__(cfg, split)
        if image_dir is None:
            image_dir = (getattr(cfg.data, 'image_dir_override', None) or {}).get('image_dir')
        if image_dir is None:
            raise ValueError('KittiMonoImageDirDataset needs image_dir')
        self.image_dir = image_dir

    def _load_image(self, kitti_data, index):
        fid = '%06d' % _frame_id(kitti_data, index)
        for ext in ('.png', '.jpg'):
            p = os.path.join(self.image_dir, fid + ext)
            if os.path.isfile(p):
                return cv2.imread(p, cv2.IMREAD_COLOR)
        raise FileNotFoundError(os.path.join(self.image_dir, fid + '.png'))


def virtual_camera_matrix(P2, focal_scale):
    """Zoom about the principal point: u' = k (u - cx) + cx, v' = k (v - cy) + cy.
    Equivalent to a camera with focal length k * f and the same extrinsics.
    Returns (A [2x3] image warp, P2' = A3 @ P2)."""
    k = float(focal_scale)
    cx, cy = P2[0, 2], P2[1, 2]
    A3 = np.array([[k, 0, (1 - k) * cx],
                   [0, k, (1 - k) * cy],
                   [0, 0, 1]], dtype=np.float64)
    return A3[:2], A3 @ P2


@DATASET_DICT.register_module
class KittiMonoVirtualCamDataset(_PerturbedKittiMonoDataset):
    """Camera-shift evaluation: a camera with focal length k * f on the clean images.

    k < 1 widens the field of view (border filled with ``border_value``); k > 1 narrows
    it, so objects leave the image; ``eval_corruptions.py --focal_scales`` relabels
    those as DontCare.  3D labels are unchanged (same extrinsics); the detector gets
    the new P2, so a focal-equivariant depth keeps its accuracy while an anchor-prior
    based depth is biased by ~k.
    """

    def __init__(self, cfg, split='validation', focal_scale=None, border_value=0):
        super().__init__(cfg, split)
        vcfg = getattr(cfg.data, 'virtual_camera', None) or {}
        self.focal_scale = float(focal_scale if focal_scale is not None else vcfg.get('focal_scale', 1.0))
        self.border_value = border_value

    def _identity(self):
        return abs(self.focal_scale - 1.0) < 1e-9

    def _calib_for(self, frame, index):
        calib = frame.calib
        if self._identity():
            return calib
        calib = deepcopy(calib)
        calib.P2 = virtual_camera_matrix(calib.P2, self.focal_scale)[1].astype(frame.calib.P2.dtype)
        return calib

    def _load_image(self, kitti_data, index):
        image = self._read_clean_image(kitti_data)
        if self._identity():
            return image
        A, _ = virtual_camera_matrix(kitti_data.calib.P2, self.focal_scale)
        h, w = image.shape[:2]
        interp = cv2.INTER_AREA if self.focal_scale < 1 else cv2.INTER_LINEAR
        return cv2.warpAffine(image, A, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(self.border_value,) * 3)
