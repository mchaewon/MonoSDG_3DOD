"""Image corruptions for the single-domain-generalisation (SDG) benchmark.

Protocol (see visualDet3D/monogeodg/docs/MonoGeoDG.md):
    * train on clean KITTI only (no target images, no test-time adaptation);
    * evaluate on KITTI-C style corruptions: the 13 corruptions x 5 severities
      used by KITTI-C based Mono3D robustness work (MonoTTA, DUO, ...);
    * the training augmentation must NOT contain any of the test corruptions
      (AugMix rule).  Our spectral augmentation (monogeodg/models/spectral_aug.py) only
      re-weights Fourier amplitudes and never adds noise / blur kernels /
      weather layers.

For numbers that go into a paper, use the officially released KITTI-C
images.  This module is for development: it regenerates the same
corruption families with the ImageNet-C parameters on the fly
(deterministically per image), so the whole pipeline can be checked without
downloading anything.

Backends
    'imagecorruptions'  the reference implementation (pip install
                        imagecorruptions).  It is old: on numpy>=2 it needs
                        the ``np.float_`` alias and on scikit-image>=0.19 its
                        ``multichannel`` keyword is gone; both are patched
                        locally below without touching its algorithms.
    'builtin'           a numpy/cv2 port of the same functions (same
                        parameters), used when the package is missing.
                        snow and frost need the reference package (frost
                        needs its bundled texture images).
    'auto'              reference package if it imports, builtin otherwise.

All functions take and return HxWx3 uint8 images.  KITTI images are read with
cv2 (BGR); ``corrupt_image`` converts to RGB before corrupting because the
HSV based corruptions (brightness, saturate) depend on channel order.
"""
import math
import warnings
import zlib
from typing import Callable, Dict, Optional

import cv2
import numpy as np

CORRUPTIONS_13 = (
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur',
    'snow', 'frost', 'fog',
    'brightness', 'contrast', 'pixelate', 'saturate',
)
EXTRA_CORRUPTIONS = ('jpeg_compression',)
ALL_CORRUPTIONS = CORRUPTIONS_13 + EXTRA_CORRUPTIONS
CORRUPTION_GROUPS = {
    'noise':   ('gaussian_noise', 'shot_noise', 'impulse_noise'),
    'blur':    ('defocus_blur', 'glass_blur', 'motion_blur'),
    'weather': ('snow', 'frost', 'fog'),
    'digital': ('brightness', 'contrast', 'pixelate', 'saturate', 'jpeg_compression'),
}
SEVERITIES = (1, 2, 3, 4, 5)

# The corruption the 'auto' backend actually used, filled lazily so that the
# evaluation script can write it next to every number.
BACKEND_USED: Dict[str, str] = {}


# --------------------------------------------------------------------------
# reference package (with compatibility shims)
# --------------------------------------------------------------------------
_REF = None
_REF_ERROR = None


def _load_reference():
    """Import ``imagecorruptions`` once, patching numpy>=2 / skimage>=0.19 API drift."""
    global _REF, _REF_ERROR
    if _REF is not None or _REF_ERROR is not None:
        return _REF
    try:
        if not hasattr(np, 'float_'):
            np.float_ = np.float64  # removed alias, used by plasma_fractal
        import imagecorruptions
        from imagecorruptions import corruptions as _c
        import inspect
        from skimage.filters import gaussian as _sk_gaussian

        if 'multichannel' not in inspect.signature(_sk_gaussian).parameters:
            def _gaussian_compat(image, sigma=1, multichannel=None, **kw):
                if multichannel:
                    kw.setdefault('channel_axis', -1)
                return _sk_gaussian(image, sigma=sigma, **kw)
            _c.gaussian = _gaussian_compat
        _REF = imagecorruptions
    except Exception as e:  # ImportError, missing pkg_resources, ...
        _REF_ERROR = e
    return _REF


def reference_available() -> bool:
    return _load_reference() is not None


# --------------------------------------------------------------------------
# builtin implementations (ImageNet-C parameters, float images in [0, 1])
# --------------------------------------------------------------------------
def _gaussian_noise(x, s, rng):
    c = [.08, .12, 0.18, 0.26, 0.38][s - 1]
    return np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1)


def _shot_noise(x, s, rng):
    c = [60, 25, 12, 5, 3][s - 1]
    return np.clip(rng.poisson(x * c) / float(c), 0, 1)


def _impulse_noise(x, s, rng):
    # skimage.util.random_noise(mode='s&p', amount=c, salt_vs_pepper=0.5):
    # every element independently becomes 1 / 0 with probability c/2 each.
    c = [.03, .06, .09, 0.17, 0.27][s - 1]
    out = x.copy()
    u = rng.random_sample(x.shape)
    out[u < c / 2] = 0.0
    out[(u >= c / 2) & (u < c)] = 1.0
    return out


def _disk(radius, alias_blur=0.1):
    if radius <= 8:
        L, ksize = np.arange(-8, 8 + 1), (3, 3)
    else:
        L, ksize = np.arange(-radius, radius + 1), (5, 5)
    X, Y = np.meshgrid(L, L)
    d = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=np.float32)
    d /= d.sum()
    return cv2.GaussianBlur(d, ksize=ksize, sigmaX=alias_blur)


def _defocus_blur(x, s, rng):
    c = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][s - 1]
    k = _disk(c[0], c[1])
    return np.clip(cv2.filter2D(x.astype(np.float32), -1, k), 0, 1)


def _shift(image, dx, dy):
    if dx < 0:
        out = np.roll(image, shift=image.shape[1] + dx, axis=1)
        out[:, dx:] = out[:, dx - 1:dx]
    elif dx > 0:
        out = np.roll(image, shift=dx, axis=1)
        out[:, :dx] = out[:, dx:dx + 1]
    else:
        out = image
    if dy < 0:
        out = np.roll(out, shift=image.shape[0] + dy, axis=0)
        out[dy:, :] = out[dy - 1:dy, :]
    elif dy > 0:
        out = np.roll(out, shift=dy, axis=0)
        out[:dy, :] = out[dy:dy + 1, :]
    return out


def _motion_blur_kernel_apply(x, radius, sigma, angle):
    width = radius * 2 + 1
    k = np.exp(-np.arange(width) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hyp = math.hypot(point[0], point[1])
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(width):
        dy = -math.ceil(((i * point[0]) / hyp) - 0.5)
        dx = -math.ceil(((i * point[1]) / hyp) - 0.5)
        if abs(dy) >= x.shape[0] or abs(dx) >= x.shape[1]:
            break
        out = out + k[i] * _shift(x, dx, dy)
    return out


def _motion_blur(x, s, rng):
    c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][s - 1]
    angle = rng.uniform(-45, 45)
    return np.clip(_motion_blur_kernel_apply(x, c[0], c[1], angle), 0, 1)


try:
    from numba import njit

    @njit(cache=False)
    def _glass_shuffle(img, max_delta, iterations, offsets):
        H, W = img.shape[0], img.shape[1]
        n = 0
        for _ in range(iterations):
            for h in range(H - max_delta, max_delta, -1):
                for w in range(W - max_delta, max_delta, -1):
                    dx = offsets[n, 0]
                    dy = offsets[n, 1]
                    n += 1
                    hp, wp = h + dy, w + dx
                    for ch in range(img.shape[2]):
                        t = img[h, w, ch]
                        img[h, w, ch] = img[hp, wp, ch]
                        img[hp, wp, ch] = t
        return img
    _HAS_NUMBA = True
except Exception:  # pragma: no cover - numba is a dependency of the evaluator
    _HAS_NUMBA = False


def _glass_blur(x, s, rng):
    """ImageNet-C glass blur: gaussian -> sequential local pixel swaps -> gaussian.

    The swap loop is the reference algorithm (same visiting order, same
    ``randint(-d, d)`` range); numba makes it ~1000x faster than the
    pure-python reference.  Without numba a vectorised approximation is used.
    """
    sigma, delta, iters = [(0.7, 1, 2), (0.9, 2, 1), (1, 2, 3), (1.1, 3, 2), (1.5, 4, 2)][s - 1]
    img = np.uint8(np.clip(cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma), 0, 1) * 255)
    H, W = img.shape[:2]
    n_swaps = iters * max(H - 2 * delta, 0) * max(W - 2 * delta, 0)
    offsets = rng.randint(-delta, delta, size=(n_swaps, 2)).astype(np.int64)
    if _HAS_NUMBA:
        img = _glass_shuffle(np.ascontiguousarray(img), delta, iters, offsets)
    else:
        for _ in range(iters):
            dy = rng.randint(-delta, delta, size=(H, W))
            dx = rng.randint(-delta, delta, size=(H, W))
            yy = np.clip(np.arange(H)[:, None] + dy, 0, H - 1)
            xx = np.clip(np.arange(W)[None, :] + dx, 0, W - 1)
            img = img[yy, xx]
    return np.clip(cv2.GaussianBlur(img.astype(np.float32) / 255., (0, 0), sigma), 0, 1)


def _plasma_fractal(mapsize, wibbledecay, rng):
    assert mapsize & (mapsize - 1) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    while stepsize >= 2:
        # squares
        corner = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        acc = corner + np.roll(corner, shift=-1, axis=0)
        acc += np.roll(acc, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(acc)
        # diamonds
        dr = maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize]
        ul = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        lt = dr + np.roll(dr, 1, axis=0) + ul + np.roll(ul, -1, axis=1)
        maparray[0:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(lt)
        tt = dr + np.roll(dr, 1, axis=1) + ul + np.roll(ul, -1, axis=0)
        maparray[stepsize // 2:mapsize:stepsize, 0:mapsize:stepsize] = wibbledmean(tt)
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def _fog(x, s, rng):
    c = [(1.5, 2), (2., 2), (2.5, 1.7), (2.5, 1.5), (3., 1.4)][s - 1]
    H, W = x.shape[:2]
    size = 1 << (int(max(H, W)) - 1).bit_length()
    max_val = x.max()
    x = x + c[0] * _plasma_fractal(size, c[1], rng)[:H, :W][..., None]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1)


def _hsv_rgb(x, fn):
    hsv = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2HSV)  # H in [0,360], S,V in [0,1]
    hsv = fn(hsv)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0, 1)


def _brightness(x, s, rng):
    c = [.1, .2, .3, .4, .5][s - 1]

    def f(hsv):
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        return hsv
    return _hsv_rgb(x, f)


def _saturate(x, s, rng):
    c = [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)][s - 1]

    def f(hsv):
        hsv[..., 1] = np.clip(hsv[..., 1] * c[0] + c[1], 0, 1)
        return hsv
    return _hsv_rgb(x, f)


def _contrast(x, s, rng):
    c = [0.4, .3, .2, .1, .05][s - 1]
    m = x.mean(axis=(0, 1), keepdims=True)
    return np.clip((x - m) * c + m, 0, 1)


def _pixelate(x, s, rng):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][s - 1]
    H, W = x.shape[:2]
    try:  # PIL BOX/NEAREST, exactly as the reference (PIL ships with torchvision)
        from PIL import Image
        im = Image.fromarray(np.uint8(np.round(np.clip(x, 0, 1) * 255)))
        im = im.resize((int(W * c), int(H * c)), Image.BOX).resize((W, H), Image.NEAREST)
        return np.asarray(im).astype(np.float32) / 255.
    except ImportError:
        small = cv2.resize(x.astype(np.float32), (int(W * c), int(H * c)), interpolation=cv2.INTER_AREA)
        interp = getattr(cv2, "INTER_NEAREST_EXACT", cv2.INTER_NEAREST)
        return cv2.resize(small, (W, H), interpolation=interp)


def _jpeg(x, s, rng):
    c = [25, 18, 15, 10, 7][s - 1]
    u8 = np.uint8(np.round(np.clip(x, 0, 1) * 255))
    ok, buf = cv2.imencode('.jpg', u8[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), c])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255.


_BUILTIN: Dict[str, Callable] = {
    'gaussian_noise': _gaussian_noise,
    'shot_noise': _shot_noise,
    'impulse_noise': _impulse_noise,
    'defocus_blur': _defocus_blur,
    'glass_blur': _glass_blur,
    'motion_blur': _motion_blur,
    'fog': _fog,
    'brightness': _brightness,
    'contrast': _contrast,
    'pixelate': _pixelate,
    'saturate': _saturate,
    'jpeg_compression': _jpeg,
}


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def corruption_seed(name: str, severity: int, index: int, base_seed: int = 0) -> int:
    """Deterministic seed for (corruption, severity, image) so every method sees the same pixels."""
    return (zlib.crc32(f'{name}/{severity}/{index}/{base_seed}'.encode()) & 0x7FFFFFFF)


def corrupt_rgb(img_rgb: np.ndarray, name: str, severity: int, seed: int = 0,
                backend: str = 'auto') -> np.ndarray:
    """Corrupt an RGB uint8 image. Returns RGB uint8 of the same shape."""
    if name not in ALL_CORRUPTIONS:
        raise ValueError(f'unknown corruption {name!r}; choose from {ALL_CORRUPTIONS}')
    if severity not in SEVERITIES:
        raise ValueError(f'severity must be in {SEVERITIES}')
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError('expected an HxWx3 uint8 image')
    if backend not in ('auto', 'imagecorruptions', 'builtin'):
        raise ValueError(backend)

    use_ref = backend == 'imagecorruptions' or (backend == 'auto' and reference_available())
    if use_ref:
        ref = _load_reference()
        if ref is None:
            raise ImportError(f'imagecorruptions is not usable here: {_REF_ERROR!r}')
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            out = ref.corrupt(img_rgb, corruption_name=name, severity=severity)
        finally:
            np.random.set_state(state)
        BACKEND_USED[name] = 'imagecorruptions'
        out = np.asarray(out)
    else:
        if name not in _BUILTIN:
            raise ImportError(f'{name} needs the reference package: pip install imagecorruptions')
        rng = np.random.RandomState(seed)
        x = img_rgb.astype(np.float32) / 255.
        out = np.uint8(np.round(np.clip(_BUILTIN[name](x, severity, rng), 0, 1) * 255))
        BACKEND_USED[name] = 'builtin'
    if out.shape != img_rgb.shape:  # the reference may crop by one pixel for odd shapes
        out = cv2.resize(out, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return out.astype(np.uint8)


def corrupt_image(img_bgr: np.ndarray, name: str, severity: int, seed: int = 0,
                  backend: str = 'auto') -> np.ndarray:
    """Corrupt a BGR uint8 image (as read by cv2 / KittiData). Returns BGR uint8."""
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])
    return np.ascontiguousarray(corrupt_rgb(rgb, name, severity, seed, backend)[..., ::-1])


def check_disjoint_from_test(train_aug_names, test_corruptions=CORRUPTIONS_13):
    """AugMix rule: raise if a training augmentation name is one of the test corruptions."""
    bad = sorted(set(train_aug_names) & set(test_corruptions))
    if bad:
        raise ValueError(f'training augmentations overlap the test corruptions: {bad}')


if __name__ == '__main__':  # quick visual check: python -m visualDet3D.monogeodg.data.corruptions img.png out_dir
    import os
    import sys
    img = cv2.imread(sys.argv[1])
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for n in ALL_CORRUPTIONS:
        for s in SEVERITIES:
            try:
                cv2.imwrite(os.path.join(out_dir, f'{n}_{s}.png'), corrupt_image(img, n, s, seed=0))
            except ImportError as e:
                warnings.warn(str(e))
