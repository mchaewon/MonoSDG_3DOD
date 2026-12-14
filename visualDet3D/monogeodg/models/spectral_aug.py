"""Phase-Preserving Spectral Augmentation (PPSA).

Label-preserving appearance perturbation used to create a "virtual domain" from the
single source domain (clean KITTI) without touching geometry.

Why phase-preserving
--------------------
For a 2D image, the Fourier phase carries the location of edges / structures while the
amplitude carries "style" (contrast, texture energy, colour statistics, frequency
falloff).  Monocular 3D labels (2D box, projected centre, depth, size, yaw) are tied to
*where* things are, i.e. to the phase.  Perturbing only the amplitude therefore changes
appearance while keeping every 3D label valid, which is what the geometry-consistency
distillation in ``MonoGeoDG`` relies on.

Two perturbations, both built from the source domain only:
  1. Amplitude mixing (FACT-style): A' = (1 - lam) * A + lam * A_ref, where A_ref is the
     amplitude spectrum of another *source* image (batch partner or a small queue, so it
     also works with batch size 1).
  2. Random radial log-amplitude envelope: A' = A * exp(g(r)), g is a random smooth
     function of the normalised radial frequency r, bounded in [-max_log_gain,
     max_log_gain], with g(0) = 0 (mean brightness is untouched; PhotometricDistort
     already handles that).

Protocol note: none of the evaluation corruptions (noise, blur kernels, JPEG, fog/snow
rendering, pixelate, ...) is implemented here.  The envelope can, however, attenuate high
frequencies (which also happens under blur).  Report results with
``use_envelope=False`` as an ablation so that reviewers can see how much of the gain
comes from the envelope.
"""
from typing import Optional, Sequence

import math
import torch
import torch.nn as nn


class PhasePreservingSpectralAug(nn.Module):
    def __init__(self,
                 rgb_mean: Sequence[float] = (0.485, 0.456, 0.406),
                 rgb_std: Sequence[float] = (0.229, 0.224, 0.225),
                 p_mix: float = 0.5,
                 mix_max: float = 0.5,
                 p_envelope: float = 0.5,
                 max_log_gain: float = 0.7,
                 num_basis: int = 4,
                 queue_size: int = 8,
                 use_mix: bool = True,
                 use_envelope: bool = True):
        super().__init__()
        self.register_buffer("rgb_mean", torch.tensor(rgb_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(rgb_std, dtype=torch.float32).view(1, 3, 1, 1))
        self.p_mix = p_mix
        self.mix_max = mix_max
        self.p_envelope = p_envelope
        self.max_log_gain = max_log_gain
        self.num_basis = num_basis
        self.queue_size = queue_size
        self.use_mix = use_mix
        self.use_envelope = use_envelope
        self._queue = []  # amplitude spectra of previous source images (detached, not saved)
        self._radius_cache = {}

    # ------------------------------------------------------------------ helpers
    def _radius(self, H: int, W: int, device, dtype) -> torch.Tensor:
        key = (H, W, str(device), dtype)
        if key not in self._radius_cache:
            fy = torch.fft.fftfreq(H, device=device, dtype=dtype).abs()
            fx = torch.fft.fftfreq(W, device=device, dtype=dtype).abs()
            # normalise so that the Nyquist corner of each axis maps to 1
            r = torch.sqrt((fy[:, None] / 0.5) ** 2 + (fx[None, :] / 0.5) ** 2) / math.sqrt(2.0)
            self._radius_cache[key] = r.clamp(0, 1)  # [H, W]
        return self._radius_cache[key]

    def _random_envelope(self, B: int, H: int, W: int, device, dtype) -> torch.Tensor:
        """Smooth random log-gain g(r) in [-max_log_gain, max_log_gain], g(0)=0. Returns [B,1,H,W]."""
        r = self._radius(H, W, device, dtype)
        # log-radius coordinate spreads the low frequencies (where most energy lives)
        t = torch.log1p(r * 50.0) / math.log1p(50.0)  # [H,W] in [0,1]
        k = torch.arange(1, self.num_basis + 1, device=device, dtype=dtype).view(1, -1, 1, 1)
        basis = torch.sin(0.5 * math.pi * k * t[None, None])  # sin(.)=0 at t=0 -> g(0)=0
        coef = (torch.rand(B, self.num_basis, 1, 1, device=device, dtype=dtype) * 2 - 1) / k
        g = (coef * basis).sum(dim=1, keepdim=True)
        g = g / (g.abs().amax(dim=(2, 3), keepdim=True) + 1e-6)  # normalise to [-1, 1]
        scale = torch.rand(B, 1, 1, 1, device=device, dtype=dtype) * self.max_log_gain
        return g * scale

    def _push_queue(self, amp: torch.Tensor):
        for a in amp.detach():
            self._queue.append(a)
        if len(self._queue) > self.queue_size:
            self._queue = self._queue[-self.queue_size:]

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, images: torch.Tensor, return_info: bool = False):
        """images: normalised [B,3,H,W] (output of the dataset pipeline). Returns same shape."""
        B, C, H, W = images.shape
        dtype = torch.float32
        x = images.float() * self.rgb_std + self.rgb_mean  # back to [0,1]-ish RGB
        spec = torch.fft.fft2(x)
        amp, pha = spec.abs(), spec.angle()
        new_amp = amp.clone()
        info = {"mixed": torch.zeros(B, dtype=torch.bool), "enveloped": torch.zeros(B, dtype=torch.bool)}

        if self.use_mix and self.mix_max > 0:
            # reference amplitudes: other images in the batch, else the queue
            candidates = []
            for b in range(B):
                pool = [amp[j] for j in range(B) if j != b] + self._queue
                candidates.append(pool[torch.randint(len(pool), (1,)).item()] if len(pool) > 0 else None)
            for b in range(B):
                ref = candidates[b]
                if ref is None or ref.shape != amp[b].shape or torch.rand(1).item() > self.p_mix:
                    continue
                lam = torch.rand(1, device=images.device).item() * self.mix_max
                new_amp[b] = (1 - lam) * amp[b] + lam * ref
                info["mixed"][b] = True
            self._push_queue(amp)

        if self.use_envelope and self.max_log_gain > 0:
            g = self._random_envelope(B, H, W, images.device, dtype)
            apply = (torch.rand(B, device=images.device) < self.p_envelope).view(B, 1, 1, 1)
            new_amp = torch.where(apply, new_amp * torch.exp(g), new_amp)
            info["enveloped"] = apply.view(B).cpu()

        x_aug = torch.fft.ifft2(torch.polar(new_amp, pha)).real
        x_aug = x_aug.clamp(0.0, 1.0)
        out = ((x_aug - self.rgb_mean) / self.rgb_std).to(images.dtype)
        # images that received no perturbation are returned untouched (no clamp side effects)
        modified = (info["mixed"] | info["enveloped"]).to(images.device).view(B, 1, 1, 1)
        out = torch.where(modified, out, images)
        if return_info:
            return out, info
        return out
