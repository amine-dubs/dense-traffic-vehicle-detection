"""Synthetic adverse conditions (rain, fog, night, ...) at 5 severities, deterministic per image.

These play the role of a *weather simulator*: they let us measure robustness on any dataset
without a GPU-heavy driving simulator, following the protocol of Michaelis et al. 2019
("Benchmarking Robustness in Object Detection"): mPC = mean AP over corruptions x severities,
rPC = mPC / clean AP. Real adverse-condition subsets (BDD100K weather/time-of-day, UA-DETRAC
weather) complement them - see :mod:`dtvd.eval.robustness`.

Every function takes / returns a BGR uint8 image and a ``numpy.random.Generator``.
"""

from __future__ import annotations

import cv2
import numpy as np


def _depth_proxy(h: int, w: int) -> np.ndarray:
    """Distance proxy for traffic cameras / drones: farther at the top of the image (0 bottom .. 1 top)."""
    return np.repeat(np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None], w, axis=1)


def _smooth_noise(h: int, w: int, rng: np.random.Generator, scale: int = 16) -> np.ndarray:
    small = rng.random((max(2, h // scale), max(2, w // scale)), dtype=np.float32)
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), scale / 2)


def fog(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Atmospheric scattering model I = J*t + A*(1-t), t = exp(-beta * d), with patchy density."""
    h, w = img.shape[:2]
    beta = [0.6, 1.0, 1.5, 2.1, 2.8][severity - 1]
    d = 0.35 + 0.65 * _depth_proxy(h, w)
    d = d * (0.75 + 0.5 * _smooth_noise(h, w, rng, 32))
    t = np.exp(-beta * d)[..., None]
    airlight = rng.uniform(0.75, 0.9) * 255
    out = img.astype(np.float32) * t + airlight * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Motion-blurred rain streaks + wet-scene darkening + slight veil and blur."""
    h, w = img.shape[:2]
    density = [0.002, 0.004, 0.007, 0.011, 0.016][severity - 1]
    length = int([10, 15, 20, 25, 30][severity - 1] * max(h, w) / 1000) + 5
    angle = rng.uniform(-20, 20)
    drops = (rng.random((h, w)) < density).astype(np.float32)
    k = np.zeros((length, length), np.float32)
    k[:, length // 2] = 1.0
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((length / 2, length / 2), angle, 1.0), (length, length))
    streaks = cv2.filter2D(drops, -1, k / max(k.sum(), 1e-6))
    streaks = np.clip(streaks * [3, 3.5, 4, 4.5, 5][severity - 1], 0, 1)[..., None]
    base = img.astype(np.float32) * [0.9, 0.85, 0.8, 0.75, 0.7][severity - 1]
    base = cv2.GaussianBlur(base, (0, 0), 0.5 + 0.3 * severity)
    veil = 255 * 0.04 * severity
    out = base * (1 - streaks) + 220 * streaks + veil
    return np.clip(out, 0, 255).astype(np.uint8)


def night(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Low light: gamma darkening, blue cast, desaturation, Poisson-Gaussian sensor noise."""
    gamma = [1.5, 2.0, 2.6, 3.2, 4.0][severity - 1]
    x = (img.astype(np.float32) / 255.0) ** gamma
    hsv = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= [0.8, 0.7, 0.6, 0.5, 0.4][severity - 1]
    x = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    x *= np.array([1.15, 1.0, 0.85], np.float32)  # BGR: bluish cast
    photons = [200, 120, 70, 40, 25][severity - 1]
    x = rng.poisson(np.clip(x, 0, 1) * photons) / photons
    x = x + rng.normal(0, 0.01 * severity, x.shape)
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def motion_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Camera shake / slow shutter."""
    size = [5, 9, 13, 17, 23][severity - 1]
    k = np.zeros((size, size), np.float32)
    k[size // 2, :] = 1.0
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-45, 45), 1.0), (size, size))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def gaussian_noise(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma = [0.04, 0.06, 0.08, 0.10, 0.13][severity - 1] * 255
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Compression artefacts of low-bandwidth CCTV streams."""
    q = [30, 20, 14, 9, 6][severity - 1]
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


CORRUPTIONS = {
    "fog": fog,
    "rain": rain,
    "night": night,
    "motion_blur": motion_blur,
    "gaussian_noise": gaussian_noise,
    "jpeg": jpeg,
}
WEATHER = ["rain", "fog", "night"]


def corrupt(img: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    if not 1 <= severity <= 5:
        raise ValueError("severity must be in 1..5")
    return CORRUPTIONS[name](img, severity, np.random.default_rng(seed))
