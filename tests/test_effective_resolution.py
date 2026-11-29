"""Resolução efetiva em imagens sintéticas com espectro conhecido."""
import cv2
import numpy as np
import pytest

from bench.degrade import power_law_field
from texture_fixer.effective_resolution import axis_power_spectrum, estimate_effective_resolution


def pink(size: int, seed: int = 0) -> np.ndarray:
    """Luma com espectro em lei de potência e detalhe até Nyquist."""
    return (0.5 + 0.12 * power_law_field(size, np.random.default_rng(seed))).astype(np.float32)


def test_white_noise_spectrum_is_flat_at_its_variance():
    noise = np.random.default_rng(1).normal(0.0, 0.1, (256, 256))
    freqs, power = axis_power_spectrum(noise, axis=1)
    assert freqs[0] > 0 and abs(freqs[-1] - 0.5) < 1e-9
    assert abs(float(np.median(power)) / 0.01 - 1.0) < 0.2


def test_native_image_keeps_full_resolution():
    est = estimate_effective_resolution(pink(512))
    assert est.x.regime == "native" and est.y.regime == "native"
    assert est.x.scale > 0.9 and est.y.scale > 0.9
    assert est.confidence > 0.3


@pytest.mark.parametrize("factor", [2, 4])
def test_upscaled_image_reports_original_resolution(factor):
    small = pink(512 // factor)
    big = cv2.resize(small, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    est = estimate_effective_resolution(big)
    for axis in (est.x, est.y):
        assert axis.regime == "lowpass"
        assert 0.75 / factor <= axis.scale <= 1.4 / factor
        assert abs(axis.effective_size - 512 // factor) <= 0.4 * 512 // factor


def test_axes_are_estimated_separately():
    small = pink(256)
    wide = cv2.resize(small, (512, 256), interpolation=cv2.INTER_LANCZOS4)   # só x ampliado 2x
    est = estimate_effective_resolution(wide)
    assert 0.375 <= est.x.scale <= 0.7
    assert est.y.scale > 0.9


def test_noise_floor_limits_resolution():
    noisy = pink(512) + np.random.default_rng(2).normal(0.0, 0.03, (512, 512))
    est = estimate_effective_resolution(noisy)
    assert est.x.regime == "noise_floor" and est.y.regime == "noise_floor"
    assert est.x.scale < 0.7 and est.y.scale < 0.7


def test_flat_or_tiny_image_has_zero_confidence():
    flat = estimate_effective_resolution(np.full((128, 128, 3), 0.5, dtype=np.float32))
    tiny = estimate_effective_resolution(pink(32))
    for est in (flat, tiny):
        assert est.confidence == 0.0
        assert est.x.regime == "unknown"
