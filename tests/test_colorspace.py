"""Testes das conversões de cor."""
import numpy as np

from texture_fixer.colorspace import (
    delta_e76,
    lab_to_srgb,
    linear_to_srgb,
    lstar_to_y,
    srgb_to_lab,
    srgb_to_linear,
    y_to_lstar,
)


def test_srgb_linear_roundtrip():
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-4)


def test_mid_gray_is_not_half_in_linear_light():
    assert abs(float(srgb_to_linear(np.float32(0.5))) - 0.2140) < 1e-3


def test_lab_of_white_and_black():
    lab = srgb_to_lab(np.array([[[1, 1, 1], [0, 0, 0]]], dtype=np.float32))
    assert abs(lab[0, 0, 0] - 100.0) < 1e-2
    assert np.abs(lab[0, 0, 1:]).max() < 1e-2
    assert abs(lab[0, 1, 0]) < 1e-3
    assert abs(float(delta_e76(lab[0, 0], lab[0, 1])) - 100.0) < 1e-2


def test_lab_roundtrip():
    srgb = np.random.default_rng(0).random((8, 8, 3)).astype(np.float32)
    assert np.allclose(lab_to_srgb(srgb_to_lab(srgb)), srgb, atol=2e-3)


def test_lstar_roundtrip():
    y = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    assert np.allclose(lstar_to_y(y_to_lstar(y)), y, atol=1e-5)
