"""Emenda, padding circular e detecção de período."""
import numpy as np

from texture_fixer.tiling import crop_padding, crop_single_tile, detect_tile_period, measure_seam, pad_image


def test_seam_is_low_for_periodic_and_high_for_ramp():
    y, x = np.mgrid[0:64, 0:64]
    periodic = 0.5 + 0.4 * np.sin(2 * np.pi * 3 * x / 64) * np.cos(2 * np.pi * 2 * y / 64)
    ramp = x / 63.0 + 0.0 * y
    assert measure_seam(periodic).worst_ratio < 2.5   # borda tão suave quanto o interior
    assert measure_seam(ramp).x_ratio > 20            # degradê não fecha: costura forte
    assert measure_seam(ramp).y_ratio == 0.0


def test_period_detection_and_single_tile_crop():
    tile = np.random.default_rng(3).random((32, 40))
    img = np.tile(tile, (4, 3))                       # 128 x 120, repete 4x na vertical e 3x na horizontal
    period = detect_tile_period(img)
    assert (period.x, period.y) == (40, 32)
    assert period.x_score > 0.95 and period.y_score > 0.95
    assert np.array_equal(crop_single_tile(img, period), tile)


def test_noise_has_no_period():
    period = detect_tile_period(np.random.default_rng(4).random((128, 128)))
    assert not period.found


def test_wrap_padding_roundtrip():
    img = np.random.default_rng(5).random((10, 12, 3))
    padded = pad_image(img, 3, wrap=True)
    assert padded.shape == (16, 18, 3)
    assert np.array_equal(padded[0, 3:-3], img[-3])   # a linha de cima vem do fim da imagem
    assert np.array_equal(crop_padding(padded, (10, 12)), img)
