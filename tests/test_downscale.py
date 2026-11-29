"""Redução em luz linear: gama, modos, wrap e unsharp."""
import numpy as np
import pytest

from texture_fixer.downscale import MODES, downscale_linear, downscale_srgb, unsharp_luminance


def test_area_downscale_is_gamma_correct():
    board = (np.indices((64, 64)).sum(axis=0) % 2).astype(np.float32)   # xadrez preto/branco de 1 px
    srgb = np.repeat(board[..., None], 3, axis=2)
    out = downscale_srgb(srgb, (32, 32), mode="area", sharpen=0.0)
    # 50% de luz linear = 0.735 em sRGB; uma média ingênua em sRGB daria 0.5.
    assert np.allclose(out, 0.7354, atol=2e-3)


@pytest.mark.parametrize("mode", MODES)
def test_constant_image_stays_constant(mode):
    img = np.full((48, 40, 3), 0.3, dtype=np.float32)
    out = downscale_linear(img, (12, 10), mode=mode)
    assert out.shape == (12, 10, 3)
    assert np.allclose(out, 0.3, atol=1e-4)


def test_non_integer_ratio_preserves_mean():
    img = np.random.default_rng(0).random((50, 70, 3)).astype(np.float32)
    out = downscale_linear(img, (16, 24), mode="area")
    assert abs(float(out.mean()) - float(img.mean())) < 1e-3


def test_edge_mode_keeps_step_sharper_than_area():
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[:, 29:] = 1.0                       # degrau fora do alinhamento 4:1
    area = downscale_linear(img, (16, 16), "area")
    edge = downscale_linear(img, (16, 16), "edge")
    assert abs(area[8, 7, 0] - 0.75) < 1e-4  # pixel misto na média por área
    assert edge[8, 7, 0] > 0.9               # o modo edge decide por um dos lados


def test_wrap_equals_downscaling_a_tiled_copy():
    tile = np.random.default_rng(1).random((32, 32, 3)).astype(np.float32)
    wrapped = downscale_linear(tile, (8, 8), "lanczos", wrap=True)
    tiled = downscale_linear(np.tile(tile, (3, 3, 1)), (24, 24), "lanczos", wrap=False)
    assert np.allclose(wrapped, tiled[8:16, 8:16], atol=1e-4)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        downscale_linear(np.zeros((8, 8, 3), dtype=np.float32), (4, 4), mode="bicubic")


def test_unsharp_only_touches_edges():
    flat = np.full((16, 16, 3), 0.4, dtype=np.float32)
    assert np.allclose(unsharp_luminance(flat, 0.5), flat, atol=1e-4)

    step = np.full((16, 16, 3), 0.2, dtype=np.float32)
    step[:, 8:] = 0.6
    assert np.array_equal(unsharp_luminance(step, 0.0), step)   # intensidade 0 = identidade
    sharp = unsharp_luminance(step, 0.8)
    assert sharp[:, 8].mean() > 0.6 and sharp[:, 7].mean() < 0.2  # realce na borda
    assert np.allclose(sharp[:, 0], 0.2, atol=1e-3)               # longe da borda nada muda
