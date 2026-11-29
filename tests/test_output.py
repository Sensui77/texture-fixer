"""Tamanho alvo, mipmaps, paleta e dithering."""
import numpy as np
import pytest

from texture_fixer.output import (
    apply_palette,
    bayer_matrix,
    build_mipmaps,
    build_palette,
    nearest_pow2,
    parse_size,
    resolve_target_size,
)

BW = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)


def test_parse_size_and_pow2():
    assert parse_size("256") == 256
    assert parse_size("512x256") == (512, 256)
    assert [nearest_pow2(n) for n in (1, 300, 400, 1000)] == [1, 256, 512, 1024]


def test_resolve_target_size():
    assert resolve_target_size((1024, 1024), size=256) == (256, 256)
    assert resolve_target_size((1024, 512), size=256) == (256, 128)          # mantém a proporção
    assert resolve_target_size((600, 600), size=(512, 256)) == (256, 512)    # (largura, altura) -> (h, w)
    assert resolve_target_size((1000, 1000), pow2_nearest=True) == (512, 512)  # 1024 seria ampliar
    assert resolve_target_size((1024, 1024), pow2_nearest=True, base_hw=(300, 300)) == (256, 256)
    assert resolve_target_size((1000, 700), multiple_of=16) == (992, 688)
    assert resolve_target_size((100, 100), size=400) == (100, 100)           # nunca amplia


def test_mipmap_chain_goes_down_to_one_pixel():
    levels = build_mipmaps(np.full((64, 32, 3), 0.25, dtype=np.float32))
    assert [lv.shape[:2] for lv in levels] == [(32, 16), (16, 8), (8, 4), (4, 2), (2, 1), (1, 1)]
    assert np.allclose(levels[-1], 0.25, atol=1e-5)


def test_palette_without_dither_uses_only_palette_colors():
    img = np.random.default_rng(0).random((24, 24, 3)).astype(np.float32)
    palette = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    out = apply_palette(img, palette)
    for color in np.unique(out.reshape(-1, 3), axis=0):
        assert any(np.allclose(color, p) for p in palette)


def test_build_palette_limits_color_count():
    img = np.random.default_rng(1).random((32, 32, 3)).astype(np.float32)
    palette = build_palette(img, 8)
    assert palette.shape == (8, 3)
    out = apply_palette(img, palette)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 8


def test_bayer_matrix_is_balanced():
    m = bayer_matrix(8)
    assert m.shape == (8, 8) and abs(float(m.mean())) < 1e-9
    assert len(np.unique(m)) == 64


@pytest.mark.parametrize("dither", ["ordered", "fs"])
def test_dither_mixes_colors_on_flat_gray(dither):
    gray = np.full((32, 32, 3), 0.5, dtype=np.float32)
    assert len(np.unique(apply_palette(gray, BW))) == 1            # sem dithering: cor única
    out = apply_palette(gray, BW, dither=dither)
    assert set(np.unique(out).tolist()) == {0.0, 1.0}
    assert 0.2 < float(out.mean()) < 0.8


def test_unknown_dither_raises():
    with pytest.raises(ValueError):
        apply_palette(np.zeros((4, 4, 3), dtype=np.float32), BW, dither="blue-noise")
