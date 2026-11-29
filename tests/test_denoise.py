"""Limpeza de ruído de IA: estimador, filtro guiado, despeckle e `clean_ai_noise`."""
import numpy as np

from bench.degrade import add_ai_noise, add_noise, power_law_field, synthetic_references
from texture_fixer.colorspace import delta_e76, srgb_to_lab
from texture_fixer.denoise import (
    clean_ai_noise,
    despeckle_luma,
    estimate_noise,
    flat_noise_sigma,
    guided_filter,
)
from texture_fixer.tiling import measure_seam


def reference(size: int = 128) -> np.ndarray:
    return synthetic_references(size)["cobble"]


def mean_de(a: np.ndarray, b: np.ndarray) -> float:
    return float(delta_e76(srgb_to_lab(a), srgb_to_lab(b)).mean())


def test_flat_noise_sigma_recovers_white_noise_and_ignores_ramps():
    rng = np.random.default_rng(0)
    ramp = np.tile(np.linspace(20.0, 80.0, 128, dtype=np.float32), (128, 1))     # rampa suave, sem ruído
    assert flat_noise_sigma(ramp) < 0.05
    noisy = ramp + rng.normal(0.0, 2.0, ramp.shape).astype(np.float32)
    assert 1.4 < flat_noise_sigma(noisy) < 2.2                                   # ~sigma verdadeiro (2.0)


def test_estimate_noise_orders_clean_below_noisy():
    ref = reference()
    clean = estimate_noise(srgb_to_lab(ref))
    noisy = estimate_noise(srgb_to_lab(add_ai_noise(ref, seed=1)))
    assert noisy.sigma_l > 1.5 * clean.sigma_l
    assert noisy.excess_chroma > 10.0 * max(clean.excess_chroma, 0.05)           # croma é o que mais separa


def test_guided_filter_smooths_noise_but_follows_the_guide_edge():
    rng = np.random.default_rng(1)
    guide = np.zeros((64, 64), np.float32)
    guide[:, 32:] = 50.0
    src = guide * 0.1 + rng.normal(0.0, 1.0, guide.shape).astype(np.float32)    # degrau + ruído
    out = guided_filter(guide, src, radius=4, eps=1.0)
    assert out[:, :28].std() < 0.5 * src[:, :28].std()                           # ruído sumiu
    assert out[:, 36:].mean() - out[:, :28].mean() > 4.5                         # degrau (5.0) preservado


def test_clean_ai_noise_reduces_error_and_keeps_edges():
    ref = reference()
    noisy = add_ai_noise(ref, seed=2)
    out, info = clean_ai_noise(noisy, strength=0.6)
    assert info["applied"] and info["nlm_h"] > 0.0
    assert mean_de(out, ref) < 0.7 * mean_de(noisy, ref)                         # erro cai pelo menos 30%

    step = np.full((64, 64, 3), 0.3, np.float32)
    step[:, 32:] = 0.7
    out_step, _ = clean_ai_noise(np.clip(step + add_ai_noise(np.full_like(step, 0.5), seed=3) - 0.5, 0, 1), 0.6)
    contrast = out_step[:, 34:].mean() - out_step[:, :30].mean()
    assert contrast > 0.9 * 0.4                                                  # borda não foi borrada
    assert abs(out_step[:, 32] - out_step[:, 31]).mean() > 0.25                  # transição continua em ~1 px


def test_clean_image_is_barely_touched():
    ref = reference()
    out, _ = clean_ai_noise(ref, strength=0.5)
    assert np.abs(out - ref).mean() < 0.01                                       # < ~2.5/255 de variação média


def test_disabled_returns_untouched_copy():
    ref = reference()
    out, info = clean_ai_noise(ref, strength=0.0, despeckle=0.0)
    assert info == {"applied": False}
    assert np.array_equal(out, ref) and out is not ref


def test_despeckle_removes_isolated_pixels_only():
    luma = np.full((64, 64), 50.0, np.float32)
    luma[:, 40:] = 80.0                                                          # borda real
    hot = luma.copy()
    for y, x in [(5, 5), (20, 10), (50, 30), (33, 20)]:
        hot[y, x] = 100.0
    fixed = despeckle_luma(hot, amount=1.0, sigma_l=0.5)
    assert fixed.max() - 80.0 < 1e-3 and abs(fixed[5, 5] - 50.0) < 1e-3          # pixels isolados somem
    assert np.array_equal(fixed[:, 38:42], luma[:, 38:42])                       # a borda real fica
    assert np.array_equal(despeckle_luma(hot, amount=0.0, sigma_l=0.5), hot)


def test_wrap_does_not_create_a_seam_on_a_tileable_texture():
    field = power_law_field(128, np.random.default_rng(4))                       # síntese por FFT: periódica de verdade
    tile = np.clip(0.5 + 0.15 * np.stack([field, 0.8 * field, 0.6 * field], axis=-1), 0, 1).astype(np.float32)
    assert measure_seam(tile).worst_ratio < 2.0                                  # premissa do teste
    noisy = add_noise(tile, 0.02, seed=4)
    out, _ = clean_ai_noise(noisy, strength=0.6, wrap=True)
    assert measure_seam(out).worst_ratio <= 1.5 * measure_seam(tile).worst_ratio + 0.3
    flat, _ = clean_ai_noise(noisy, strength=0.6, wrap=False)                    # sem wrap, a borda é espelhada: pior ou igual
    assert measure_seam(out).worst_ratio <= measure_seam(flat).worst_ratio + 0.3


def test_output_is_finite_float32_in_range_and_input_not_modified():
    noisy = add_ai_noise(reference(), seed=5)
    before = noisy.copy()
    out, _ = clean_ai_noise(noisy, 1.0, despeckle=0.5)
    assert out.dtype == np.float32 and out.shape == noisy.shape
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(noisy, before)
