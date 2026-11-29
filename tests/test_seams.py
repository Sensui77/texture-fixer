"""Fechamento de emenda (Moisan localizado) e remoção de iluminação lenta."""
import numpy as np

from bench.degrade import power_law_field
from texture_fixer.painterly import remove_uneven_lighting
from texture_fixer.pipeline import Options, process_image
from texture_fixer.seams import border_mask, make_seamless_lab, periodic_smooth_split
from texture_fixer.tiling import measure_seam


def lab_image(size: int = 96, seed: int = 0, ramp: float = 12.0) -> np.ndarray:
    """CIELAB sintético com detalhe + uma rampa de brilho que gera emenda."""
    rng = np.random.default_rng(seed)
    detail = power_law_field(size, rng).astype(np.float32)
    lab = np.zeros((size, size, 3), np.float32)
    lab[..., 0] = 50.0 + 6.0 * detail + np.linspace(-ramp, ramp, size, dtype=np.float32)[None, :] \
        + np.linspace(-ramp / 2, ramp / 2, size, dtype=np.float32)[:, None]
    lab[..., 1] = 5.0 * detail
    lab[..., 2] = 4.0 * np.roll(detail, 7, axis=0)
    return lab


def border_gap(lab: np.ndarray) -> float:
    return float((np.abs(lab[:, 0] - lab[:, -1]).mean() + np.abs(lab[0] - lab[-1]).mean()) / 2)


def test_periodic_component_has_no_seam_and_zero_mean_smooth_part():
    u = lab_image()[..., 0]
    p, s = periodic_smooth_split(u)
    gap_u = (np.abs(u[:, 0] - u[:, -1]).mean() + np.abs(u[0] - u[-1]).mean()) / 2
    gap_p = (np.abs(p[:, 0] - p[:, -1]).mean() + np.abs(p[0] - p[-1]).mean()) / 2
    assert gap_u > 5.0 and gap_p < 0.35 * gap_u
    assert abs(s.mean()) < 1e-6 and np.allclose(p + s, u)


def test_border_mask_is_one_on_borders_and_zero_inside():
    m = border_mask((100, 100), band=0.2)
    assert np.allclose(m[0], 1.0) and np.allclose(m[:, 0], 1.0) and np.allclose(m[-1], 1.0)
    assert np.allclose(m[30:70, 30:70], 0.0)
    assert (m >= 0).all() and (m <= 1.0 + 1e-9).all()


def test_make_seamless_closes_the_seam_and_leaves_the_interior_alone():
    lab = lab_image()
    out = make_seamless_lab(lab, strength=1.0, band=0.2)
    assert border_gap(out) < 0.35 * border_gap(lab)
    assert np.array_equal(out[24:72, 24:72], lab[24:72, 24:72])                  # miolo intacto (fora da faixa)
    assert abs(out[..., 0].mean() - lab[..., 0].mean()) < 1.0                    # brilho médio ~ igual


def test_make_seamless_strength_is_monotonic_and_zero_is_identity():
    lab = lab_image()
    assert np.array_equal(make_seamless_lab(lab, 0.0), lab)
    gaps = [border_gap(make_seamless_lab(lab, s)) for s in (0.0, 0.5, 1.0)]
    assert gaps[0] > gaps[1] > gaps[2]


def test_localized_fix_changes_brightness_less_than_global_moisan():
    lab = lab_image()
    local = make_seamless_lab(lab, 1.0, band=0.2)[..., 0]
    _, s = periodic_smooth_split(lab[..., 0])
    global_fix = lab[..., 0] - s
    assert np.abs(local - lab[..., 0]).mean() < 0.6 * np.abs(global_fix - lab[..., 0]).mean()


def test_remove_uneven_lighting_flattens_gradient_but_keeps_detail():
    rng = np.random.default_rng(1)
    detail = rng.normal(0.0, 3.0, (128, 128)).astype(np.float32)
    gradient = np.linspace(-15.0, 15.0, 128, dtype=np.float32)[None, :]
    lab = np.zeros((128, 128, 3), np.float32)
    lab[..., 0] = 50.0 + detail + gradient
    out = remove_uneven_lighting(lab, strength=1.0)
    col = lambda l: l[..., 0].mean(axis=0)  # noqa: E731
    assert np.ptp(col(out)) < 0.5 * np.ptp(col(lab))                             # gradiente caiu pela metade ou mais
    assert 0.9 < (out[..., 0] - col(out)[None, :]).std() / detail.std() < 1.1    # detalhe local preservado
    assert np.array_equal(remove_uneven_lighting(lab, 0.0), lab)


def test_pipeline_fix_seams_closes_seam_and_reports_it():
    rgb = np.clip(0.5 + 0.004 * lab_image(128)[..., :1].repeat(3, axis=2), 0, 1).astype(np.float32)
    before = process_image(rgb, None, Options(size=64, tileable=True, denoise=0.0, sharpen=0.0))
    fixed = process_image(rgb, None, Options(size=64, fix_seams=1.0, denoise=0.0, sharpen=0.0))
    assert any("--fix-seams" in w for w in before.report["warnings"])           # sugere a correção
    assert measure_seam(fixed.srgb).worst_ratio < 0.5 * measure_seam(before.srgb).worst_ratio
    assert fixed.report["filter"]["fix_seams"] == 1.0
    assert not any("não parece tileável" in w for w in fixed.report["warnings"])
