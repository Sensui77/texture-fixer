"""Pipeline completo e linha de comando em imagens sintéticas."""
import json

import numpy as np
from PIL import Image

from bench.degrade import power_law_field
from texture_fixer.cli import main
from texture_fixer.painterly import paint_cleanup
from texture_fixer.pipeline import Options, process_image


def synthetic_rgb(size: int = 128, seed: int = 0) -> np.ndarray:
    field = power_law_field(size, np.random.default_rng(seed))
    return np.clip(0.5 + 0.15 * np.stack([field, 0.8 * field, 0.6 * field], axis=-1), 0.0, 1.0).astype(np.float32)


def make_png(path, size: int = 128, seed: int = 0) -> None:
    Image.fromarray((synthetic_rgb(size, seed) * 255.0 + 0.5).astype(np.uint8)).save(path)


def test_low_confidence_warns_instead_of_guessing():
    flat = np.full((128, 128, 3), 0.5, dtype=np.float32)
    result = process_image(flat, None, Options(pow2_nearest=True))
    assert result.report["low_confidence"] is True
    assert any("Confiança baixa" in w for w in result.report["warnings"])
    assert result.report["final_size"] == {"width": 128, "height": 128}   # usou a entrada, não chutou


def test_default_output_is_continuous_tone():
    result = process_image(synthetic_rgb(128), None, Options(size=64))
    assert result.srgb.shape == (64, 64, 3)
    assert result.report["palette"] is None                 # sem paleta por padrão
    colors = np.unique((result.srgb * 255.0 + 0.5).astype(np.uint8).reshape(-1, 3), axis=0)
    assert len(colors) > 256                                # nada de paleta reduzida


def test_alpha_is_downscaled_with_the_image():
    rgb = np.random.default_rng(1).random((64, 64, 3)).astype(np.float32)
    alpha = np.ones((64, 64), dtype=np.float32)
    alpha[:, :32] = 0.0
    result = process_image(rgb, alpha, Options(size=16, paint=0.0))
    assert result.alpha.shape == (16, 16)
    assert result.alpha[:, :8].max() < 1e-3 and result.alpha[:, 8:].min() > 0.999


def test_tileable_mode_keeps_seam_low():
    result = process_image(synthetic_rgb(128, seed=2), None, Options(size=32, tileable=True))
    seam = result.report["seam"]
    assert seam["tileable_mode"] is True
    assert seam["after"]["x_ratio"] < 2.5 and seam["after"]["y_ratio"] < 2.5


def test_paint_cleanup_reduces_grain_and_can_be_disabled():
    rng = np.random.default_rng(3)
    clean = np.full((48, 48, 3), 0.5, dtype=np.float32)
    clean[:, 24:] = 0.8                                     # duas massas de cor com borda dura
    noisy = np.clip(clean + rng.normal(0.0, 0.03, clean.shape), 0.0, 1.0).astype(np.float32)
    painted = paint_cleanup(noisy, strength=0.6)
    assert np.abs(painted - clean).mean() < 0.6 * np.abs(noisy - clean).mean()   # menos grão
    assert painted[:, 30:].mean() - painted[:, :18].mean() > 0.25                # borda preservada
    assert np.array_equal(paint_cleanup(noisy, strength=0.0), noisy)


def test_cli_single_file(tmp_path):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    make_png(src)
    assert main([str(src), str(dst), "--size", "64", "--tileable", "--mipmaps", "--quiet"]) == 0
    with Image.open(dst) as im:
        assert im.size == (64, 64)
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    for key in ("effective_resolution", "final_size", "filter", "seam", "time_seconds", "warnings"):
        assert key in report
    assert report["final_size"] == {"width": 64, "height": 64}
    assert report["filter"]["downscale"] == "area"
    assert report["mipmap_levels"] == 6
    assert (tmp_path / "out_mip1.png").exists() and (tmp_path / "out_mip6.png").exists()


def test_cli_batch_mode(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    make_png(in_dir / "a.png", seed=1)
    make_png(in_dir / "b.png", seed=2)
    assert main([str(in_dir), str(out_dir), "--multiple-of", "16", "--colors", "16", "--quiet"]) == 0
    assert (out_dir / "a.png").exists() and (out_dir / "b.json").exists()
    summary = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert summary["processed"] == 2 and summary["failed"] == []
    assert summary["files"][0]["palette"]["colors"] <= 16


# ---- limpeza de IA, delight e fix-seams no pipeline ----------------------------------------

def test_new_defaults_do_not_blur_and_clean_by_default():
    opts = Options()
    assert opts.paint == 0.0 and opts.denoise > 0.0         # estilização desligada, limpeza ligada
    step = np.full((128, 128, 3), 0.3, dtype=np.float32)
    step[:, 64:] = 0.7
    out = process_image(step, None, Options(size=64)).srgb
    assert abs(out[:, 32] - out[:, 31]).mean() > 0.3        # a borda continua em ~1 texel (sem borrão)


def test_pipeline_beats_naive_downscale_on_ai_noise_and_reports_it():
    from bench.degrade import add_ai_noise, synthetic_references
    from texture_fixer.colorspace import delta_e76, srgb_to_lab
    import cv2
    ref = synthetic_references(64)["cobble"]
    noisy = add_ai_noise(cv2.resize(ref, (128, 128), interpolation=cv2.INTER_CUBIC), seed=7)
    result = process_image(noisy, None, Options(size=64, notch=False))
    naive = cv2.resize(noisy, (64, 64), interpolation=cv2.INTER_AREA)
    de = lambda a: float(delta_e76(srgb_to_lab(a), srgb_to_lab(ref)).mean())   # noqa: E731
    assert de(result.srgb) < 0.8 * de(naive)
    assert result.report["noise"]["applied"] and result.report["noise"]["nlm_h"] > 0.0
    assert "denoise" in result.report["timings"]


def test_denoise_zero_skips_the_stage():
    result = process_image(synthetic_rgb(64), None, Options(size=32, denoise=0.0))
    assert result.report["noise"] == {"applied": False}
    assert "denoise" not in result.report["timings"]


def test_big_reduction_with_alpha_still_works_with_denoise():
    rgb = np.random.default_rng(1).random((128, 128, 3)).astype(np.float32)
    alpha = np.ones((128, 128), dtype=np.float32)
    alpha[:, :64] = 0.0
    result = process_image(rgb, alpha, Options(size=16))      # fator 8 + alfa: sem a pré-redução
    assert result.srgb.shape == (16, 16, 3) and result.alpha.shape == (16, 16)
    assert result.alpha[:, :8].max() < 1e-3 and result.alpha[:, 8:].min() > 0.999


def test_cli_new_flags_end_up_in_the_report(tmp_path):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    make_png(src, size=128, seed=5)
    assert main([str(src), str(dst), "--size", "64", "--denoise", "0.7", "--despeckle", "0.3",
                 "--delight", "0.2", "--fix-seams", "--quiet"]) == 0
    flt = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))["filter"]
    assert flt["denoise"] == 0.7 and flt["despeckle"] == 0.3 and flt["delight"] == 0.2
    assert flt["fix_seams"] == 1.0 and flt["paint"] == 0.0     # --fix-seams sem valor = 1.0
    assert main([str(src), str(dst), "--size", "64", "--fix-seams", "0.4", "--quiet"]) == 0
    assert json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))["filter"]["fix_seams"] == 0.4
