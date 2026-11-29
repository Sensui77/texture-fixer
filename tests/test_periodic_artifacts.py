"""Detecção de grade periódica e filtro notch."""
import numpy as np

from bench.degrade import power_law_field
from texture_fixer.periodic_artifacts import detect_periodic_artifacts, notch_filter, target_frequencies


def base(size: int = 512, seed: int = 1) -> np.ndarray:
    return np.clip(0.5 + 0.12 * power_law_field(size, np.random.default_rng(seed)), 0.0, 1.0)


def with_grid(img: np.ndarray, period: int = 8, amplitude: float = 0.06) -> np.ndarray:
    """Soma uma linha vertical a cada `period` pixels (periodicidade em x)."""
    out = img.copy()
    out[:, ::period] += amplitude
    return out


def test_target_frequencies_cover_fundamentals():
    targets = target_frequencies((8, 16))
    assert 0.125 in targets and 0.0625 in targets
    assert all(0.0 < f < 0.5 for f in targets)


def test_clean_image_has_no_peaks():
    assert not detect_periodic_artifacts(base()).detected


def test_grid_is_detected_on_the_right_axis():
    report = detect_periodic_artifacts(with_grid(base()))
    hits = [p for p in report.peaks if p.detected]
    assert hits and all(p.axis == "x" for p in hits)
    assert any(abs(p.frequency - 0.125) < 0.004 for p in hits)


def test_notch_brings_peak_down():
    img = np.repeat(with_grid(base())[..., None], 3, axis=2).astype(np.float32)
    report = detect_periodic_artifacts(img)
    assert report.detected
    cleaned = notch_filter(img, report.peaks)
    assert cleaned.shape == img.shape
    before = max(p.prominence_db for p in report.peaks)
    after = max(p.prominence_db for p in detect_periodic_artifacts(cleaned).peaks if p.axis == "x")
    assert after < 0.5 * before


def test_notch_without_detections_is_identity():
    img = np.repeat(base(128)[..., None], 3, axis=2).astype(np.float32)
    assert np.array_equal(notch_filter(img, []), img)
