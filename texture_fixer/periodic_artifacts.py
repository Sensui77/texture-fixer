"""Módulo 2 - artefatos periódicos (grade de VAE, blocos JPEG) e filtro notch.

Decodificadores VAE e a compressão JPEG trabalham em blocos de 8 (ou 16)
pixels e deixam uma grade sutil. No espectro ela aparece como picos MUITO
estreitos em 1/8 e 1/16 ciclo/pixel e seus harmônicos. Medimos a proeminência
de cada pico contra a mediana da vizinhança espectral; se ele se destacar, é
artefato (textura real tem espectro suave, sem linhas finas).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .effective_resolution import _as_luma, axis_power_spectrum


@dataclass(frozen=True)
class Peak:
    axis: str             # "x" (periodicidade horizontal) ou "y"
    nominal: str          # frequência alvo, ex.: "1/8"
    frequency: float      # frequência medida (ciclos/pixel)
    period_px: float      # 1 / frequência
    prominence_db: float  # quanto o pico passa da vizinhança, em dB
    detected: bool


@dataclass(frozen=True)
class ArtifactReport:
    peaks: tuple[Peak, ...]

    @property
    def detected(self) -> bool:
        return any(p.detected for p in self.peaks)

    def to_dict(self) -> dict:
        found = [asdict(p) for p in self.peaks if p.detected]
        strongest = max((p.prominence_db for p in self.peaks), default=0.0)
        return {"detected": self.detected, "strongest_db": round(strongest, 2), "peaks": found}


def target_frequencies(periods: tuple[int, ...] = (8, 16)) -> dict[float, str]:
    """Fundamentais e harmônicos (abaixo de Nyquist) de cada período."""
    out: dict[float, str] = {}
    for period in sorted(periods):
        for harmonic in range(1, (period + 1) // 2):
            key = round(harmonic / period, 6)
            out.setdefault(key, f"{harmonic}/{period}")
    return out


def _peak_prominence(freqs: np.ndarray, logp: np.ndarray, f0: float) -> tuple[float, float, float]:
    """Mede o pico perto de f0. Devolve (proeminência dB, frequência, dispersão dB)."""
    n = len(freqs)
    k0 = int(round(f0 / freqs[0])) - 1            # freqs[k] = (k + 1) / tamanho
    lo, hi = max(k0 - 1, 0), min(k0 + 1, n - 1)
    k = lo + int(np.argmax(logp[lo:hi + 1]))      # tolera f0 entre duas faixas
    half, guard = max(8, n // 32), 3              # vizinhança e zona de guarda (janela de Hann)
    idx = np.r_[max(k - half, 0):max(k - guard, 0), min(k + guard + 1, n):min(k + half + 1, n)]
    if idx.size < 4:
        return 0.0, float(freqs[k]), 0.0
    base = float(np.median(logp[idx]))
    spread = 1.4826 * float(np.median(np.abs(logp[idx] - base)))
    return 10.0 * (float(logp[k]) - base), float(freqs[k]), 10.0 * spread


def detect_periodic_artifacts(
    image: np.ndarray,
    periods: tuple[int, ...] = (8, 16),
    min_prominence_db: float = 6.0,
) -> ArtifactReport:
    """Procura picos estreitos nas frequências-alvo, em x e em y."""
    lum = _as_luma(image)
    targets = target_frequencies(periods)
    peaks: list[Peak] = []
    for axis, name in ((1, "x"), (0, "y")):
        if lum.shape[axis] < 64:
            continue
        freqs, power = axis_power_spectrum(lum, axis)
        logp = np.log10(np.maximum(power, max(float(power.max()), 1e-30) * 1e-14))
        for f0, label in targets.items():
            prom, freq, spread = _peak_prominence(freqs, logp, f0)
            hit = prom >= min_prominence_db and prom >= 4.0 * spread
            peaks.append(Peak(name, label, round(freq, 6), round(1.0 / freq, 3), round(prom, 2), bool(hit)))
    return ArtifactReport(tuple(peaks))


def notch_filter(
    srgb: np.ndarray,
    peaks: tuple[Peak, ...] | list[Peak],
    width_bins: float = 1.5,
    strength: float = 1.0,
) -> np.ndarray:
    """Atenua os picos detectados até o nível da vizinhança (função pura).

    O notch é uma linha gaussiana estreita em |fx| = f0 (ou |fy| = f0). Em
    vez de zerar a faixa, o ganho no centro é 10^(-proeminência/20), o que
    devolve o pico ao nível do espectro ao redor e evita abrir um "buraco".
    Opera nos canais sRGB, que é o domínio em que JPEG/VAE geram a grade.
    """
    img = np.asarray(srgb, dtype=np.float32)
    h, w = img.shape[:2]
    fx = np.fft.rfftfreq(w)
    fy = np.abs(np.fft.fftfreq(h))
    gain_x = np.ones_like(fx)
    gain_y = np.ones_like(fy)
    touched = False
    for p in peaks:
        if not p.detected:
            continue
        depth = float(np.clip(strength, 0.0, 1.0)) * (1.0 - 10.0 ** (-p.prominence_db / 20.0))
        if p.axis == "x":
            gain_x *= 1.0 - depth * np.exp(-0.5 * ((fx - p.frequency) / (width_bins / w)) ** 2)
        else:
            gain_y *= 1.0 - depth * np.exp(-0.5 * ((fy - p.frequency) / (width_bins / h)) ** 2)
        touched = True
    if not touched:
        return img.copy()
    gain = gain_y[:, None] * gain_x[None, :]
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = np.fft.irfft2(np.fft.rfft2(img[..., c]) * gain, s=(h, w))
    return np.clip(out, 0.0, 1.0)
