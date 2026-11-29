"""Módulo 1 - resolução efetiva pelo espectro de potência.

Ideia: imagens naturais/ilustradas têm espectro de potência que cai como uma
lei de potência, P(f) ~ f^-alfa. Uma imagem ampliada, borrada ou afogada em
ruído se afasta dessa lei a partir de certa frequência:

  * "lowpass":     falta energia (ampliação/blur). O corte é a frequência em
                   que o espectro fica 0,6 dex (~6 dB, equivalente a MTF50)
                   abaixo da lei ajustada nas baixas frequências.
  * "noise_floor": sobra energia plana (ruído). O corte é o ponto em que a
                   lei ajustada cruza o piso de ruído medido na cauda.
  * "native":      o espectro segue a lei até Nyquist (0,5 ciclo/px).

A análise é feita separadamente por eixo (espectros 1D médios de linhas e de
colunas) e também no perfil radial do espectro 2D. Cada estimativa vem com
um índice de confiança em [0, 1]; quando ele é baixo, quem chama deve avisar
o usuário em vez de confiar no número.

Limitação conhecida: ampliação "nearest" deixa réplicas espectrais fortes e
pode ser classificada como "native".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .colorspace import luminance

NYQUIST = 0.5        # ciclos por pixel
MISSING_DEX = 0.6    # déficit (log10) que caracteriza perda de detalhe
EXCESS_DEX = 0.5     # excesso (log10) que caracteriza piso de ruído
FLAT_SLOPE = 0.75    # |inclinação| máxima (log-log) para a cauda contar como plana
MIN_SIZE = 64        # abaixo disso não há faixas suficientes para estimar


@dataclass(frozen=True)
class AxisEstimate:
    """Estimativa para um eixo (ou para o perfil radial)."""

    size: int             # tamanho nominal em pixels
    cutoff: float         # frequência de corte em ciclos/pixel (máx. 0,5)
    scale: float          # cutoff / Nyquist (1.0 = resolução nominal aproveitada)
    effective_size: int   # size * scale
    confidence: float     # 0..1
    regime: str           # "native" | "lowpass" | "noise_floor" | "unknown"
    slope: float          # expoente ajustado da lei de potência (negativo)


@dataclass(frozen=True)
class ResolutionEstimate:
    x: AxisEstimate       # detalhe horizontal (largura)
    y: AxisEstimate       # detalhe vertical (altura)
    radial: AxisEstimate  # perfil radial isotrópico (referência)

    @property
    def confidence(self) -> float:
        return min(self.x.confidence, self.y.confidence)

    @property
    def effective_hw(self) -> tuple[int, int]:
        return self.y.effective_size, self.x.effective_size

    def to_dict(self) -> dict:
        d = asdict(self)
        d["effective_width"] = self.x.effective_size
        d["effective_height"] = self.y.effective_size
        d["confidence"] = round(self.confidence, 3)
        return d


def _as_luma(image: np.ndarray) -> np.ndarray:
    """Aceita (H, W) ou (H, W, 3) e devolve o luma em float64."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = luminance(arr)
    return arr.astype(np.float64)


def axis_power_spectrum(lum: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Espectro de potência 1D médio ao longo de `axis` (1 = x, 0 = y).

    Cada linha (ou coluna) recebe janela de Hann e FFT real; a potência é
    promediada entre as linhas. Devolve (frequências em ciclos/px, potência),
    sem a componente DC. Ruído branco de variância v dá potência ~v em toda a
    banda, o que facilita interpretar o piso de ruído.
    """
    x = np.asarray(lum, dtype=np.float64)
    x = x - x.mean(axis=axis, keepdims=True)
    n = x.shape[axis]
    win = np.hanning(n)
    shape = [1, 1]
    shape[axis] = n
    spec = np.abs(np.fft.rfft(x * win.reshape(shape), axis=axis)) ** 2
    power = spec.mean(axis=1 - axis) / (win ** 2).sum()
    return np.fft.rfftfreq(n)[1:], power[1:]


def radial_power_spectrum(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perfil radial (média em anéis) do espectro de potência 2D."""
    x = np.asarray(lum, dtype=np.float64)
    x = x - x.mean()
    h, w = x.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    p2 = np.abs(np.fft.fft2(x * win)) ** 2 / (win ** 2).sum()
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    n = min(h, w)
    nbins = n // 2
    ring = np.rint(np.sqrt(fx ** 2 + fy ** 2) * n).astype(np.int64)  # anel k <-> k/n ciclos/px
    valid = (ring >= 1) & (ring <= nbins)
    sums = np.bincount(ring[valid], weights=p2[valid], minlength=nbins + 1)
    counts = np.bincount(ring[valid], minlength=nbins + 1)
    return np.arange(1, nbins + 1) / n, sums[1:] / np.maximum(counts[1:], 1)


def _smooth_log(power: np.ndarray) -> np.ndarray:
    """log10 da potência, com mediana (remove picos estreitos) + média curta."""
    logp = np.log10(np.maximum(power, power.max() * 1e-14))
    logp = median_filter(logp, size=5, mode="nearest")
    return uniform_filter1d(logp, size=3, mode="nearest")


def _fit_power_law(
    freqs: np.ndarray, logp: np.ndarray, f_lo: float, f_hi: float
) -> tuple[float, float, float, int] | None:
    """Ajusta log10 P = slope * log10 f + intercept na faixa [f_lo, f_hi]."""
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if int(mask.sum()) < 4:
        return None
    lf = np.log10(freqs[mask])
    slope, intercept = np.polyfit(lf, logp[mask], 1)
    resid = logp[mask] - (slope * lf + intercept)
    return float(slope), float(intercept), float(resid.std()), int(mask.sum())


def _first_persistent(flags: np.ndarray, start: int, run: int) -> int | None:
    """Primeiro índice >= start em que `flags` vale e segue valendo em >= 80%
    das `run` faixas seguintes (evita disparar com um pico isolado)."""
    csum = np.concatenate([[0], np.cumsum(flags)])
    for k in range(start, len(flags) - run + 1):
        if flags[k] and csum[k + run] - csum[k] >= 0.8 * run:
            return k
    return None


def _unknown(size: int) -> AxisEstimate:
    return AxisEstimate(size, NYQUIST, 1.0, size, 0.0, "unknown", 0.0)


def estimate_axis(freqs: np.ndarray, power: np.ndarray, size: int) -> AxisEstimate:
    """Estima corte e confiança a partir de um espectro 1D (função pura)."""
    if size < MIN_SIZE or power.size < 16 or float(power.max()) <= 1e-14:
        return _unknown(size)  # imagem pequena demais ou sem variação

    logp = _smooth_log(power)
    logf = np.log10(freqs)
    f_lo = max(0.01, 3.0 / size)
    f_hi = 0.06                       # faixa inicial segura até ampliações de 8x
    run = max(3, len(freqs) // 25)
    start = int(np.searchsorted(freqs, f_lo))
    tail = slice(int(len(freqs) * 0.8), None)

    estimate = _unknown(size)
    for _ in range(3):
        fit = _fit_power_law(freqs, logp, f_lo, f_hi)
        if fit is None:
            return _unknown(size)
        slope, intercept, resid, nfit = fit
        deficit = (slope * logf + intercept) - logp   # > 0: falta energia

        k_miss = _first_persistent(deficit > MISSING_DEX, start, run)
        k_exc = _first_persistent(deficit < -EXCESS_DEX, start, run)
        penalty = 1.0

        if k_miss is not None and (k_exc is None or k_miss < k_exc):
            regime, cutoff = "lowpass", float(freqs[k_miss])
            sep = 0.5 + (float(np.median(deficit[k_miss:])) - MISSING_DEX)
        elif k_exc is not None:
            floor = float(np.median(logp[k_exc:]))
            tail_slope = np.polyfit(logf[k_exc:], logp[k_exc:], 1)[0] if len(freqs) - k_exc >= 4 else 0.0
            sep = 0.5 + (-float(np.median(deficit[k_exc:])) - EXCESS_DEX)
            if abs(tail_slope) <= FLAT_SLOPE and slope < -0.2:
                # Cauda plana acima da lei: piso de ruído. Corte = cruzamento.
                regime = "noise_floor"
                cross = 10.0 ** ((floor - intercept) / slope)
                cutoff = float(np.clip(cross, freqs[0], freqs[k_exc]))
            else:
                # Excesso não plano: provavelmente detalhe fino real.
                regime, cutoff, penalty = "native", NYQUIST, 0.5
        else:
            regime, cutoff = "native", NYQUIST
            d_tail = float(np.median(deficit[tail]))
            sep = min(MISSING_DEX - d_tail, EXCESS_DEX + d_tail) / 0.3

        confidence = penalty * min(
            float(np.clip(1.0 - resid / 0.4, 0.0, 1.0)),   # qualidade do ajuste
            float(np.clip(nfit / 10.0, 0.0, 1.0)),         # faixas usadas no ajuste
            float(np.clip(sep, 0.0, 1.0)),                 # folga em relação aos limiares
            float(np.clip(cutoff / 0.08, 0.0, 1.0)),       # corte muito baixo = ajuste frágil
        )
        scale = cutoff / NYQUIST
        estimate = AxisEstimate(
            size=size,
            cutoff=round(cutoff, 5),
            scale=round(scale, 4),
            effective_size=max(1, int(round(size * scale))),
            confidence=round(confidence, 3),
            regime=regime,
            slope=round(slope, 3),
        )
        # Refina: com o corte conhecido dá para ajustar a lei numa faixa maior.
        new_hi = float(np.clip(0.6 * cutoff, 0.06, 0.25))
        if abs(new_hi - f_hi) < 1e-3:
            break
        f_hi = new_hi
    return estimate


def estimate_effective_resolution(image: np.ndarray) -> ResolutionEstimate:
    """Estima a resolução efetiva de uma imagem sRGB (H, W, 3) ou luma (H, W)."""
    lum = _as_luma(image)
    h, w = lum.shape
    fx, px = axis_power_spectrum(lum, axis=1)
    fy, py = axis_power_spectrum(lum, axis=0)
    fr, pr = radial_power_spectrum(lum)
    return ResolutionEstimate(
        x=estimate_axis(fx, px, w),
        y=estimate_axis(fy, py, h),
        radial=estimate_axis(fr, pr, min(h, w)),
    )
