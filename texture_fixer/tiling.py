"""Módulo 4 - texturas tileáveis: emenda, padding circular e período.

Medida de emenda: numa textura que repete sem costura, a última coluna
continua na primeira. Comparamos a diferença média entre bordas opostas com
a diferença média entre colunas vizinhas no interior da imagem:

    ratio = |borda A - borda B| / |vizinhos internos|

ratio ~ 1 significa "a borda é tão suave quanto o resto" (sem emenda
visível); valores bem maiores indicam costura. Por ser uma razão, a medida é
comparável antes e depois da redução.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .effective_resolution import _as_luma


@dataclass(frozen=True)
class SeamMeasure:
    x_seam: float       # diferença média esquerda<->direita (unidades sRGB 0..1)
    y_seam: float       # diferença média topo<->base
    x_interior: float   # diferença média entre colunas vizinhas
    y_interior: float   # diferença média entre linhas vizinhas
    x_ratio: float
    y_ratio: float

    @property
    def worst_ratio(self) -> float:
        return max(self.x_ratio, self.y_ratio)

    def to_dict(self) -> dict:
        return {k: round(v, 5) for k, v in asdict(self).items()}


def measure_seam(srgb: np.ndarray) -> SeamMeasure:
    """Mede a emenda entre bordas opostas (função pura)."""
    img = np.asarray(srgb, dtype=np.float64)
    if img.ndim == 2:
        img = img[..., None]
    x_seam = float(np.abs(img[:, 0] - img[:, -1]).mean())
    y_seam = float(np.abs(img[0] - img[-1]).mean())
    x_int = float(np.abs(np.diff(img, axis=1)).mean()) if img.shape[1] > 1 else 0.0
    y_int = float(np.abs(np.diff(img, axis=0)).mean()) if img.shape[0] > 1 else 0.0
    return SeamMeasure(x_seam, y_seam, x_int, y_int, x_seam / max(x_int, 1e-6), y_seam / max(y_int, 1e-6))


def pad_image(img: np.ndarray, pad: int, wrap: bool) -> np.ndarray:
    """Padding circular (wrap) para texturas tileáveis; espelhado caso contrário."""
    pad = int(min(pad, img.shape[0] - 1, img.shape[1] - 1))
    if pad <= 0:
        return img
    widths = ((pad, pad), (pad, pad)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, widths, mode="wrap" if wrap else "reflect")


def crop_padding(img: np.ndarray, original_hw: tuple[int, int]) -> np.ndarray:
    """Desfaz `pad_image`, devolvendo o miolo com o tamanho original."""
    pad_y = (img.shape[0] - original_hw[0]) // 2
    pad_x = (img.shape[1] - original_hw[1]) // 2
    return img[pad_y:pad_y + original_hw[0], pad_x:pad_x + original_hw[1]]


def axis_autocorrelation(lum: np.ndarray, axis: int) -> np.ndarray:
    """Autocorrelação normalizada ao longo de `axis`, média entre as linhas.

    Usa FFT com zero-padding (correlação linear, não circular) e o estimador
    não enviesado (divide pelo número de produtos de cada defasagem), de modo
    que uma repetição exata dá valor ~1 mesmo se a imagem não contiver um
    número inteiro de períodos.
    """
    x = np.asarray(lum, dtype=np.float64)
    x = np.moveaxis(x - x.mean(), axis, -1)
    n = x.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.abs(np.fft.rfft(x, nfft, axis=-1)) ** 2
    ac = np.fft.irfft(spec, nfft, axis=-1)[..., :n].sum(axis=0)
    ac = ac / (n - np.arange(n))
    return ac / ac[0] if ac[0] > 1e-12 else np.zeros(n)


def detect_period(lum: np.ndarray, axis: int, min_period: int = 8, threshold: float = 0.7) -> tuple[int | None, float]:
    """Menor defasagem em que a autocorrelação tem um pico forte.

    Devolve (período ou None, valor do pico). Só defasagens até metade do
    tamanho são consideradas: é preciso ver ao menos duas repetições.
    """
    ac = axis_autocorrelation(lum, axis)
    hi = len(ac) // 2
    if hi <= min_period + 1:
        return None, 0.0
    lags = np.arange(min_period, hi + 1)
    vals = ac[lags]
    peaks = (vals >= ac[lags - 1]) & (vals >= ac[lags + 1]) & (vals >= threshold)
    if not peaks.any():
        return None, float(vals.max())
    best = float(vals[peaks].max())
    # Múltiplos do período também dão pico ~1: fica com o menor deles.
    first = int(lags[peaks & (vals >= 0.95 * best)][0])
    return first, float(ac[first])


@dataclass(frozen=True)
class TilePeriod:
    x: int | None      # período horizontal em pixels (None = não repete)
    y: int | None      # período vertical em pixels
    x_score: float     # autocorrelação no período (0..1)
    y_score: float

    @property
    def found(self) -> bool:
        return self.x is not None or self.y is not None

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "x_score": round(self.x_score, 3), "y_score": round(self.y_score, 3)}


def detect_tile_period(image: np.ndarray, min_period: int = 8, threshold: float = 0.7) -> TilePeriod:
    """Detecta o período de repetição em cada eixo de uma imagem sRGB ou luma."""
    lum = _as_luma(image)
    px, sx = detect_period(lum, axis=1, min_period=min_period, threshold=threshold)
    py, sy = detect_period(lum, axis=0, min_period=min_period, threshold=threshold)
    return TilePeriod(px, py, sx, sy)


def crop_single_tile(img: np.ndarray, period: TilePeriod) -> np.ndarray:
    """Recorta um único tile a partir do canto superior esquerdo.

    Qualquer janela com exatamente um período de um sinal periódico é
    tileável, então não é preciso procurar um deslocamento especial.
    """
    h, w = img.shape[:2]
    return img[: period.y or h, : period.x or w].copy()
