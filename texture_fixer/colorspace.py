"""Conversões de cor. Todas as funções são puras e trabalham com float.

Convenções usadas no projeto inteiro:
  * "srgb"   -> valores codificados com gama sRGB, em [0, 1]
  * "linear" -> luz linear (mesmas primárias sRGB), em [0, 1]
  * "lab"    -> CIELAB com branco D65 (L em 0..100)
Imagens têm formato (altura, largura, 3).
"""
from __future__ import annotations

import numpy as np

# Matriz sRGB linear -> XYZ (D65). A linha do meio é a luminância relativa Y.
_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ2RGB = np.linalg.inv(_RGB2XYZ)
_WHITE = _RGB2XYZ.sum(axis=1)  # XYZ do branco (1, 1, 1)
LUMA_WEIGHTS = _RGB2XYZ[1].astype(np.float32)

_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Remove a curva gama sRGB (decodifica para luz linear)."""
    s = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Aplica a curva gama sRGB. Valores fora de [0, 1] são cortados."""
    v = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Soma ponderada Rec.709 dos canais.

    Com entrada linear devolve a luminância relativa Y; com entrada sRGB
    devolve o "luma" (perceptual), que é o que usamos nas análises espectrais.
    """
    return (np.asarray(rgb, dtype=np.float32)[..., :3] @ LUMA_WEIGHTS).astype(np.float32)


def y_to_lstar(y: np.ndarray) -> np.ndarray:
    """Luminância relativa Y (0..1) -> claridade perceptual L* (0..100)."""
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, None)
    f = np.where(y > _EPS, np.cbrt(y), (_KAPPA * y + 16.0) / 116.0)
    return (116.0 * f - 16.0).astype(np.float32)


def lstar_to_y(lstar: np.ndarray) -> np.ndarray:
    """Inversa de `y_to_lstar`."""
    L = np.asarray(lstar, dtype=np.float64)
    f = (L + 16.0) / 116.0
    return np.where(L > _KAPPA * _EPS, f ** 3, L / _KAPPA).astype(np.float32)


def linear_to_lab(linear: np.ndarray) -> np.ndarray:
    """Luz linear -> CIELAB (D65)."""
    xyz = (np.asarray(linear, dtype=np.float64)[..., :3] @ _RGB2XYZ.T) / _WHITE
    xyz = np.clip(xyz, 0.0, None)
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_linear(lab: np.ndarray) -> np.ndarray:
    """CIELAB (D65) -> luz linear (pode sair levemente fora de [0, 1])."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    f3 = f ** 3
    xyz = np.where(f3 > _EPS, f3, (116.0 * f - 16.0) / _KAPPA) * _WHITE
    return (xyz @ _XYZ2RGB.T).astype(np.float32)


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    return linear_to_lab(srgb_to_linear(srgb))


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    return linear_to_srgb(lab_to_linear(lab))


def delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Diferença de cor CIE76 (distância euclidiana em CIELAB), por pixel."""
    d = np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)
    return np.sqrt((d * d).sum(axis=-1)).astype(np.float32)
