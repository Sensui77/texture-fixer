"""Módulo extra - fechar a emenda de uma textura que NÃO foi gerada tileável.

Base: decomposição "periódica + suave" de Moisan (2011). Uma imagem u é
separada em u = p + s, onde p é periódica (suas bordas opostas casam) e s é
uma componente suave que concentra as descontinuidades das bordas. Basta
resolver uma equação de Poisson por FFT, cuja fonte são os saltos entre
bordas opostas.

Problema da versão pura: s é uma rampa que se estende pela imagem inteira, então
um simples `u - s` desloca o brilho de um lado a outro do tile e aparece como
uma faixa clara/escura quando a textura se repete. Aqui a correção é
*localizada*: `s` é multiplicada por uma máscara que vale 1 nas bordas (onde a
emenda está) e cai em cosseno até 0 a `band` do lado de dentro. O miolo da
textura não é alterado; a emenda fecha por completo; e a correção se espalha
numa faixa larga, suave demais para ser percebida como costura.
"""
from __future__ import annotations

import numpy as np


def periodic_smooth_split(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decomposição de Moisan de um canal (H, W): devolve (periódica p, suave s)."""
    u = np.asarray(channel, dtype=np.float64)
    h, w = u.shape
    jump = np.zeros_like(u)
    # Fonte da equação: saltos entre bordas opostas (somam nos cantos).
    jump[0, :] += u[-1, :] - u[0, :]
    jump[-1, :] += u[0, :] - u[-1, :]
    jump[:, 0] += u[:, -1] - u[:, 0]
    jump[:, -1] += u[:, 0] - u[:, -1]
    q = np.arange(h)[:, None]
    r = np.arange(w)[None, :]
    denom = 2.0 * np.cos(2.0 * np.pi * q / h) + 2.0 * np.cos(2.0 * np.pi * r / w) - 4.0
    denom[0, 0] = 1.0
    spectrum = np.fft.fft2(jump) / denom
    spectrum[0, 0] = 0.0                      # a média de s é zero: não muda o brilho médio
    smooth = np.real(np.fft.ifft2(spectrum))
    return u - smooth, smooth


def border_mask(hw: tuple[int, int], band: float) -> np.ndarray:
    """Máscara 1 nas bordas e 0 a `band` (fração do lado) para dentro, em cosseno."""
    h, w = hw

    def axis_weight(n: int) -> np.ndarray:
        width = max(1.0, float(band) * n)
        d = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float64)
        t = np.clip(d / width, 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * t))

    wy, wx = axis_weight(h)[:, None], axis_weight(w)[None, :]
    return 1.0 - (1.0 - wy) * (1.0 - wx)      # cantos e as duas bordas valem 1


def make_seamless_lab(lab: np.ndarray, strength: float = 1.0, band: float = 0.2) -> np.ndarray:
    """Fecha a emenda de uma imagem em CIELAB (função pura).

    strength em [0, 1]: 1 fecha a emenda por completo; valores menores fecham
    parte dela (e alteram menos o brilho perto da borda). `band` é a largura da
    faixa corrigida, como fração do lado (0.2 = 20%).
    """
    s = float(np.clip(strength, 0.0, 1.0))
    img = np.asarray(lab, dtype=np.float32)
    if s <= 0.0:
        return img.copy()
    mask = border_mask(img.shape[:2], band)
    out = img.copy()
    for c in range(img.shape[2]):
        _, smooth = periodic_smooth_split(img[..., c])
        out[..., c] = img[..., c] - s * mask * smooth.astype(np.float32)
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out
