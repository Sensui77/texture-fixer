"""Módulo 3 - redução em luz linear (gama correto).

Todas as funções recebem e devolvem LUZ LINEAR, formato (H, W, C). Reduzir em
sRGB codificado escurece detalhes finos; por isso a conversão é feita fora
(ver `downscale_srgb`). Modos:

  * "area":    média exata por área de cobertura (caixa). Suave, sem halos.
  * "lanczos": Lanczos-3 com núcleo alargado pelo fator (antialias correto).
  * "edge":    preserva bordas. Inspirado em Kopf et al. 2013 ("Content-
               Adaptive Image Downscaling"), implementado do zero e bem mais
               simples: cada pixel de saída é a média de um núcleo bilateral
               (gaussiana espacial x gaussiana de cor) cuja cor central é
               re-estimada iterativamente, no estilo EM. Diferente do artigo,
               a forma espacial do núcleo é fixa (isotrópica).

Com wrap=True os núcleos enxergam a imagem como circular (equivale a um
padding "wrap"), o que mantém texturas tileáveis sem emenda.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter

from .colorspace import linear_to_srgb, lstar_to_y, luminance, srgb_to_linear, y_to_lstar

MODES = ("area", "lanczos", "edge")
MatrixFn = Callable[[int, int, bool], sparse.csr_matrix]


def _weights_matrix(idx: np.ndarray, weights: np.ndarray, n_in: int, wrap: bool) -> sparse.csr_matrix:
    """Monta a matriz esparsa (n_out x n_in) de reamostragem 1D.

    Índices fora da imagem dão a volta (wrap) ou são presos na borda; pesos
    que caem no mesmo pixel são somados pela conversão COO -> CSR.
    """
    weights = weights / weights.sum(axis=1, keepdims=True)
    idx = np.mod(idx, n_in) if wrap else np.clip(idx, 0, n_in - 1)
    rows = np.repeat(np.arange(idx.shape[0]), idx.shape[1])
    return sparse.coo_matrix((weights.ravel(), (rows, idx.ravel())), shape=(idx.shape[0], n_in)).tocsr()


def area_matrix(n_in: int, n_out: int, wrap: bool = False) -> sparse.csr_matrix:
    """Pesos = comprimento da interseção entre cada pixel de entrada e a área
    coberta por cada pixel de saída (exato também para fatores não inteiros)."""
    scale = n_in / n_out
    starts = np.arange(n_out) * scale
    ends = starts + scale
    taps = int(np.ceil(scale)) + 1
    idx = np.floor(starts).astype(np.int64)[:, None] + np.arange(taps)[None, :]
    overlap = np.clip(np.minimum(ends[:, None], idx + 1.0) - np.maximum(starts[:, None], idx), 0.0, None)
    return _weights_matrix(idx, overlap, n_in, wrap)


def _lanczos3(x: np.ndarray) -> np.ndarray:
    x = np.abs(x)
    return np.where(x < 3.0, np.sinc(x) * np.sinc(x / 3.0), 0.0)


def lanczos_matrix(n_in: int, n_out: int, wrap: bool = False) -> sparse.csr_matrix:
    """Lanczos-3 com suporte esticado pelo fator de redução (filtro passa-baixa)."""
    scale = n_in / n_out
    stretch = max(scale, 1.0)
    radius = 3.0 * stretch
    centers = (np.arange(n_out) + 0.5) * scale - 0.5      # centro em coordenadas de entrada
    taps = int(np.ceil(2.0 * radius)) + 1
    idx = np.floor(centers - radius).astype(np.int64)[:, None] + 1 + np.arange(taps)[None, :]
    return _weights_matrix(idx, _lanczos3((idx - centers[:, None]) / stretch), n_in, wrap)


def _apply_axis(img: np.ndarray, matrix: sparse.csr_matrix, axis: int) -> np.ndarray:
    moved = np.moveaxis(img, axis, 0)
    flat = np.ascontiguousarray(moved).reshape(moved.shape[0], -1)
    out = np.asarray(matrix @ flat).reshape((matrix.shape[0],) + moved.shape[1:])
    return np.moveaxis(out, 0, axis)


def resample(img: np.ndarray, out_hw: tuple[int, int], matrix_fn: MatrixFn, wrap: bool = False) -> np.ndarray:
    """Reamostragem separável (linhas, depois colunas) de uma imagem (H, W, C)."""
    h, w = img.shape[:2]
    out = _apply_axis(img, matrix_fn(h, out_hw[0], wrap), 0)
    out = _apply_axis(out, matrix_fn(w, out_hw[1], wrap), 1)
    return out.astype(np.float32)


def downscale_edge(
    linear: np.ndarray,
    out_hw: tuple[int, int],
    wrap: bool = False,
    sigma_range: float = 0.12,
    iterations: int = 3,
    max_ratio: float = 4.0,
) -> np.ndarray:
    """Redução que preserva bordas (núcleos bilaterais com cor re-estimada).

    sigma_range: tolerância de cor (em unidades perceptuais 0..1). Valores
        maiores aproximam o resultado de uma redução gaussiana comum.
    max_ratio: acima desse fator a imagem é pré-reduzida por área, para
        manter o custo (proporcional ao quadrado do fator) sob controle.
    """
    img = np.asarray(linear, dtype=np.float32)
    oh, ow = out_hw
    h, w = img.shape[:2]
    if h / oh > max_ratio or w / ow > max_ratio:
        mid = (min(h, int(round(oh * max_ratio))), min(w, int(round(ow * max_ratio))))
        img = resample(img, mid, area_matrix, wrap)
        h, w = mid
    sy, sx = h / oh, w / ow

    guide = np.cbrt(np.clip(img, 0.0, None))          # cor em escala ~perceptual
    est = resample(img, out_hw, area_matrix, wrap)    # palpite inicial: média por área

    def taps(n_in: int, n_out: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Índices de entrada e pesos espaciais 1D de cada pixel de saída."""
        centers = (np.arange(n_out) + 0.5) * scale - 0.5
        sigma = max(0.5 * scale, 0.5)
        radius = int(np.ceil(2.0 * sigma))
        pos = np.floor(centers).astype(np.int64)[None, :] + np.arange(-radius, radius + 2)[:, None]
        weight = np.exp(-0.5 * ((pos - centers[None, :]) / sigma) ** 2)
        return (np.mod(pos, n_in) if wrap else np.clip(pos, 0, n_in - 1)), weight

    iy, wy = taps(h, oh, sy)   # formato (deslocamentos, n_out)
    ix, wx = taps(w, ow, sx)
    inv2 = 1.0 / (2.0 * sigma_range ** 2)

    for _ in range(max(1, iterations)):
        g_est = np.cbrt(np.clip(est, 0.0, None))
        acc = np.zeros(est.shape, dtype=np.float64)
        wsum = np.zeros((oh, ow), dtype=np.float64)
        for a in range(iy.shape[0]):
            rows_lin = img[iy[a]]          # (oh, w, C)
            rows_gui = guide[iy[a]]
            for b in range(ix.shape[0]):
                diff = rows_gui[:, ix[b]] - g_est
                weight = wy[a][:, None] * wx[b][None, :] * np.exp(-inv2 * (diff * diff).mean(axis=-1))
                acc += weight[..., None] * rows_lin[:, ix[b]]
                wsum += weight
        ok = wsum[..., None] > 1e-12
        est = np.where(ok, acc / np.maximum(wsum, 1e-12)[..., None], est).astype(np.float32)
    return est


def downscale_linear(
    linear: np.ndarray,
    out_hw: tuple[int, int],
    mode: str = "area",
    wrap: bool = False,
    edge_sigma: float = 0.12,
    edge_iterations: int = 3,
) -> np.ndarray:
    """Reduz uma imagem em luz linear para (altura, largura) = out_hw."""
    if mode not in MODES:
        raise ValueError(f"modo desconhecido: {mode!r} (use um de {MODES})")
    img = np.asarray(linear, dtype=np.float32)
    squeeze = img.ndim == 2
    if squeeze:
        img = img[..., None]
    out_hw = (int(out_hw[0]), int(out_hw[1]))
    if out_hw == img.shape[:2]:
        out = img.copy()
    elif mode == "area":
        out = resample(img, out_hw, area_matrix, wrap)
    elif mode == "lanczos":
        out = np.clip(resample(img, out_hw, lanczos_matrix, wrap), 0.0, 1.0)  # corta o ringing
    else:
        out = downscale_edge(img, out_hw, wrap, edge_sigma, edge_iterations)
    return out[..., 0] if squeeze else out


def unsharp_luminance(linear: np.ndarray, amount: float = 0.3, sigma: float = 0.8, wrap: bool = False) -> np.ndarray:
    """Unsharp mask leve aplicado só na luminância.

    A máscara é calculada na claridade perceptual L* (halos claros e escuros
    ficam equilibrados) e o resultado volta como um ganho comum aos três
    canais lineares, o que preserva matiz e saturação.
    """
    img = np.asarray(linear, dtype=np.float32)
    if amount <= 0.0:
        return img.copy()
    y = luminance(img)
    lstar = y_to_lstar(y)
    blurred = gaussian_filter(lstar, sigma=sigma, mode="wrap" if wrap else "nearest")
    sharp = np.clip(lstar + amount * (lstar - blurred), 0.0, 100.0)
    ratio = (lstar_to_y(sharp) + 1e-4) / (y + 1e-4)
    return np.clip(img * ratio[..., None], 0.0, 1.0).astype(np.float32)


def downscale_srgb(
    srgb: np.ndarray,
    out_hw: tuple[int, int],
    mode: str = "area",
    wrap: bool = False,
    sharpen: float = 0.3,
    sharpen_sigma: float = 0.8,
) -> np.ndarray:
    """Atalho: sRGB -> linear -> redução -> unsharp na luminância -> sRGB."""
    linear = downscale_linear(srgb_to_linear(srgb), out_hw, mode, wrap)
    return linear_to_srgb(unsharp_luminance(linear, sharpen, sharpen_sigma, wrap))
