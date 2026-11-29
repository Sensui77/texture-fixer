"""Módulo 5 - tamanho alvo, mipmaps e paleta opcional.

Por padrão a saída é RGB(A) de 8 bits SEM paleta e SEM dithering, para
manter o aspecto de ilustração suave. Paleta e dithering só entram quando
pedidos explicitamente.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .colorspace import lab_to_srgb, srgb_to_lab
from .downscale import area_matrix, resample
from .image_io import load_image

DITHER_MODES = ("none", "ordered", "fs")


def nearest_pow2(n: float) -> int:
    """Potência de dois mais próxima (em escala logarítmica)."""
    return 1 << max(0, int(round(float(np.log2(max(n, 1))))))


def floor_pow2(n: float) -> int:
    return 1 << max(0, int(np.floor(np.log2(max(n, 1)))))


def parse_size(text: str) -> int | tuple[int, int]:
    """"256" -> 256 (lado maior); "512x256" -> (largura, altura)."""
    parts = text.lower().split("x")
    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError(f"tamanho inválido: {text!r}")


def resolve_target_size(
    in_hw: tuple[int, int],
    size: int | tuple[int, int] | None = None,
    pow2_nearest: bool = False,
    multiple_of: int | None = None,
    base_hw: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Calcula (altura, largura) finais. Função pura; nunca amplia.

    size:         int = lado maior (mantém proporção) ou (largura, altura).
    base_hw:      ponto de partida quando `size` não é dado (ex.: resolução
                  efetiva estimada); o padrão é o tamanho de entrada.
    pow2_nearest: arredonda cada lado para a potência de dois mais próxima.
    multiple_of:  arredonda cada lado para um múltiplo (ex.: 16).
    """
    h, w = in_hw
    if isinstance(size, int):
        k = size / max(h, w)
        th, tw = max(1, round(h * k)), max(1, round(w * k))
    elif size is not None:
        tw, th = size
    else:
        th, tw = base_hw if base_hw is not None else (h, w)

    def fit(target: int, limit: int) -> int:
        if pow2_nearest:
            target = min(nearest_pow2(target), floor_pow2(limit))
        if multiple_of and multiple_of > 1:
            target = max(multiple_of, round(target / multiple_of) * multiple_of)
            cap = (limit // multiple_of) * multiple_of if limit >= multiple_of else limit
            return int(min(target, cap))
        return int(max(1, min(target, limit)))

    return fit(int(th), h), fit(int(tw), w)


def build_mipmaps(linear: np.ndarray, wrap: bool = False) -> list[np.ndarray]:
    """Cadeia de mipmaps (níveis 1..N) por média de área em luz linear."""
    levels: list[np.ndarray] = []
    cur = np.asarray(linear, dtype=np.float32)
    while max(cur.shape[:2]) > 1:
        cur = resample(cur, (max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)), area_matrix, wrap)
        levels.append(cur)
    return levels


def mip_path(out_path: str | Path, level: int) -> Path:
    p = Path(out_path)
    return p.with_name(f"{p.stem}_mip{level}{p.suffix}")


def _snap8(palette: np.ndarray) -> np.ndarray:
    """Arredonda as cores da paleta para valores exatos de 8 bits."""
    return (np.round(np.clip(palette, 0.0, 1.0) * 255.0) / 255.0).astype(np.float32)


def build_palette(srgb: np.ndarray, n_colors: int, seed: int = 0, max_samples: int = 40000) -> np.ndarray:
    """Paleta de N cores por k-means em CIELAB (determinístico para um seed)."""
    lab = srgb_to_lab(np.asarray(srgb, dtype=np.float32).reshape(-1, 3))
    if len(lab) > max_samples:
        lab = lab[np.random.default_rng(seed).choice(len(lab), max_samples, replace=False)]
    unique = np.unique(lab, axis=0)
    if len(unique) <= n_colors:
        return _snap8(lab_to_srgb(unique))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.05)
    _, _, centers = cv2.kmeans(np.ascontiguousarray(lab, dtype=np.float32), n_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return _snap8(lab_to_srgb(centers))


def load_palette(path: str | Path, max_colors: int = 256) -> np.ndarray:
    """Lê as cores únicas de uma imagem-paleta (reduz por k-means se passar do limite)."""
    rgb, _ = load_image(path)
    colors = np.unique(np.round(rgb.reshape(-1, 3) * 255.0).astype(np.uint8), axis=0).astype(np.float32) / 255.0
    return colors if len(colors) <= max_colors else build_palette(colors, max_colors)


def bayer_matrix(n: int = 8) -> np.ndarray:
    """Matriz de Bayer n x n normalizada para (-0.5, 0.5)."""
    m = np.zeros((1, 1), dtype=np.int64)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size - 0.5


def _floyd_steinberg(lab: np.ndarray, pal_lab: np.ndarray, strength: float) -> np.ndarray:
    """Difusão de erro em CIELAB. Laço em Python puro: lento em imagens grandes."""
    h, w = lab.shape[:2]
    work = lab.astype(np.float64).copy()
    pal = pal_lab.astype(np.float64)
    index = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            old = work[y, x]
            k = int(np.argmin(((pal - old) ** 2).sum(axis=1)))
            index[y, x] = k
            err = (old - pal[k]) * strength
            if x + 1 < w:
                work[y, x + 1] += err * (7 / 16)
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += err * (3 / 16)
                work[y + 1, x] += err * (5 / 16)
                if x + 1 < w:
                    work[y + 1, x + 1] += err * (1 / 16)
    return index


def apply_palette(srgb: np.ndarray, palette: np.ndarray, dither: str = "none", strength: float = 1.0) -> np.ndarray:
    """Mapeia cada pixel para a cor mais próxima da paleta (distância em CIELAB).

    dither: "none" (padrão), "ordered" (Bayer 8x8) ou "fs" (Floyd-Steinberg).
    """
    if dither not in DITHER_MODES:
        raise ValueError(f"dither desconhecido: {dither!r} (use um de {DITHER_MODES})")
    img = np.asarray(srgb, dtype=np.float32)
    pal = np.asarray(palette, dtype=np.float32).reshape(-1, 3)
    pal_lab = srgb_to_lab(pal)
    h, w = img.shape[:2]

    if dither == "fs":
        return pal[_floyd_steinberg(srgb_to_lab(img), pal_lab, strength)]

    if dither == "ordered" and len(pal) > 1:
        # Amplitude do limiar = distância média entre cores vizinhas da paleta.
        spread = float(cKDTree(pal).query(pal, k=2)[0][:, 1].mean())
        bayer = np.tile(bayer_matrix(8), (h // 8 + 1, w // 8 + 1))[:h, :w]
        img = np.clip(img + strength * spread * bayer[..., None].astype(np.float32), 0.0, 1.0)

    _, index = cKDTree(pal_lab).query(srgb_to_lab(img).reshape(-1, 3))
    return pal[index].reshape(h, w, 3)
