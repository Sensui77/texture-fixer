"""Texturas de referência sintéticas e degradações controladas (funções puras).

As degradações imitam o que acontece com uma textura gerada por IA: o
conteúdo real tem resolução baixa, mas o arquivo vem ampliado, com ruído,
compressão JPEG e uma grade periódica de 8 px.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from texture_fixer.image_io import to_uint8


def power_law_field(size: int, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    """Campo aleatório com espectro de amplitude ~ f^-beta (tileável, desvio 1)."""
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    spec = np.fft.fft2(rng.standard_normal((size, size))) * f ** (-beta)
    spec[0, 0] = 0.0
    field = np.fft.ifft2(spec).real
    return field / field.std()


def pink_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    """Textura orgânica colorida (terra/musgo) com detalhe até Nyquist."""
    base = power_law_field(size, rng)
    tint = np.array([0.50, 0.44, 0.34])
    chans = [tint[c] + 0.14 * (0.8 * base + 0.2 * power_law_field(size, rng)) for c in range(3)]
    return np.clip(np.stack(chans, axis=-1), 0.0, 1.0).astype(np.float32)


def cobble_texture(size: int, rng: np.random.Generator, n_cells: int = 60) -> np.ndarray:
    """Pedras chapadas com contorno escuro (células de Voronoi tileáveis)."""
    pts = rng.uniform(0, size, (n_cells, 2))
    shifts = np.array([[dy, dx] for dy in (-size, 0, size) for dx in (-size, 0, size)], dtype=np.float64)
    all_pts = (shifts[:, None, :] + pts[None, :, :]).reshape(-1, 2)
    yy, xx = np.mgrid[0:size, 0:size]
    dist, idx = cKDTree(all_pts).query(np.stack([yy.ravel(), xx.ravel()], axis=1).astype(np.float64), k=2)
    colors = np.array([0.46, 0.43, 0.39]) + rng.normal(0.0, 0.07, (n_cells, 3))
    img = colors[idx[:, 0] % n_cells]
    img[(dist[:, 1] - dist[:, 0]) < 1.5] *= 0.45                      # rejunte
    img *= 1.0 + 0.10 * power_law_field(size, rng).ravel()[:, None]   # sombreado leve
    return np.clip(img, 0.0, 1.0).reshape(size, size, 3).astype(np.float32)


def plank_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    """Tábuas horizontais de alturas aleatórias (bordas duras, anisotrópica)."""
    img = np.zeros((size, size, 3), dtype=np.float64)
    y = 0
    while y < size:
        height = int(rng.integers(max(2, size // 12), max(3, size // 6)))
        img[y:y + height] = np.array([0.42, 0.28, 0.17]) * rng.uniform(0.75, 1.25)
        img[y:y + 1] *= 0.5                                           # fresta entre tábuas
        x = int(rng.integers(0, size))
        img[y:y + height, x:x + 1] *= 0.5                             # emenda vertical
        y += height
    img *= 1.0 + 0.08 * power_law_field(size, rng)[..., None]
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def synthetic_references(size: int = 256, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"pink": pink_texture(size, rng), "cobble": cobble_texture(size, rng), "planks": plank_texture(size, rng)}


def blur_upscale(srgb: np.ndarray, factor: int = 2, sigma: float = 0.35, interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    """Blur gaussiano leve + ampliação: a resolução efetiva continua a original.

    Atenção: sigma maior que ~0.4 px já reduz a resolução efetiva (critério
    MTF50) abaixo do tamanho da referência.
    """
    blurred = gaussian_filter(np.asarray(srgb, dtype=np.float32), sigma=(sigma, sigma, 0), mode="nearest")
    h, w = blurred.shape[:2]
    return np.clip(cv2.resize(blurred, (w * factor, h * factor), interpolation=interpolation), 0.0, 1.0)


def jpeg_roundtrip(srgb: np.ndarray, quality: int = 75) -> np.ndarray:
    """Codifica e decodifica em JPEG (blocos de 8x8)."""
    bgr = np.ascontiguousarray(to_uint8(srgb)[..., ::-1])
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("falha ao codificar JPEG")
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]).astype(np.float32) / 255.0


def add_noise(srgb: np.ndarray, sigma: float = 0.02, seed: int = 0) -> np.ndarray:
    """Ruído gaussiano branco independente por canal."""
    rng = np.random.default_rng(seed)
    return np.clip(srgb + rng.normal(0.0, sigma, srgb.shape), 0.0, 1.0).astype(np.float32)


def add_ai_noise(
    srgb: np.ndarray, luma_sigma: float = 0.02, chroma_sigma: float = 0.03, grain: float = 0.01, blob: int = 2, seed: int = 0
) -> np.ndarray:
    """Ruído parecido com o de imagens de IA: manchas de croma e de luma de `blob` px + grão fino.

    O ruído é gerado em 1/blob da resolução e ampliado (bicúbico), então fica correlacionado
    espacialmente, como o que sobra de uma ampliação com ruído; estimadores de ruído branco o subestimam.
    """
    rng = np.random.default_rng(seed)
    h, w = srgb.shape[:2]

    def blobs(sigma: float) -> np.ndarray:
        small = rng.normal(0.0, sigma, (max(1, h // blob), max(1, w // blob), 3)).astype(np.float32)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    ycc = cv2.cvtColor(np.asarray(srgb, dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] += blobs(luma_sigma)[..., 0] + rng.normal(0.0, grain, (h, w)).astype(np.float32)
    ycc[..., 1] += blobs(chroma_sigma)[..., 1]
    ycc[..., 2] += blobs(chroma_sigma)[..., 2]
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)


def add_periodic_artifact(srgb: np.ndarray, period: int = 8, amplitude: float = 0.02, seed: int = 0) -> np.ndarray:
    """Soma um ladrilho aleatório de `period` px repetido (grade tipo VAE)."""
    rng = np.random.default_rng(seed)
    tile = rng.standard_normal((period, period))
    tile = (tile - tile.mean()) / np.abs(tile).max()
    h, w = srgb.shape[:2]
    pattern = np.tile(tile, (h // period + 1, w // period + 1))[:h, :w]
    return np.clip(srgb + amplitude * pattern[..., None], 0.0, 1.0).astype(np.float32)


def quantize8(srgb: np.ndarray) -> np.ndarray:
    """Simula a gravação em 8 bits."""
    return to_uint8(srgb).astype(np.float32) / 255.0
