"""Módulo extra - estilização "pintada à mão" e correção de iluminação (sem redes neurais).

ATENÇÃO: `paint_cleanup` é uma estilização forte (bilateral + Kuwahara) e BORRA
detalhe fino. Para limpar os pixels errados da IA sem borrar, use `denoise.py`;
aqui o `paint` fica desligado por padrão e serve para quem quer o visual de guache.


Texturas pintadas (Factorio, WoW, Diablo) têm massas de cor limpas, degradês
suaves e bordas definidas, sem o micro-ruído e a "granulação nervosa" típicos
de imagens geradas por IA. Este módulo aproxima esse aspecto com filtros
clássicos, aplicados no tamanho final (em texels) e em CIELAB:

  1. bilateral iterado: remove grão e manchas de croma preservando bordas;
  2. Kuwahara suave: mistura as médias de 4 quadrantes dando mais peso ao
     quadrante mais uniforme, o que cria pinceladas chapadas com borda firme;
  3. contraste local (opcional): reforça volumes em escala média.

Nada aqui reduz paleta nem faz dithering: o resultado continua contínuo.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from .colorspace import lab_to_srgb, srgb_to_lab
from .tiling import crop_padding, pad_image


def bilateral_lab(
    lab: np.ndarray, sigma_color: float, sigma_space: float, iterations: int = 1, wrap: bool = False
) -> np.ndarray:
    """Filtro bilateral em CIELAB, repetido `iterations` vezes.

    O padding é feito à mão (wrap ou espelhado) porque o OpenCV não aceita
    borda circular em todos os filtros.
    """
    out = np.asarray(lab, dtype=np.float32)
    h, w = out.shape[:2]
    pad = int(np.ceil(3.0 * sigma_space)) + 1
    for _ in range(max(1, iterations)):
        padded = np.ascontiguousarray(pad_image(out, pad, wrap))
        out = crop_padding(cv2.bilateralFilter(padded, -1, float(sigma_color), float(sigma_space)), (h, w))
    return np.ascontiguousarray(out)


def soft_kuwahara(lab: np.ndarray, radius: int = 2, sharpness: float = 8.0, wrap: bool = False) -> np.ndarray:
    """Kuwahara generalizado com 4 quadrantes e seleção suave.

    Para cada pixel calculamos média e variância (de L*) em quatro janelas
    (radius+1)^2 que o têm num dos cantos. O Kuwahara clássico escolhe a de
    menor variância, o que gera blocos; aqui as quatro médias são misturadas
    com peso (var_min / var)^(sharpness/2), bem mais orgânico.
    """
    img = np.asarray(lab, dtype=np.float32)
    r = int(radius)
    if r < 1:
        return img.copy()
    h, w = img.shape[:2]
    padded = pad_image(img, r + 1, wrap).astype(np.float64)
    size = r + 1
    mean = uniform_filter(padded, size=(size, size, 1), mode="nearest")
    lum = padded[..., 0]
    var = np.maximum(uniform_filter(lum * lum, size=size, mode="nearest") - mean[..., 0] ** 2, 0.0)

    # Deslocamentos que levam o centro da janela a cada quadrante do pixel.
    shifts = (-(r // 2), (r + 1) // 2)
    means, variances = [], []
    for sy in shifts:
        for sx in shifts:
            means.append(np.roll(mean, (-sy, -sx), axis=(0, 1)))
            variances.append(np.roll(var, (-sy, -sx), axis=(0, 1)))
    v = np.stack(variances)                                   # (4, H, W)
    eps = 0.25                                                # regiões já chapadas pesam igual
    weight = ((v.min(axis=0) + eps) / (v + eps)) ** (sharpness / 2.0)
    out = (np.stack(means) * weight[..., None]).sum(axis=0) / weight.sum(axis=0)[..., None]
    return np.ascontiguousarray(crop_padding(out, (h, w))).astype(np.float32)


def local_contrast(lab: np.ndarray, amount: float, sigma: float, wrap: bool = False) -> np.ndarray:
    """Unsharp de raio largo só em L* (realça volumes, não detalhe fino)."""
    out = np.asarray(lab, dtype=np.float32).copy()
    L = out[..., 0]
    blurred = gaussian_filter(L, sigma=sigma, mode="wrap" if wrap else "nearest")
    out[..., 0] = np.clip(L + amount * (L - blurred), 0.0, 100.0)
    return out


def paint_cleanup(
    srgb: np.ndarray, strength: float = 0.3, wrap: bool = False, local_contrast_amount: float = 0.0
) -> np.ndarray:
    """Aplica a limpeza pintada a uma imagem sRGB e devolve sRGB (função pura).

    strength em [0, 1]: 0 desliga; ~0.3 limpa grão sem perder desenho;
    valores perto de 1 deixam o resultado bem chapado, tipo guache.
    """
    img = np.asarray(srgb, dtype=np.float32)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 and local_contrast_amount <= 0.0:
        return img.copy()
    lab = srgb_to_lab(img)
    if s > 0.0:
        smooth = bilateral_lab(
            lab, sigma_color=4.0 + 14.0 * s, sigma_space=1.0 + 2.0 * s, iterations=1 + int(round(2.0 * s)), wrap=wrap
        )
        brush = soft_kuwahara(smooth, radius=int(round(1.0 + 2.0 * s)), wrap=wrap)
        lab = smooth + (0.6 * s) * (brush - smooth)
    if local_contrast_amount > 0.0:
        lab = local_contrast(lab, local_contrast_amount, sigma=max(2.0, 0.03 * max(img.shape[:2])), wrap=wrap)
    return lab_to_srgb(lab)


def remove_uneven_lighting(lab: np.ndarray, strength: float, radius_frac: float = 0.14, wrap: bool = False) -> np.ndarray:
    """Tira a iluminação lenta de L* (um lado mais claro, sombra direcional).

    Subtrai a componente de baixa frequência (gaussiana de raio `radius_frac` do
    lado menor) mantendo o brilho médio e todo o detalhe local. Essas variações
    lentas são o que denuncia a repetição de um tile no jogo. Mesma semântica do
    `--delight` do projeto irmão, para os presets serem comparáveis.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    out = np.asarray(lab, dtype=np.float32).copy()
    if s <= 0.0:
        return out
    luma = out[..., 0].astype(np.float64)
    sigma = max(6.0, min(luma.shape) * float(np.clip(radius_frac, 0.04, 0.35)))
    low = gaussian_filter(luma, sigma=sigma, mode="wrap" if wrap else "reflect")
    out[..., 0] = np.clip(luma - s * (low - luma.mean()), 0.0, 100.0).astype(np.float32)
    return out
