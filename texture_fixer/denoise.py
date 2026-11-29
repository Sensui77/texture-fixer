"""Módulo extra - limpeza dos "pixels errados" típicos de imagens geradas por IA.

O que a IA deixa para trás, e que uma redução simples não resolve:

  * manchas de croma: pontos roxos/verdes/vermelhos de 2-4 px, vindos da
    ampliação de um ruído colorido; o olho quase não percebe perda de
    resolução na cor, então dá para limpar de forma agressiva;
  * grão de luminância: precisa de um filtro que respeite textura e borda
    (NLM), senão vira o borrão de um bilateral forte;
  * pixels isolados (fireflies), opcionais: mediana de 3x3 só nos outliers.

Estratégia, tudo em CIELAB e sem redes neurais:

  1. estima o ruído nas zonas mais lisas (percentil baixo do desvio local);
  2. L*: Non-Local Means do OpenCV, com `h` derivado do ruído medido, aplicado
     como correção (a imagem só muda onde o NLM achou ruído);
  3. a*, b*: filtro guiado (He et al.) usando a L* já limpa como guia, de modo
     que a cor só se espalha onde a luminância é uniforme. O resultado é
     misturado ao original na proporção do ruído de croma medido: o filtro guiado
     apaga também detalhe de cor real que não acompanha a luz (musgo, ferrugem),
     então numa imagem sem ruído de croma ele quase não entra.

Tudo é função pura: entra um array sRGB, sai outro array + um dicionário com o
que foi medido e aplicado (vai para o relatório JSON).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .colorspace import lab_to_srgb, srgb_to_lab
from .tiling import crop_padding, pad_image

# Piso de ruído de uma imagem "limpa" medido pelo estimador (ampliações suaves
# de imagens limpas ficam em 0.3-0.45 L*); só o excesso sobre isso conta como ruído.
CLEAN_FLOOR = 0.4
# Joelho da mistura de croma: com este excesso de ruído de croma (em unidades de a*/b*,
# acima do piso) metade do filtro guiado entra; muito mais que isso, entra por inteiro.
CHROMA_KNEE = 0.3


@dataclass(frozen=True)
class NoiseEstimate:
    sigma_l: float   # desvio do ruído em L* (unidades de L*, 0..100)
    sigma_a: float
    sigma_b: float

    @property
    def excess_l(self) -> float:
        return max(self.sigma_l - CLEAN_FLOOR, 0.0)

    @property
    def excess_chroma(self) -> float:
        return max(0.5 * (self.sigma_a + self.sigma_b) - CLEAN_FLOOR, 0.0)

    def to_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def flat_noise_sigma(channel: np.ndarray, block: int = 8, percentile: float = 10.0) -> float:
    """Desvio do ruído de um canal: percentil baixo do desvio local por bloco.

    Em cada bloco block x block remove-se um plano (média + gradiente), para que
    rampas suaves não contem como ruído; o que sobra nas zonas mais lisas da
    imagem é ruído (inclusive o correlacionado, em manchas, que estimadores de
    ruído branco subestimam). Imagens sem nenhuma zona lisa superestimam.
    """
    x = np.asarray(channel, dtype=np.float32)
    h, w = x.shape
    hb, wb = h // block * block, w // block * block
    if hb == 0 or wb == 0:
        return 0.0
    blocks = x[:hb, :wb].reshape(hb // block, block, wb // block, block).transpose(0, 2, 1, 3).reshape(-1, block * block)
    yy, xx = np.mgrid[0:block, 0:block].astype(np.float32)
    design = np.stack([np.ones(block * block, np.float32), xx.ravel() - xx.mean(), yy.ravel() - yy.mean()], axis=1)
    projector = design @ np.linalg.pinv(design)
    residual = blocks - blocks @ projector.T
    local_sigma = np.sqrt((residual**2).sum(axis=1) / (block * block - 3))
    return float(np.percentile(local_sigma, percentile))


def estimate_noise(lab: np.ndarray) -> NoiseEstimate:
    """Estima o ruído em L*, a* e b* de uma imagem em CIELAB."""
    return NoiseEstimate(*(flat_noise_sigma(lab[..., c]) for c in range(3)))


def _box(a: np.ndarray, radius: int) -> np.ndarray:
    return cv2.boxFilter(a, -1, (2 * radius + 1, 2 * radius + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Filtro guiado de He et al. com guia de um canal.

    Onde a variância local da guia é menor que `eps` o resultado é a média da
    vizinhança (suaviza); onde é maior segue a guia (preserva a borda).
    """
    g, s = np.asarray(guide, np.float32), np.asarray(src, np.float32)
    mean_g, mean_s = _box(g, radius), _box(s, radius)
    cov = _box(g * s, radius) - mean_g * mean_s
    var = _box(g * g, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return _box(a, radius) * g + _box(b, radius)


def nlm_strength(noise: NoiseEstimate, strength: float) -> float:
    """`h` do NLM em níveis de 8 bits de L*: piso suave + proporcional ao ruído medido.

    Com strength 0.5 uma imagem limpa recebe h~2.5 (quase nada) e ruído branco
    forte chega perto de h~sigma, que é o ponto de partida clássico do NLM.
    """
    return float(strength * (5.0 + 3.5 * noise.excess_l))


def chroma_eps(noise: NoiseEstimate, strength: float) -> float:
    """Raio de tolerância do filtro guiado de croma (em unidades de a*/b*)."""
    return float((strength / 0.5) * (1.5 + noise.excess_chroma))


def chroma_blend(noise: NoiseEstimate, strength: float) -> float:
    """Quanto do croma filtrado entra no resultado (0..1), crescente com o ruído de croma."""
    n = noise.excess_chroma
    return float(min(1.0, (strength / 0.5) * n / (n + CHROMA_KNEE)))


def _nlm_correction(luma: np.ndarray, h8: float, wrap: bool) -> np.ndarray:
    """L* após NLM, aplicado como correção sobre o L* original (não perde sub-níveis)."""
    pad = 16
    padded = np.ascontiguousarray(pad_image(luma, pad, wrap))
    l8 = np.clip(np.rint(padded * 2.55), 0, 255).astype(np.uint8)
    smooth = cv2.fastNlMeansDenoising(l8, None, h8, 5, 15)
    delta = (smooth.astype(np.float32) - l8.astype(np.float32)) / 2.55
    return luma + crop_padding(delta, luma.shape[:2])


def despeckle_luma(luma: np.ndarray, amount: float, sigma_l: float) -> np.ndarray:
    """Troca pelos vizinhos (mediana 3x3) só os pixels que destoam muito do entorno."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.0:
        return luma
    median = cv2.medianBlur(np.ascontiguousarray(luma, dtype=np.float32), 3)
    threshold = max(8.0 * (1.0 - 0.6 * amount), 3.0 * sigma_l)
    return np.where(np.abs(luma - median) > threshold, median, luma).astype(np.float32)


def clean_ai_noise(
    srgb: np.ndarray, strength: float = 0.5, despeckle: float = 0.0, wrap: bool = False
) -> tuple[np.ndarray, dict]:
    """Limpa ruído de croma e de luminância de uma imagem sRGB (H, W, 3).

    strength em [0, 1]: 0 desliga; 0.5 (padrão) é adaptativo ao ruído medido e
    quase não toca em imagens já limpas; 1.0 é forte. `despeckle` em [0, 1]
    remove pixels isolados. Devolve (sRGB limpo, informações para o relatório).
    """
    img = np.asarray(srgb, dtype=np.float32)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 and despeckle <= 0.0:
        return img.copy(), {"applied": False}

    lab = srgb_to_lab(img)
    noise = estimate_noise(lab)
    luma, chan_a, chan_b = (lab[..., c].copy() for c in range(3))

    h8 = nlm_strength(noise, s) if s > 0.0 else 0.0
    if h8 >= 0.5:
        luma = _nlm_correction(luma, h8, wrap)
    luma = despeckle_luma(luma, despeckle, noise.sigma_l)

    eps = chroma_eps(noise, s) if s > 0.0 else 0.0
    blend = chroma_blend(noise, s) if s > 0.0 else 0.0
    radius = int(np.clip(round(max(img.shape[:2]) / 256), 3, 6))
    if s > 0.0:
        pad = 2 * radius + 2
        guide = np.ascontiguousarray(pad_image(luma, pad, wrap))
        smoothed = []
        for chan in (chan_a, chan_b):
            c = np.ascontiguousarray(pad_image(chan, pad, wrap))
            for _ in range(2):                      # duas passadas: manchas de 3-4 px não saem em uma
                c = guided_filter(guide, c, radius, eps * eps)
            smoothed.append(chan + blend * (crop_padding(c, chan.shape[:2]) - chan))
        chan_a, chan_b = smoothed

    out = lab_to_srgb(np.stack([luma, chan_a, chan_b], axis=-1))
    info = {
        "applied": True,
        "strength": s,
        "despeckle": float(despeckle),
        "noise": noise.to_dict(),
        "nlm_h": round(h8, 2),
        "chroma_eps": round(eps, 2),
        "chroma_blend": round(blend, 2),
        "chroma_radius": radius,
    }
    return np.clip(out, 0.0, 1.0).astype(np.float32), info
