"""Leitura e gravação de imagens (único módulo com efeitos colaterais de disco)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg")


def load_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Lê PNG/JPEG e devolve (rgb sRGB float32 em [0,1], alfa em [0,1] ou None)."""
    with Image.open(path) as im:
        im.load()
        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        arr = np.asarray(im.convert("RGBA" if has_alpha else "RGB"), dtype=np.float32) / 255.0
    if has_alpha:
        return np.ascontiguousarray(arr[..., :3]), np.ascontiguousarray(arr[..., 3])
    return arr, None


def to_uint8(values: np.ndarray) -> np.ndarray:
    """Quantiza [0,1] para 8 bits com arredondamento (sem dithering)."""
    return (np.clip(values, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_png(path: str | Path, srgb: np.ndarray, alpha: np.ndarray | None = None) -> None:
    """Grava um PNG de 8 bits por canal (RGB ou RGBA)."""
    data = to_uint8(srgb)
    if alpha is not None:
        data = np.dstack([data, to_uint8(alpha)])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path, format="PNG", optimize=True)
