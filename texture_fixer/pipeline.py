"""Orquestra os módulos: análise -> notch -> tile -> redução -> acabamento.

`process_image` é pura (arrays entram, arrays + relatório saem);
`process_file` cuida de disco. Ordem das etapas:

  1. resolução efetiva + artefatos periódicos (na imagem original)
  2. notch opcional
  3. recorte opcional de um único tile; medida de emenda "antes"
  4. escolha do tamanho alvo (nunca amplia)
  5. limpeza do ruído de IA (croma guiado + NLM em L*) antes de reduzir
  6. redução em luz linear (alfa pré-multiplicado, wrap se tileável)
  7. delight e fechamento de emenda (opcionais, em CIELAB, no tamanho final)
  8. estilização pintada (opcional) e unsharp leve na luminância
  9. mipmaps e paleta opcionais; medida de emenda "depois"
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .colorspace import lab_to_srgb, linear_to_srgb, srgb_to_lab, srgb_to_linear
from .denoise import clean_ai_noise
from .downscale import downscale_linear, unsharp_luminance
from .effective_resolution import estimate_effective_resolution
from .image_io import load_image, save_png
from .output import apply_palette, build_mipmaps, build_palette, load_palette, mip_path, resolve_target_size
from .painterly import paint_cleanup, remove_uneven_lighting
from .periodic_artifacts import detect_periodic_artifacts, notch_filter
from .seams import make_seamless_lab
from .tiling import crop_single_tile, detect_tile_period, measure_seam


@dataclass(frozen=True)
class Options:
    size: int | tuple[int, int] | None = None   # lado maior ou (largura, altura)
    pow2_nearest: bool = False
    multiple_of: int | None = None
    mode: str = "area"                          # area | lanczos | edge
    sharpen: float = 0.3                        # intensidade do unsharp na luminância
    sharpen_sigma: float = 0.8
    edge_sigma: float = 0.12                    # tolerância de cor do modo "edge"
    tileable: bool = False
    crop_tile: bool = False
    notch: bool = False
    denoise: float = 0.5                        # limpeza do ruído de IA (0 desliga)
    despeckle: float = 0.0                      # remove pixels isolados (0 desliga)
    delight: float = 0.0                        # tira iluminação lenta de L* (0 desliga)
    fix_seams: float = 0.0                      # fecha a emenda (Moisan localizado; 0 desliga)
    paint: float = 0.0                          # estilização pintada, borra detalhe (0 desliga)
    local_contrast: float = 0.0
    mipmaps: bool = False
    palette_path: str | None = None
    colors: int | None = None
    dither: str = "none"
    min_confidence: float = 0.4


@dataclass
class Result:
    srgb: np.ndarray
    alpha: np.ndarray | None
    mipmaps: list[tuple[np.ndarray, np.ndarray | None]]   # (sRGB, alfa) por nível
    report: dict


def process_image(srgb: np.ndarray, alpha: np.ndarray | None = None, opts: Options = Options()) -> Result:
    """Processa uma imagem sRGB (H, W, 3) em [0, 1] e devolve imagem + relatório."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    timings: dict[str, float] = {}
    in_h, in_w = srgb.shape[:2]

    # 1. Análise espectral na imagem original.
    estimate = estimate_effective_resolution(srgb)
    artifacts = detect_periodic_artifacts(srgb)
    confident = estimate.confidence >= opts.min_confidence
    if not confident:
        warnings.append(
            f"Confiança baixa na resolução efetiva ({estimate.confidence:.2f} < {opts.min_confidence:.2f}): "
            "a estimativa é só informativa e NÃO foi usada para escolher o tamanho."
        )
    timings["analysis"] = round(time.perf_counter() - t0, 4)

    # 2. Notch opcional.
    work = np.asarray(srgb, dtype=np.float32)
    notch_applied = False
    if artifacts.detected:
        if opts.notch:
            work, notch_applied = notch_filter(work, artifacts.peaks), True
        else:
            warnings.append("Artefato periódico (grade de 8/16 px) detectado; use --notch para atenuar.")

    # 3. Recorte de um tile e emenda inicial.
    period = None
    if opts.crop_tile:
        period = detect_tile_period(work)
        if period.found:
            work = crop_single_tile(work, period)
            alpha = crop_single_tile(alpha, period) if alpha is not None else None
        else:
            warnings.append("Nenhum período de repetição detectado; a imagem foi mantida inteira.")
    seam_before = measure_seam(work)
    if (opts.tileable or opts.fix_seams > 0.0) and seam_before.worst_ratio > 3.0 and opts.fix_seams <= 0.0:
        warnings.append(
            f"A entrada não parece tileável (emenda {seam_before.worst_ratio:.1f}x maior que a variação interna); "
            "o modo wrap preserva a continuidade, mas não conserta costuras que já existem: use --fix-seams."
        )

    # 4. Tamanho alvo.
    work_hw = work.shape[:2]
    eff_hw = (max(1, round(work_hw[0] * estimate.y.scale)), max(1, round(work_hw[1] * estimate.x.scale)))
    auto_size = opts.size is None and (opts.pow2_nearest or bool(opts.multiple_of))
    base_hw = eff_hw if (auto_size and confident) else None
    if isinstance(opts.size, int) and opts.size > max(work_hw):
        warnings.append("O tamanho pedido é maior que a entrada; a ferramenta não amplia.")
    target_hw = resolve_target_size(work_hw, opts.size, opts.pow2_nearest, opts.multiple_of, base_hw)
    if confident and (target_hw[0] > 1.25 * eff_hw[0] or target_hw[1] > 1.25 * eff_hw[1]):
        warnings.append(
            f"O tamanho final ({target_hw[1]}x{target_hw[0]}) é maior que a resolução efetiva estimada "
            f"(~{eff_hw[1]}x{eff_hw[0]}): a textura pode parecer borrada; considere um alvo menor."
        )

    # 5. Limpeza do ruído de IA, ainda antes de reduzir (o ruído é mais fácil de
    #    separar do desenho no tamanho de origem). Com redução grande e filtro de
    #    área, reduz antes até 2x o alvo: o resultado é o mesmo e fica bem mais rápido.
    wrap = opts.tileable
    linear = srgb_to_linear(work)
    noise_info: dict = {"applied": False}
    if opts.denoise > 0.0 or opts.despeckle > 0.0:
        t = time.perf_counter()
        factor = min(work_hw[0] / target_hw[0], work_hw[1] / target_hw[1])
        if alpha is None and opts.mode == "area" and factor >= 3.0:
            linear = downscale_linear(linear, (2 * target_hw[0], 2 * target_hw[1]), "area", wrap)
        cleaned, noise_info = clean_ai_noise(linear_to_srgb(linear), opts.denoise, opts.despeckle, wrap)
        linear = srgb_to_linear(cleaned)
        timings["denoise"] = round(time.perf_counter() - t, 4)

    # 6. Redução em luz linear, com alfa pré-multiplicado para não vazar cor.
    t = time.perf_counter()
    if alpha is not None:
        alpha_mode = "area" if opts.mode == "edge" else opts.mode
        small_alpha = np.clip(downscale_linear(alpha, target_hw, alpha_mode, wrap), 0.0, 1.0)
        small = downscale_linear(linear * alpha[..., None], target_hw, opts.mode, wrap, opts.edge_sigma)
        small = np.clip(small / np.maximum(small_alpha[..., None], 1e-4), 0.0, 1.0)
    else:
        small_alpha = None
        small = downscale_linear(linear, target_hw, opts.mode, wrap, opts.edge_sigma)
    timings["downscale"] = round(time.perf_counter() - t, 4)

    # 7 e 8. Acabamento já no tamanho final. Depois de fechar a emenda a imagem passa
    #        a ser periódica, então os filtros seguintes usam wrap mesmo sem --tileable.
    t = time.perf_counter()
    out = linear_to_srgb(small)
    if opts.delight > 0.0 or opts.fix_seams > 0.0:
        lab = srgb_to_lab(out)
        if opts.delight > 0.0:
            lab = remove_uneven_lighting(lab, opts.delight, wrap=wrap)
        if opts.fix_seams > 0.0:
            lab = make_seamless_lab(lab, opts.fix_seams)
            wrap = True
        out = lab_to_srgb(lab)
    if opts.paint > 0.0 or opts.local_contrast > 0.0:
        out = paint_cleanup(out, opts.paint, wrap, opts.local_contrast)
    linear_out = unsharp_luminance(srgb_to_linear(out), opts.sharpen, opts.sharpen_sigma, wrap)
    out = linear_to_srgb(linear_out)
    timings["finish"] = round(time.perf_counter() - t, 4)

    # 8. Mipmaps e paleta (ambos opcionais).
    mips: list[tuple[np.ndarray, np.ndarray | None]] = []
    if opts.mipmaps:
        color_levels = [linear_to_srgb(m) for m in build_mipmaps(linear_out, wrap)]
        alpha_levels = build_mipmaps(small_alpha, wrap) if small_alpha is not None else [None] * len(color_levels)
        mips = list(zip(color_levels, alpha_levels))

    palette_info = None
    if opts.palette_path or opts.colors:
        palette = load_palette(opts.palette_path) if opts.palette_path else build_palette(out, int(opts.colors))
        out = apply_palette(out, palette, opts.dither)
        mips = [(apply_palette(m, palette, opts.dither), a) for m, a in mips]
        palette_info = {"colors": int(len(palette)), "dither": opts.dither, "source": opts.palette_path or "k-means"}
    elif opts.dither != "none":
        warnings.append("--dither foi ignorado: só tem efeito junto com --palette ou --colors.")

    seam_after = measure_seam(out)
    report = {
        "tool": "texture-fixer",
        "version": __version__,
        "input_size": {"width": in_w, "height": in_h},
        "effective_resolution": estimate.to_dict(),
        "low_confidence": not confident,
        "periodic_artifacts": artifacts.to_dict() | {"notch_applied": notch_applied},
        "tile_period": period.to_dict() if period is not None else None,
        "final_size": {"width": int(target_hw[1]), "height": int(target_hw[0])},
        "filter": {
            "downscale": opts.mode,
            "linear_light": True,
            "wrap": wrap,
            "sharpen_amount": opts.sharpen,
            "sharpen_sigma": opts.sharpen_sigma,
            "denoise": opts.denoise,
            "despeckle": opts.despeckle,
            "delight": opts.delight,
            "fix_seams": opts.fix_seams,
            "paint": opts.paint,
            "local_contrast": opts.local_contrast,
        },
        "noise": noise_info,
        "seam": {"tileable_mode": wrap, "before": seam_before.to_dict(), "after": seam_after.to_dict()},
        "palette": palette_info,
        "mipmap_levels": len(mips),
        "warnings": warnings,
        "timings": timings,
        "time_seconds": round(time.perf_counter() - t0, 4),
    }
    return Result(out, small_alpha, mips, report)


def _json_default(obj: object) -> object:
    """Converte escalares numpy que tenham escapado para o relatório."""
    return obj.item() if hasattr(obj, "item") else str(obj)


def process_file(
    in_path: str | Path, out_path: str | Path, opts: Options = Options(), report_path: str | Path | None = None
) -> dict:
    """Lê, processa, grava o PNG (e mipmaps) e o relatório JSON. Devolve o relatório."""
    t0 = time.perf_counter()
    srgb, alpha = load_image(in_path)
    result = process_image(srgb, alpha, opts)
    save_png(out_path, result.srgb, result.alpha)
    mip_files = []
    for level, (color, mip_alpha) in enumerate(result.mipmaps, start=1):
        save_png(mip_path(out_path, level), color, mip_alpha)
        mip_files.append(str(mip_path(out_path, level)))

    report = dict(result.report)
    report.update({"input": str(in_path), "output": str(out_path), "mipmap_files": mip_files})
    report["time_seconds"] = round(time.perf_counter() - t0, 4)   # inclui leitura e gravação
    target = Path(report_path) if report_path else Path(out_path).with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return report
