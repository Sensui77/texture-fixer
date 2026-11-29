"""Benchmark: degrada referências e mede o que a ferramenta recupera.

Para cada referência (tamanho N) e cada degradação:
  * erro de resolução: |resolução efetiva estimada - N| / N, por eixo;
  * diferença média em CIELAB (Delta E 76) entre a saída do pipeline,
    reduzida de volta para N, e a referência;
  * a mesma diferença para uma redução ingênua (INTER_AREA em sRGB, sem
    limpeza), como linha de base.

Uso:
    python -m bench.run_bench                      # referências sintéticas
    python -m bench.run_bench --refs pasta/ --factor 4 --mode edge
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from texture_fixer.colorspace import delta_e76, srgb_to_lab
from texture_fixer.downscale import MODES
from texture_fixer.effective_resolution import estimate_effective_resolution
from texture_fixer.image_io import SUPPORTED_EXTENSIONS, load_image
from texture_fixer.pipeline import Options, process_image

from . import degrade as dg

Degradation = Callable[[np.ndarray], np.ndarray]


def make_cases(factor: int, seed: int = 0) -> dict[str, Degradation]:
    """Degradações do benchmark; todas partem de blur + ampliação."""
    up = lambda ref: dg.blur_upscale(ref, factor)  # noqa: E731
    return {
        "upscale": lambda r: dg.quantize8(up(r)),
        "upscale+jpeg": lambda r: dg.jpeg_roundtrip(up(r), 75),
        "upscale+noise": lambda r: dg.quantize8(dg.add_noise(up(r), 0.02, seed)),
        "upscale+ai_noise": lambda r: dg.jpeg_roundtrip(dg.add_ai_noise(up(r), seed=seed), 85),
        "upscale+grid8": lambda r: dg.quantize8(dg.add_periodic_artifact(up(r), 8, 0.02, seed)),
        "all": lambda r: dg.jpeg_roundtrip(dg.add_noise(dg.add_periodic_artifact(up(r), 8, 0.02, seed), 0.02, seed), 80),
    }


def evaluate(reference: np.ndarray, degraded: np.ndarray, opts: Options) -> dict:
    """Mede erro de resolução e Delta E para um par (referência, degradada)."""
    h, w = reference.shape[:2]
    est = estimate_effective_resolution(degraded)
    result = process_image(degraded, None, opts)
    lab_ref = srgb_to_lab(reference)
    naive = cv2.resize(degraded, (w, h), interpolation=cv2.INTER_AREA)
    # Retenção de detalhe: energia do Laplaciano da luminância contra a referência.
    # ~1.0 = mesmo nível de detalhe; < 1 = borrou; > 1 = sobrou ruído. Sem isso um filtro
    # que borra tudo parece bom só pelo Delta E.
    detail = lambda img: float(np.std(cv2.Laplacian(srgb_to_lab(img)[..., 0], cv2.CV_32F, ksize=3)))  # noqa: E731
    ref_detail = max(detail(reference), 1e-9)
    return {
        "true_size": [w, h],
        "estimated_size": [est.x.effective_size, est.y.effective_size],
        "resolution_error_x": round(abs(est.x.effective_size - w) / w, 4),
        "resolution_error_y": round(abs(est.y.effective_size - h) / h, 4),
        "confidence": round(est.confidence, 3),
        "regime": [est.x.regime, est.y.regime],
        "delta_e_pipeline": round(float(delta_e76(srgb_to_lab(result.srgb), lab_ref).mean()), 3),
        "delta_e_naive": round(float(delta_e76(srgb_to_lab(naive), lab_ref).mean()), 3),
        "detail_pipeline": round(detail(result.srgb) / ref_detail, 3),
        "detail_naive": round(detail(naive) / ref_detail, 3),
        "artifacts_detected": result.report["periodic_artifacts"]["detected"],
        "time_seconds": result.report["time_seconds"],
    }


def load_references(folder: Path) -> dict[str, np.ndarray]:
    refs = {}
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            refs[f.stem] = load_image(f)[0]
    return refs


def run(references: dict[str, np.ndarray], factor: int, mode: str, paint: float, sharpen: float, denoise: float = 0.5) -> list[dict]:
    rows = []
    for name, ref in references.items():
        h, w = ref.shape[:2]
        opts = Options(size=(w, h), mode=mode, paint=paint, sharpen=sharpen, denoise=denoise, notch=True)
        for case, degrade in make_cases(factor).items():
            rows.append({"reference": name, "case": case, **evaluate(ref, degrade(ref), opts)})
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark do texture-fixer.")
    p.add_argument("--refs", type=Path, help="pasta com texturas de referência (padrão: sintéticas)")
    p.add_argument("--ref-size", type=int, default=256, help="tamanho das referências sintéticas")
    p.add_argument("--factor", type=int, default=2, help="fator de ampliação da degradação")
    p.add_argument("--mode", choices=MODES, default="area")
    p.add_argument("--paint", type=float, default=0.0)
    p.add_argument("--denoise", type=float, default=0.5)
    p.add_argument("--sharpen", type=float, default=0.3)
    p.add_argument("--out", type=Path, default=Path("bench_report.json"))
    args = p.parse_args(argv)

    refs = load_references(args.refs) if args.refs else dg.synthetic_references(args.ref_size)
    if not refs:
        print("erro: nenhuma referência encontrada", file=sys.stderr)
        return 1
    rows = run(refs, args.factor, args.mode, args.paint, args.sharpen, args.denoise)

    print(f"{'referência':<12}{'caso':<16}{'estimada':>11}{'real':>11}{'erro x':>8}{'erro y':>8}{'conf':>6}{'dE pipe':>9}{'dE ingênuo':>12}")
    for r in rows:
        est, true = "x".join(map(str, r["estimated_size"])), "x".join(map(str, r["true_size"]))
        print(
            f"{r['reference']:<12}{r['case']:<16}{est:>11}{true:>11}{r['resolution_error_x']:>8.1%}"
            f"{r['resolution_error_y']:>8.1%}{r['confidence']:>6.2f}{r['delta_e_pipeline']:>9.2f}{r['delta_e_naive']:>12.2f}{r['detail_pipeline']:>9.2f}{r['detail_naive']:>9.2f}"
        )
    summary = {
        "mean_resolution_error": round(float(np.mean([(r["resolution_error_x"] + r["resolution_error_y"]) / 2 for r in rows])), 4),
        "mean_delta_e_pipeline": round(float(np.mean([r["delta_e_pipeline"] for r in rows])), 3),
        "mean_delta_e_naive": round(float(np.mean([r["delta_e_naive"] for r in rows])), 3),
        "mean_detail_pipeline": round(float(np.mean([r["detail_pipeline"] for r in rows])), 3),
        "mean_detail_naive": round(float(np.mean([r["detail_naive"] for r in rows])), 3),
    }
    print(f"\nerro médio de resolução: {summary['mean_resolution_error']:.1%}   "
          f"dE médio: pipeline {summary['mean_delta_e_pipeline']:.2f} / ingênuo {summary['mean_delta_e_naive']:.2f}   "
          f"detalhe médio: pipeline {summary['mean_detail_pipeline']:.2f} / ingênuo {summary['mean_detail_naive']:.2f}")
    args.out.write_text(json.dumps({"settings": {"factor": args.factor, "mode": args.mode, "paint": args.paint,
                                                 "denoise": args.denoise, "sharpen": args.sharpen}, "summary": summary, "rows": rows},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"relatório gravado em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
