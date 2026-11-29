"""Módulo 6 - linha de comando.

    texture-fixer in.png out.png [opções]        um arquivo
    texture-fixer pasta_in/ pasta_out/ [opções]  batch (todas as PNG/JPEG da pasta)

Avisos (confiança baixa, artefatos, emenda) vão para stderr e também para o
campo "warnings" do relatório JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .downscale import MODES
from .image_io import SUPPORTED_EXTENSIONS
from .output import DITHER_MODES, parse_size
from .pipeline import Options, process_file


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="texture-fixer",
        description="Prepara texturas ilustradas geradas por IA para jogos (redução em luz linear, sem redes neurais).",
    )
    p.add_argument("input", help="arquivo PNG/JPEG ou pasta (modo batch)")
    p.add_argument("output", help="arquivo PNG de saída ou pasta (modo batch)")

    g = p.add_argument_group("tamanho")
    g.add_argument("--size", type=parse_size, help="lado maior (256, 512...) ou LARGURAxALTURA")
    g.add_argument("--pow2-nearest", action="store_true", help="arredonda para a potência de 2 mais próxima")
    g.add_argument("--multiple-of", type=int, metavar="N", help="arredonda para múltiplo de N (ex.: 16)")

    g = p.add_argument_group("redução e acabamento")
    g.add_argument("--mode", choices=MODES, default="area", help="filtro de redução (padrão: area)")
    g.add_argument("--sharpen", type=float, default=0.3, help="unsharp na luminância, 0 desliga (padrão: 0.3)")
    g.add_argument("--sharpen-sigma", type=float, default=0.8, help="raio do unsharp em texels (padrão: 0.8)")
    g.add_argument("--edge-sigma", type=float, default=0.12, help="tolerância de cor do modo edge (padrão: 0.12)")
    g.add_argument("--notch", action="store_true", help="atenua picos periódicos de 8/16 px se detectados")

    g = p.add_argument_group("limpeza de IA (sem borrar)")
    g.add_argument("--denoise", type=float, default=0.5, metavar="X",
                   help="ruído de croma e de luminância, 0..1, adaptativo ao ruído medido; 0 desliga (padrão: 0.5)")
    g.add_argument("--despeckle", type=float, default=0.0, metavar="X",
                   help="remove pixels isolados que destoam do entorno, 0..1 (padrão: 0)")
    g.add_argument("--delight", type=float, default=0.0, metavar="X",
                   help="tira iluminação lenta (lado mais claro, sombra) de L*, 0..1 (padrão: 0)")

    g = p.add_argument_group("estilização (borra detalhe)")
    g.add_argument("--paint", type=float, default=0.0, metavar="X",
                   help="visual de guache: bilateral + Kuwahara, 0..1 (padrão: 0 = desligado)")
    g.add_argument("--local-contrast", type=float, default=0.0, help="reforço de volumes 0..1 (padrão: 0)")

    g = p.add_argument_group("tiling")
    g.add_argument("--tileable", action="store_true", help="usa padding circular (wrap) em todos os filtros")
    g.add_argument("--crop-tile", action="store_true", help="detecta o período de repetição e recorta um tile")
    g.add_argument("--fix-seams", type=float, nargs="?", const=1.0, default=0.0, metavar="X",
                   help="fecha a emenda de textura não tileável, só perto das bordas, 0..1 (sem valor = 1)")

    g = p.add_argument_group("saída")
    g.add_argument("--mipmaps", action="store_true", help="grava out_mip1.png, out_mip2.png, ...")
    g.add_argument("--palette", metavar="ARQUIVO", help="imagem cujas cores formam a paleta")
    g.add_argument("--colors", type=int, metavar="N", help="reduz para N cores (k-means em CIELAB)")
    g.add_argument("--dither", choices=DITHER_MODES, default="none", help="só com paleta (padrão: none)")
    g.add_argument("--report", metavar="JSON", help="caminho do relatório (padrão: saída com .json)")
    g.add_argument("--min-confidence", type=float, default=0.4, help="abaixo disso a resolução efetiva só gera aviso")
    g.add_argument("--quiet", action="store_true", help="não imprime o resumo")
    return p


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(
        size=args.size,
        pow2_nearest=args.pow2_nearest,
        multiple_of=args.multiple_of,
        mode=args.mode,
        sharpen=args.sharpen,
        sharpen_sigma=args.sharpen_sigma,
        edge_sigma=args.edge_sigma,
        tileable=args.tileable,
        crop_tile=args.crop_tile,
        notch=args.notch,
        denoise=args.denoise,
        despeckle=args.despeckle,
        delight=args.delight,
        fix_seams=args.fix_seams,
        paint=args.paint,
        local_contrast=args.local_contrast,
        mipmaps=args.mipmaps,
        palette_path=args.palette,
        colors=args.colors,
        dither=args.dither,
        min_confidence=args.min_confidence,
    )


def summarize(report: dict) -> str:
    """Uma linha legível com os principais números do relatório."""
    size_in, size_out, eff = report["input_size"], report["final_size"], report["effective_resolution"]
    return (
        f"{report['input']} -> {report['output']}  "
        f"{size_in['width']}x{size_in['height']} -> {size_out['width']}x{size_out['height']}  "
        f"efetiva ~{eff['effective_width']}x{eff['effective_height']} (confiança {eff['confidence']:.2f})  "
        f"filtro {report['filter']['downscale']}  emenda {report['seam']['after']['x_ratio']:.2f}/"
        f"{report['seam']['after']['y_ratio']:.2f}  {report['time_seconds']:.2f}s"
    )


def _run_one(src: Path, dst: Path, opts: Options, report_path: str | None, quiet: bool) -> dict:
    report = process_file(src, dst, opts, report_path)
    if not quiet:
        print(summarize(report))
    for warning in report["warnings"]:
        print(f"aviso [{src.name}]: {warning}", file=sys.stderr)
    return report


def run_batch(in_dir: Path, out_dir: Path, opts: Options, quiet: bool = False) -> int:
    """Processa todas as imagens de uma pasta; grava um report.json agregado."""
    files = sorted(f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        print(f"erro: nenhuma imagem PNG/JPEG em {in_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    reports, failures = [], []
    for src in files:
        try:
            reports.append(_run_one(src, out_dir / f"{src.stem}.png", opts, None, quiet))
        except Exception as exc:  # um arquivo ruim não derruba o lote
            failures.append({"input": str(src), "error": f"{type(exc).__name__}: {exc}"})
            print(f"erro [{src.name}]: {exc}", file=sys.stderr)
    summary = {
        "processed": len(reports),
        "failed": failures,
        "total_time_seconds": round(sum(r["time_seconds"] for r in reports), 4),
        "files": reports,
    }
    (out_dir / "report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opts = options_from_args(args)
    src, dst = Path(args.input), Path(args.output)
    if src.is_dir():
        return run_batch(src, dst, opts, args.quiet)
    if not src.is_file():
        print(f"erro: entrada não encontrada: {src}", file=sys.stderr)
        return 1
    _run_one(src, dst, opts, args.report, args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
