"""texture-fixer: prepara texturas ilustradas (pintadas à mão) geradas por IA.

O pacote é organizado em módulos pequenos de funções puras:

    colorspace            sRGB <-> luz linear <-> CIELAB
    image_io              leitura/gravação de PNG/JPEG
    effective_resolution  resolução efetiva pelo espectro de potência
    periodic_artifacts    picos em 1/8 e 1/16 ciclo/px + filtro notch
    downscale             redução em luz linear (area, lanczos, edge)
    tiling                emenda, wrap e detecção de período
    denoise               limpeza de ruído de IA: croma guiado + NLM em L* (sem borrar)
    seams                 fecha a emenda de texturas não tileáveis (Moisan localizado)
    painterly             estilização "guache" (bilateral + Kuwahara) e delight
    output                tamanho alvo, mipmaps, paleta opcional
    pipeline              orquestra tudo e monta o relatório
    cli                   linha de comando
"""

__version__ = "0.2.0"
