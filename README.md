# texture-fixer

Prepara texturas ilustradas / pintadas à mão (estilo Factorio, WoW, Diablo, Quake)
geradas por IA para uso em jogos. **Não é pixel art**: a saída continua sendo uma
ilustração suave, sem paleta reduzida e sem dithering por padrão.

Sem redes neurais: só numpy, scipy, opencv-python e Pillow (Python 3.10+).

## Instalação

    pip install -e ".[dev]"     # instala o comando texture-fixer e o pytest
    pytest                      # testes em imagens sintéticas
    python -m bench.run_bench   # benchmark

## Uso

    # reduzir para 256 px (lado maior), filtro de área, acabamento padrão
    texture-fixer in.png out.png --size 256

    # deixar a ferramenta sugerir: resolução efetiva -> potência de 2 mais próxima
    texture-fixer in.png out.png --pow2-nearest

    # textura tileável: wrap em todos os filtros, emenda medida antes e depois
    texture-fixer grama.png grama_256.png --size 256 --tileable

    # a IA gerou o padrão repetido 2x2? recorta um único tile antes de reduzir
    texture-fixer parede.png parede_tile.png --crop-tile --tileable --multiple-of 16

    # imagem com grade de VAE/JPEG: notch + redução que preserva bordas
    texture-fixer in.jpg out.png --size 512 --notch --mode edge

    # receita recomendada para saída de IA com grão e pontos coloridos
    # (o padrão já limpa; suba --denoise se ainda sobrar ruído)
    texture-fixer in.jpg out.png --size 512 --notch --denoise 0.7

    # textura NÃO tileável gerada por IA: fecha a emenda só perto das bordas
    texture-fixer parede.png parede_tile.png --size 512 --fix-seams

    # um lado mais claro / sombra direcional que denuncia a repetição no jogo
    texture-fixer chao.png chao_256.png --size 256 --delight 0.5 --fix-seams 0.7

    # visual de guache (massas chapadas). ATENÇÃO: isto borra detalhe fino
    texture-fixer in.png out.png --size 256 --paint 0.6 --local-contrast 0.2 --mipmaps

    # só reduzir, sem nenhuma limpeza nem acabamento
    texture-fixer in.png out.png --size 256 --denoise 0 --sharpen 0

    # paleta é opcional (e só então o dithering faz sentido)
    texture-fixer in.png out.png --size 256 --colors 32
    texture-fixer in.png out.png --size 256 --palette paleta.png --dither ordered

    # batch: todas as PNG/JPEG de uma pasta; gera um .json por arquivo + report.json
    texture-fixer brutas/ prontas/ --size 512 --tileable

## Opções

| Opção | Padrão | O que faz |
|---|---|---|
| `--size N` / `--size LxA` | manter | lado maior em px, ou largura x altura. Nunca amplia. |
| `--pow2-nearest` | off | arredonda para potência de 2; sem `--size`, parte da resolução efetiva |
| `--multiple-of N` | off | arredonda para múltiplo de N (ex.: 16) |
| `--mode area\|lanczos\|edge` | area | filtro de redução, sempre em luz linear |
| `--sharpen X` | 0.3 | unsharp só na luminância, depois da redução (0 desliga) |
| `--sharpen-sigma X` | 0.8 | raio do unsharp, em texels |
| `--edge-sigma X` | 0.12 | tolerância de cor do modo `edge` (maior = mais suave) |
| `--notch` | off | atenua picos periódicos de 8/16 px quando detectados |
| `--denoise X` | 0.5 | limpa ruído de croma (manchas coloridas) e de luminância (grão) sem borrar bordas; adaptativo ao ruído medido, quase não toca em imagem limpa. 0 desliga, 1 forte |
| `--despeckle X` | 0 | remove pixels isolados que destoam do entorno (mediana 3x3 só nos outliers) |
| `--delight X` | 0 | tira a iluminação lenta de L* (lado mais claro, sombra); preserva detalhe local |
| `--paint X` | **0** | estilização de guache (bilateral + Kuwahara) 0..1. **Borra detalhe fino**, por isso vem desligada |
| `--local-contrast X` | 0 | reforço de volumes em escala média |
| `--tileable` | off | padding circular (wrap) na redução e nos filtros |
| `--crop-tile` | off | detecta o período de repetição e recorta um tile |
| `--fix-seams [X]` | off | fecha a emenda de textura não tileável, só perto das bordas (sem valor = 1). Coloque depois do arquivo de saída |
| `--mipmaps` | off | grava `out_mip1.png`, `out_mip2.png`, ... (área, luz linear) |
| `--palette ARQ` / `--colors N` | off | paleta de um arquivo ou k-means em CIELAB |
| `--dither none\|ordered\|fs` | none | só com paleta |
| `--min-confidence X` | 0.4 | abaixo disso a resolução efetiva gera aviso e não é usada |
| `--report ARQ` | `out.json` | caminho do relatório |

## Como funciona

1. **effective_resolution.py** - ajusta uma lei de potência ao espectro nas baixas
   frequências e procura onde o espectro real se afasta dela: falta de energia
   (ampliação/blur, critério de -6 dB, equivalente a MTF50) ou piso plano de ruído
   (corte = cruzamento da lei com o piso). Feito por eixo (x e y) e no perfil radial.
   Devolve tamanho efetivo e confiança 0..1. **Confiança baixa gera aviso; o número
   não é usado para decidir nada.**
2. **periodic_artifacts.py** - mede a proeminência de picos estreitos em 1/8 e 1/16
   ciclo/px (e harmônicos) contra a vizinhança espectral. O notch devolve o pico ao
   nível dos vizinhos em vez de zerar a faixa.
3. **downscale.py** - área exata, Lanczos-3 com antialias, e `edge`: núcleos
   bilaterais com cor re-estimada iterativamente (inspirado em Kopf et al. 2013,
   versão simplificada com núcleo espacial fixo). Unsharp em L*, aplicado como ganho
   de luminância.
4. **tiling.py** - emenda = diferença entre bordas opostas dividida pela diferença
   típica entre vizinhos internos (~1 = sem costura). Período por autocorrelação.
5. **denoise.py** (extra) - limpa os "pixels errados" da IA *antes* de reduzir. Mede o
   ruído nas zonas mais lisas (percentil baixo do desvio local por bloco, que enxerga
   também o ruído em manchas); em L* aplica Non-Local Means com `h` derivado do ruído,
   como correção sobre a imagem original; em a*/b* aplica filtro guiado (guia = L* já
   limpa) misturado na proporção do ruído de croma medido, porque o filtro guiado também
   apaga detalhe de cor real que não acompanha a luz. Com redução grande e filtro `area`,
   limpa em 2x o tamanho alvo (mesmo resultado, bem mais rápido).
6. **seams.py** (extra) - fecha a emenda com a decomposição periódica+suave de Moisan,
   mas *localizada*: a componente suave é multiplicada por uma máscara que vale 1 nas
   bordas e cai em cosseno até 0 a 20% do lado. A versão global fecha a emenda criando
   uma rampa de brilho no tile inteiro, que aparece como faixa quando a textura repete.
7. **painterly.py** (extra) - `--paint` (guache: bilateral + Kuwahara suave) e `--delight`.
8. **output.py** - tamanho alvo, mipmaps, paleta e dithering opcionais.
9. **pipeline.py / cli.py** - orquestração, relatório e linha de comando.

Ordem no pipeline: análise -> notch -> recorte de tile -> **denoise** -> redução em luz
linear -> delight -> fix-seams -> paint -> unsharp -> mipmaps/paleta.

## Relatório JSON (resumo)

    {
      "input_size": {"width": 1024, "height": 1024},
      "effective_resolution": {
        "x": {"size": 1024, "cutoff": 0.131, "scale": 0.262, "effective_size": 268,
              "confidence": 0.71, "regime": "lowpass", "slope": -2.4},
        "y": {...}, "radial": {...},
        "effective_width": 268, "effective_height": 271, "confidence": 0.69
      },
      "low_confidence": false,
      "periodic_artifacts": {"detected": true, "strongest_db": 9.4, "peaks": [...], "notch_applied": true},
      "tile_period": null,
      "final_size": {"width": 256, "height": 256},
      "filter": {"downscale": "area", "linear_light": true, "wrap": true,
                 "sharpen_amount": 0.3, "sharpen_sigma": 0.8, "denoise": 0.5, "despeckle": 0.0,
                 "delight": 0.0, "fix_seams": 0.0, "paint": 0.0, "local_contrast": 0.0},
      "noise": {"applied": true, "strength": 0.5, "noise": {"sigma_l": 1.03, "sigma_a": 0.6, "sigma_b": 0.4},
                "nlm_h": 3.6, "chroma_eps": 1.6, "chroma_blend": 0.14, "chroma_radius": 4},
      "seam": {"tileable_mode": true, "before": {"x_ratio": 1.04, ...}, "after": {"x_ratio": 1.02, ...}},
      "palette": null, "mipmap_levels": 0, "warnings": [],
      "timings": {"analysis": 0.08, "denoise": 0.74, "downscale": 0.05, "finish": 0.03},
      "time_seconds": 0.21
    }

Os números acima são ilustrativos do formato, não uma medição.

## Benchmark

`python -m bench.run_bench [--refs pasta/] [--factor 2] [--mode area] [--denoise 0.5] [--paint 0]`

Pega referências (sintéticas ou de uma pasta), degrada (blur + ampliação, JPEG,
ruído branco, **ruído de IA** em manchas de croma e luma, grade periódica de 8 px, tudo
junto) e mede: erro relativo da resolução recuperada por eixo, Delta E 76 médio em
CIELAB contra a referência (e o mesmo Delta E de uma redução ingênua em sRGB) e a
**retenção de detalhe** (energia do Laplaciano da luminância contra a referência;
~1.0 = mesmo detalhe, < 1 = borrou, > 1 = sobrou ruído). Olhe sempre as duas medidas
juntas: um filtro que borra tudo parece bom só pelo Delta E. Grava `bench_report.json`.

## Limitações

- Os limiares (0,6 dex de déficit, 0,5 dex de excesso, 6 dB de proeminência,
  confiança mínima 0,4) são pontos de partida razoáveis; calibre com o benchmark
  nas suas próprias texturas.
- Ampliação "nearest" deixa réplicas espectrais e pode passar por resolução nativa.
- Texturas realmente periódicas com período de 8 ou 16 px (tijolinhos, grades)
  geram os mesmos picos que um artefato: confira antes de usar `--notch`.
- `--tileable` preserva a continuidade, mas não conserta costuras já existentes; para
  isso use `--fix-seams`. Ele fecha a emenda por completo, mas para igualar duas bordas
  de brilho diferente precisa mudar o brilho perto delas (metade do salto de cada lado,
  espalhado em 20% do lado). Se a faixa ficar visível, use um valor menor (0.5-0.7).
- A resolução efetiva é subestimada como "nativa" quando há ruído forte de banda larga
  (o piso de ruído esconde o corte): com ruído visível, trate o número como informativo.
- `--denoise` mede o ruído nas zonas lisas; imagens sem nenhuma zona lisa (textura em
  toda parte) superestimam o ruído e recebem NLM um pouco mais forte. Se perceber
  perda de microdetalhe, baixe para 0.3 ou use 0.
- O dithering Floyd-Steinberg é um laço em Python puro (lento acima de ~512 px).
- Entrada e saída em 8 bits por canal; PNG de 16 bits é convertido na leitura.
