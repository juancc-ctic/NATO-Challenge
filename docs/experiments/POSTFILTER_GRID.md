# `exp/postfilter-grid` — barrido del postfiltro

## Hipótesis

Hay muchos tracks cortos; un barrido de los parámetros actuales de
`tube_merge`/`stitch_fragments`/`small_track_prune`/`altitude`, más dos métodos
nuevos (`rescue_short`, `stitch_global`), debe reducir fragmentos y bajar GOSPA.

## Infraestructura

`scripts/sweep_postfilter.py` construye una vez los tracks base (tracker sin
postfiltro, sin selfreport) y aplica cientos de configuraciones de postfiltro en
paralelo (24 workers). Añade `rescue_short` y `stitch_global` a `src/postfilter.py`.

## Búsqueda por coordenadas (parámetros actuales + nuevos)

Cada ronda evalúa un valor de cada parámetro desde la mejor configuración y aplica
los que mejoran. Dos rondas, 142 configuraciones por ronda.

| Ronda | Mejor GOSPA 50 | Recall | Falsos | Tracks |
|---|---:|---:|---:|---:|
| Baseline | 68.515 | 0.150 | 0.299 | 32 |
| Ronda 0 | 68.385 | 0.144 | 0.265 | 178 |
| Ronda 1 | **68.159** | 0.131 | 0.220 | 180 |

La mejor configuración final:

- `tube_merge`: radio 25, solape 0.8, `min_time_overlap_s=2`, `min_points=5`,
  `keep=longest`.
- `stitch_fragments`: hueco 10 s, salto 100 m, salto predicho 200 m,
  velocidad media 10 m/s, rumbo 30°, diferencia de velocidad 5 m/s,
  ambigüedad 0.8, `one_to_one=false`.
- `small_track_prune`: contorno 1000 m, vecino 500 m, radio 50 m.
- `altitude`: mediana 50–500 m.
- Sin `rescue_short` ni `stitch_global`: no mejoran.

## Validación en las seis iteraciones

| Iteración | GOSPA 50 | Recall | Falsos | Tracks |
|---|---:|---:|---:|---:|
| S1:I1 | 64.798 | 0.182 | 0.205 | 19 |
| S2:I2 | 64.127 | 0.191 | 0.044 | 18 |
| S3:I1 | 73.795 | 0.072 | 0.284 | 46 |
| S3:I2 | 69.795 | 0.167 | 0.267 | 35 |
| S3:I3 | 62.796 | 0.083 | 0.447 | 49 |
| S4:I4 | 73.640 | 0.089 | 0.070 | 13 |
| **Media** | **68.159** | **0.131** | **0.220** | **30** |

Mejora **0.356** sobre el baseline (68.515) y **0.243** sobre `top002`
(68.402). Sigue por encima de `top016` (67.843).

## Métodos nuevos

- `rescue_short`: absorbe tracks cortos dentro del tubo de un track largo. En el
  barrido no supera a `tube_merge`; la mejor ronda 1 sin él da lo mismo (68.159).
- `stitch_global`: asignación global de fragmentos con Húngaro. Tampoco supera al
  `stitch_fragments` voraz; la mejor ronda 1 no lo usa.

## Conclusión

El barrido de los parámetros actuales sí mejora: **68.515 → 68.159**. Los métodos
nuevos no aportan con esta cobertura. El techo sigue en 59.12/49.94; para 30 hace
falta cobertura, no más postfiltro.

## Reproducción

```bash
.venv/bin/python scripts/sweep_postfilter.py --build-base
.venv/bin/python scripts/sweep_postfilter.py --mode coordinate --rounds 2 \
  --jobs 24 --out reports/ceiling/postfilter_coordinate.csv
.venv/bin/python /tmp/eval_final_full.py   # o eval_config con el JSON final
```
