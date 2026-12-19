# `exp/precision` — solo tracks fiables

## Hipótesis

Si se emiten solo los tracks más fiables (top-k por instante + clasificador de
track), bajan los falsos y sube el GOSPA.

## Flags

- `postfilter.top_k.enabled: true`, `k: 1–3`, `min_prob: 0.0–0.9` (necesita
  `top_k` en `postfilter.methods`).
- `postfilter.track_classifier.enabled: true`, `threshold: 0.8–0.9`.
- `postfilter.small_track_prune` y `postfilter.altitude`.
- `prefilter.drop_class_norm: [Unknown]`, `min_det_conf: 0.9`.
- `tracker.lifecycle.hits_to_confirm` alto y `max_coast_s: 1`.

## Resultado (seis iteraciones)

| Config | GOSPA 50 | Recall | Falsos |
|---|---:|---:|---:|
| Baseline | 68.515 | 0.150 | 0.299 |
| `top098` (top-k k=1, prob 0.7) | **68.395** | 0.089 | **0.126** |
| `top002_m0019` (top-k k=3) | 68.754 | 0.079 | 0.133 |
| `top016` | **67.843** | 0.104 | 0.255 |
| Alta cobertura | 74.959 | 0.202 | 1.101 |

Por iteración, `top002_m0019` destaca en S2:I2: **63.276**, recall 0.196,
falsos **0.029**; pero en S3:I3 sube a 63.653 con falsos 0.529 y en S4:I4 a
75.047. La media no mejora.

## Conclusión

**No sube el GOSPA.** Reducir falsos de 0.299 a 0.126 solo baja 0.12 puntos
porque el recall cae de 0.150 a 0.089; GOSPA cobra igual el GT perdido que el
track falso. Forzar falsos ≈0 lleva al vacío (~69.5). El mejor c50 sigue siendo
`top016` 67.843, con falsos 0.255. La vía a 30 es cobertura, no supresión.

## Reproducción

```bash
# top098
.venv/bin/python scripts/eval_config.py --config config.yaml \
  --override 'prefilter.drop_class_norm=["Unknown"]' \
  --override 'prefilter.drop_sensor_types=["cyber","acoustic","camera"]' \
  --override 'prefilter.min_alt_m=50.0' \
  --override 'postfilter.methods=["tube_merge","moving_average","plausibility","stitch_fragments","small_track_prune","altitude"]' \
  --groups all --c-list 20,30,50 --out reports/ceiling/top098_eval.csv

# top002_m0019
.venv/bin/python scripts/eval_config.py --config config.yaml \
  --override 'prefilter.drop_class_norm=[]' \
  --override 'prefilter.drop_sensor_types=["cyber","rf","acoustic"]' \
  --override 'prefilter.min_class_conf=0.7' \
  --override 'prefilter.min_alt_m=30.0' \
  --override 'prefilter.max_range_m=3000.0' \
  --override 'tracker.lifecycle.max_coast_s=1.0' \
  --override 'tracker.gating.chi2_gate=16.27' \
  --override 'postfilter.methods=["tube_merge","fill_gaps","moving_average","stitch_fragments","small_track_prune","altitude","top_k"]' \
  --override 'postfilter.top_k.enabled=true' \
  --override 'postfilter.top_k.k=3' \
  --override 'postfilter.top_k.min_prob=0.0' \
  --groups all --c-list 20,30,50 --out reports/ceiling/top002m0019_eval.csv
```
