# `exp/det-coverage` — cobertura de detección

## Hipótesis

El GOSPA está dominado por cardinalidad (94.8 %). Si se sube el recall de
detecciones de posición, un tracker debería bajar de 68.5. La pregunta es cuánto
recall se puede ganar sin que los falsos tracks se coman la ganancia.

## Espacio buscado

`prefilter.drop_class_norm`, `prefilter.drop_sensor_types`,
`prefilter.drop_fusion`, `min_det_conf`, `min_class_conf`, `max_range_m`,
`max_alt_m`, `min_alt_m`; `tracker.gating.gate_distance_m`, `chi2_gate`,
`hits_to_confirm`, `hits_to_confirm_unknown`, `max_coast_s`, `merge_distance_m`;
`postfilter.methods` y `top_k`.

Barrido histórico: 1.025 configuraciones en S2:I2, 150 validadas en las seis,
256 + 128 subconjuntos de sensores, 96 combinaciones de `top_k`, 125 mutaciones
locales. >1.500 configuraciones y >10.000 ejecuciones.

## Resultado

| Config | GOSPA 50 | Recall | Falsos | Decisión |
|---|---:|---:|---:|---|
| Baseline | 68.515 | 0.150 | 0.299 | referencia |
| `top016` | **67.843** | 0.104 | 0.255 | mejor c50 |
| `top002` | 68.402 | 0.043 | 0.178 | mejor c20/c30/c50 |
| Alta cobertura | 74.959 | 0.202 | 1.101 | descartada |

La alta cobertura sube recall de 0.150 a 0.202 pero triplica falsos (0.299→1.101)
y empeora GOSPA (68.515→74.959). El EKF no explota la cobertura extra.

## Techo

Con las detecciones actuales y asociación perfecta, el suelo a 50 m 3D es
**59.12**; a 100 m horizontal, **49.94**. Para 30 hace falta recall **0.817**.

## Conclusión

**Descartada** como vía a 30. La cobertura no se puede subir con el prefiltro:
hay que mejorar la detección radar de los rojos o el clasificador de detecciones.
