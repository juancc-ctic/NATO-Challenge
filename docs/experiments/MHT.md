# `exp/rfs-mht` — MHT con haz por track

## Hipótesis

Un MHT con varias hipótesis por track (detección/fallo) mantiene tracks a través
de clutter y huecos, mejora la asociación y acerca el resultado al oráculo de pista.

## Implementación

- `src/mht.py`: haz de K hipótesis por track; cada hipótesis guarda estado,
  covarianza, peso logarítmico, hits/misses y último update.
- Predicción: propaga cada hipótesis con CV (F, Q).
- Actualización: crea un hijo de fallo (`log(1-Pd)`) y un hijo por detección
  validada (`log(Pd) + log verosimilitud − log clutter`); poda a K y normaliza.
- Extracción: mejor hipótesis; el ciclo de vida usa sus hits/misses.
- Activación: `tracker.motion.model: mht` + `tracker.association.method: mht`.
- Defaults intactos: CV + Húngaro.

## Resultado en las seis iteraciones

| Iteración | GOSPA 50 | Recall | Falsos |
|---|---:|---:|---:|
| S1:I1 | 66.684 | 0.064 | 0.062 |
| S2:I2 | 68.334 | 0.041 | 0.014 |
| S3:I1 | 73.531 | 0.010 | 0.000 |
| S3:I2 | 71.093 | 0.000 | 0.000 |
| S3:I3 | 59.259 | 0.007 | 0.055 |
| S4:I4 | 75.393 | 0.003 | 0.005 |
| **Media** | **69.049** | **0.021** | **0.023** |

Barrido en S1:I1: `max_hypotheses` 10/20 sin cambio (66.684); `pd` 0.5/0.9
sin cambio. La mejor hipótesis suele ser el fallo, el track se pierde y el recall
cae a 0.021. **Descartado.**

## Techo

El oráculo de pista con asociación perfecta es **67.45**; el suelo con
clasificador perfecto es **49.94**. Aun con asociación perfecta no se baja de ~67
con estas detecciones.

## Conclusión

**No alcanza 30.** El MHT por track no arregla la cardinalidad porque el problema
es la cobertura de detección, no la asociación. Se documenta como línea cerrada.
