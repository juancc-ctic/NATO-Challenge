# `exp/rfs-mht` — RFS / MHT

## Hipótesis

Un tracker multi-hipótesis (MHT/PMBM/GLMB) puede mantener tracks a través de
clutter y huecos, explotar detecciones que el EKF descarta y acercarse al oráculo
de pista (67.45) o al suelo de clasificador perfecto (49.94).

## Evidencia

| Motor | GOSPA 50 | Conclusión |
|---|---:|---|
| EKF baseline | 68.515 | referencia |
| TBD multi-frame (Viterbi) | 68.65 | descartado |
| `fused` compacto | 69.46–94.48 | descartado |
| Multi-Bernoulli compacto | 76.63–94.48 | descartado |
| PMBM/GLMB (revisión previa) | ≥68.5 | no reproducido |

## Techo

- Asociación perfecta con detecciones emparejadas: **67.45**.
- Clasificador perfecto a ≤100 m horizontales: **49.94**.
- Oráculo total con todas las detecciones a ≤300 m: **26.39** (no causal).

## Conclusión

**No alcanza 30** con las detecciones actuales. Un MHT/PMBM realista puede
acercarse a 60–65, no a 30. Solo tiene sentido después de subir la cobertura
radar de los rojos. Se mantiene como línea de trabajo, no como cambio adoptado.
