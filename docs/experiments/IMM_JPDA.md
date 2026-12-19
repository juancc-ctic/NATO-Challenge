# `exp/imm-jpda` — IMM y JPDA correctos

## Hipótesis

Un modelo de movimiento IMM (dos CV con distinto ruido) y una asociación JPDA
barata (moment matching) mejoran la maniobra y la asociación frente al EKF CV+GNN.

## Implementación

- `src/imm.py`: IMM con dos modelos CV (`q=[1,8]` por defecto, transición
  `0.95/0.05`), mezcla estándar de estados/covarianzas, verosimilitud gaussiana
  por modelo y combinación por probabilidad. `Track` guarda `imm_states`,
  `imm_covariances` e `imm_probs`.
- `src/jpda.py`: JPDA barata de momento; `z_bar = Σ β_j z_j` y
  `R_eff = R + Σ β_j (z_j−z_bar)(z_j−z_bar)^T`; el Húngaro se usa solo para
  las detecciones libres del ciclo de vida.
- No cambia el baseline: `motion.model: constant_velocity` y
  `association.method: hungarian` por defecto.

## IMM: barrido de parámetros en S1:I1

| q | transición | GOSPA 50 | Recall | Falsos |
|---|---|---|---:|---:|
| baseline CV | — | **63.918** | 0.224 | 0.210 |
| `[1,8]` | 0.95/0.05 | 64.685 | 0.198 | 0.217 |
| `[2,4]` | 0.90/0.10 | **64.288** | 0.210 | 0.211 |
| `[1,4]` | 0.95/0.05 | 64.339 | 0.210 | 0.213 |
| `[0.5,16]` | 0.98/0.02 | 64.846 | 0.204 | 0.233 |

Mejor IMM: 64.288, aún 0.37 peor que el baseline.

## IMM: seis iteraciones (`q=[2,4]`, 0.90/0.10)

| Iteración | GOSPA 50 | Recall | Falsos |
|---|---:|---:|---:|
| S1:I1 | 64.288 | 0.210 | 0.211 |
| S2:I2 | 65.289 | 0.217 | 0.212 |
| S3:I1 | 74.387 | 0.072 | 0.339 |
| S3:I2 | 70.133 | 0.177 | 0.334 |
| S3:I3 | 64.109 | 0.095 | 0.599 |
| S4:I4 | 73.321 | 0.104 | 0.068 |
| **Media** | **68.588** | **0.146** | **0.294** |

Baseline 68.515; IMM 68.588. **No mejora.**

## JPDA: seis iteraciones

| Iteración | GOSPA 50 | Recall | Falsos |
|---|---:|---:|---:|
| S1:I1 | 66.684 | 0.064 | 0.062 |
| S2:I2 | 69.174 | 0.041 | 0.120 |
| S3:I1 | 73.973 | 0.010 | 0.057 |
| S3:I2 | 72.083 | 0.000 | 0.123 |
| S3:I3 | 60.396 | 0.008 | 0.182 |
| S4:I4 | 75.593 | 0.003 | 0.034 |
| **Media** | **69.651** | **0.021** | **0.096** |

El JPDA barato colapsa el recall (0.150→0.021): con detecciones separadas y
clutter, la media de innovaciones arrastra el track y lo pierde. **Descartado.**

## Conclusión

**Ninguno de los dos mejora el baseline.** El IMM no aporta porque el movimiento
es suave y CV con `q=4` ya es el mejor; el JPDA barato no es adecuado con
detecciones dispersas. El cuello sigue siendo la cobertura de detección.

## Reproducción

```bash
.venv/bin/python scripts/eval_config.py --config config.yaml \
  --override 'tracker.motion.model="imm"' \
  --override 'tracker.motion.imm.process_noise_mps2=[2.0,4.0]' \
  --override 'tracker.motion.imm.transition=[[0.9,0.1],[0.1,0.9]]' \
  --groups all --c-list 20,30,50 --out reports/ceiling/imm_eval.csv

.venv/bin/python scripts/eval_config.py --config config.yaml \
  --override 'tracker.association.method="jpda"' \
  --groups all --c-list 20,30,50 --out reports/ceiling/jpda_eval.csv
```
