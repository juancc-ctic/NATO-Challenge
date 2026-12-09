# Tracks autorreportados cyber/RF — evidencia

Solo `test`, evaluador de rejilla completa (100 ms, GOSPA c=50, p=2, alpha=2).

- `audit_by_serial.csv`: error horizontal/vertical crudo y pureza GT por iteración, sensor, serial y clase (`scripts/audit_selfreport.py`).
- `latency_scan.csv`: error horizontal mediano vs desfase de reloj (-5…+5 s) de filas dron con serial.
- `sr_only.csv`: tracks por serial solos, sin EKF, frente a GT (`scripts/diagnose_selfreport.py`).
- `row_counts.csv`: filas cyber/RF y filas usables (dron + serial) por iteración de test y eval (solo conteos en eval).
- `sweep1.csv`, `sweep2.csv` (+ `.summary.csv`): tracker completo por iteración (`scripts/sweep_tracking.py`, grids en `sweeps/cyber_rf_*.yaml`).
- `per_iteration.csv`, `summary.csv`: tabla final base vs variantes.

| Variante | GOSPA | Δ base | Recall | Falsos/ts | IDs |
|---|---:|---:|---:|---:|---:|
| vacío | 69.46 | -3.38 | 0 | 0 | – |
| base (selfreport off) | 72.84 | 0 | 0.109 | 0.560 | 40 |
| selfreport sin relleno de altitud | 72.57 | -0.27 | 0.124 | 0.579 | 72 |
| **selfreport (defaults)** | **72.43** | **-0.41** | 0.125 | 0.574 | 73 |
| selfreport, `absorb_track_ratio=0.3` | 72.39 | -0.45 | 0.120 | 0.566 | 68 |

Por iteración (base → selfreport): S1:I1 65.59→64.75, S2:I2 72.91→71.04, S3:I1 78.86→78.73, S3:I2 77.79→77.79 (sin filas usables), S3:I3 66.65→66.92 (dron real fuera del GT), S4:I4 75.27→75.34 (altitud GT de S4 desplazada).
