# Calibración radar por sensor y mapa de clutter — evidencia

Fecha: 2026-12-09. Solo `test`; GOSPA(c=50, p=2, α=2) sobre la rejilla oficial completa
(100 ms del primer al último GT). Baseline 72.84; salida vacía 69.46.

## Qué se encontró

1. **No hay un sesgo de traslación grande.** Con pares detección–GT emparejados
   (`residuals_all.csv`, `scripts/radar_residuals.py`) el sesgo medio es de 10–40 m y la
   escala de rango ≈1.00. Corregir la traslación no sube el % emparejado.
2. **Rotación de azimut estable por sensor** (`per_iteration_fit.csv`): NYTF −1.7…−1.9°,
   EGOI −1.0…−1.1°, IUKL +0.6…+1.4°. A 1–2 km son 20–60 m tangenciales.
3. **Sesgo vertical de −10 a −75 m** (el GOSPA es 3D). NYTF declara a veces
   `sensor_alt_m=2` en vez de ~79 m y sus `u` salen ~65 m bajas; IUKL ~−30 m,
   UXYJ ~−25 m, EGOI ~−7 m. En el baseline el 51 % de los puntos de track está a
   ≤50 m horizontal de un GT pero solo el 37 % a ≤50 m 3D.
4. **σ por defecto demasiado grande** tras corregir: residuo horizontal 5–9 m
   (NYTF/EUIG/EGOI) frente a 35 m por defecto; σ_u reportada de EGOI 5 m frente a ~18 m real.
5. **Latencia**: solo UXYJ (−3.5…−4.5 s, ya corregido); el resto ≈0 ±1 s.
6. **Clutter estático**: tras el prefiltro quedan pocas celdas fijas. Celdas de 25 m
   ocupadas ≥20 % del tiempo quitan el 5 % del radar prefiltrado de `test` con ~1 %
   de emparejados perdidos; en `eval` casi no dispara. Los `Unknown` no son
   recuperables con el mapa: emparejan 1–4 % a cualquier ocupación.

## Método honesto

`scripts/fit_radar_calibration.py`: para cada iteración de `test` se ajusta con las otras
cinco (`split_group_corrections` en `corrections.yaml`); `corrections` es el ajuste con
todo `test` y es lo que usa `eval`. Medianas robustas en dos pasadas (puerta 100 m y
después 60 m), población = lo que ve el tracker (prefiltro + latencia). La σ es
1.4826·MAD del residuo tras corregir, con suelo de 5 m.
`loio_coverage.csv`: % de detecciones a ≤50 m en 3D en la iteración retenida, antes→después:
S1:I1 0.38→0.78, S2:I2 0.26→0.67, S3:I1 0.20→0.32, S3:I2 0.21→0.34, S3:I3 0.18→0.31, S4:I4 0.54→0.57.

## Resultados (tracker completo, `summary_all_variants.csv`)

| Variante | GOSPA | Recall | Falsos/ts | IDs |
|---|---:|---:|---:|---:|
| Baseline | 72.84 | 0.109 | 0.560 | 40 |
| Vacío | 69.46 | 0 | 0 | 0 |
| Solo clutter (occ ≥0.2) | 72.73 | 0.110 | 0.548 | 40 |
| Solo vertical | 72.07 | 0.130 | 0.470 | 44 |
| Solo horizontal (az + rango) | 71.34 | 0.129 | 0.479 | 54 |
| Horizontal + vertical | 69.84 | 0.151 | 0.386 | 54 |
| + σ por sensor (×1) | 69.30 | 0.156 | 0.371 | 58 |
| **+ σ ×0.75** | **69.14** | **0.154** | **0.351** | **62** |
| **+ σ ×0.75 + clutter** | **69.08** | **0.155** | **0.346** | **62** |
| + σ ×0.5 + clutter | 69.05 | 0.152 | 0.338 | 66 |

Por iteración (σ ×0.75 + clutter vs vacío): S1:I1 64.55/67.53, S2:I2 66.40/70.08,
S3:I1 74.09/73.82, S3:I2 71.13/71.09, S3:I3 65.15/58.94, S4:I4 73.18/75.32.

## Aviso: huecos de GT

`src/evaluate.py` interpola el GT linealmente a través de huecos de hasta 751 s. En
S3:I3 el 26.7 % de los puntos GT de la rejilla cae dentro de huecos >5 s (S3:I1 20.1 %),
y más del 90 % de los puntos de track "falsos" de esas iteraciones están en instantes con
algún dron en hueco (muchos a u≈250–320 m vistos a la vez por EGOI y NYTF). S3:I3 es la
única iteración donde seguimos muy por encima del vacío.

## Ficheros

- `corrections.yaml`: correcciones LOIO + todo `test` (para `corrections_file`).
- `per_iteration_fit.csv`: ajuste de cada iteración por separado (estabilidad).
- `loio_coverage.csv`, `fit_sigma.log`: cobertura antes/después en la iteración retenida.
- `residuals_all.csv`: residuos por sensor e iteración, todas las clases.
- `sweep_*.csv|log|summary.csv`: barridos con `scripts/sweep_tracking.py` (`sweeps/radar_cal_*.yaml`).
