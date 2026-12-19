# Techo de GOSPA(c=50) y viabilidad del objetivo ≤30

Fecha: 2026-12-19. Rama: `exp/ceiling-analysis`. Solo `test`; rejilla oficial
completa cada 100 ms; `p=2`, `alpha=2`. No se toca `eval`.

## Resumen ejecutivo

**≤30 no es alcanzable con las detecciones actuales.** El suelo de cardinalidad
por cobertura de detección es **59.12** (3D, 50 m, detecciones emparejadas), y el
suelo con un clasificador perfecto que use todas las detecciones etiquetadas como
dron a ≤100 m horizontales es **49.94**. Para bajar de 30 habría que usar también
detecciones que hoy están etiquetadas como clutter, lo que exige un oráculo de
asociación/Clasificación que ningún detector del repo alcanza. El suelo oráculo
absoluto con todas las detecciones (puerta 300 m, ±2 s, localización y falsos
nulos) es **26.39**, pero requiere saber de antemano qué detección es el dron.

El mejor tracker real sigue en **67.84** (`top016`) / **68.40** (`top002`); el
baseline es **68.515** y el vacío **69.464**. La vía mínima es aumentar la
cobertura de detección de los drones rojos, no seguir afinando el EKF.

## 1. Qué se ha medido

Oráculos por iteración, todos con `c=50`, `p=2`, rejilla oficial:

- **`floor50_3d`**: para cada punto GT, ¿hay una detección emparejada a ≤50 m
  3D en ±600 ms? Si no, se paga `c²/2`; localización y falsos nulos. Es el
  techo de cualquier tracker que solo use detecciones de dron.
- **`floor50_2d`**: igual, a ≤50 m horizontal (ignora el datum vertical).
- **`floor100h`**: igual, a ≤100 m horizontal. Es el techo de un clasificador
  perfecto de detecciones (la etiqueta `matched` usa 100 m horizontales).
- **`track_oracle50`**: detecciones emparejadas por dron, interpoladas en el
  tiempo, cero tracks falsos. Es el mejor tracker causal con asociación perfecta.
- **`oracle_floor_all`**: todas las detecciones, puerta 300 m y ±2 s, localización
  y falsos nulos. Es el suelo absoluto de información, no alcanzable sin GT.

## 2. Techo por iteración

| Iteración | N GT | Drones/ts | Huecos GT | Cob 50 m 3D | Cob 50 m 2D | Cob 100 m 3D | Cob 100 m horiz | Suelo 50 m 3D | Suelo 50 m 2D | Suelo 100 m horiz | Oráculo pista | Suelo oráculo total | Vacío | Recall para 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1:I1 | 20 936 | 3.88 | 6.1 % | 37.6 % | 48.6 % | 52.8 % | 54.7 % | 52.48 | 47.51 | 43.35 | 65.51 | 15.27 | 67.53 | 0.814 |
| S2:I2 | 33 695 | 4.01 | 0.0 % | 34.8 % | 45.8 % | 48.1 % | 50.2 % | 55.11 | 48.79 | 45.71 | 68.73 | 23.78 | 70.08 | 0.820 |
| S3:I1 | 84 010 | 4.52 | 20.0 % | 11.6 % | 15.4 % | 22.3 % | 20.3 % | 69.68 | 67.93 | 64.86 | 73.50 | 43.77 | 73.82 | 0.841 |
| S3:I2 | 61 576 | 4.10 | 9.7 % | 32.3 % | 42.1 % | 52.8 % | 58.1 % | 58.02 | 52.87 | 43.00 | 67.38 | 13.62 | 71.09 | 0.825 |
| S3:I3 | 53 355 | 2.96 | 26.7 % | 18.9 % | 28.6 % | 36.8 % | 38.6 % | 52.74 | 48.15 | 43.26 | 58.13 | 23.97 | 58.94 | 0.757 |
| S4:I4 | 53 156 | 4.66 | 5.2 % | 23.2 % | 31.0 % | 35.6 % | 36.6 % | 66.71 | 64.14 | 59.47 | 71.48 | 37.92 | 75.32 | 0.846 |
| **Media** | | **4.02** | **11.3 %** | **26.4 %** | **35.3 %** | **41.4 %** | **43.1 %** | **59.12** | **54.90** | **49.94** | **67.45** | **26.39** | **69.46** | **0.817** |

Lectura: incluso con un clasificador perfecto de las detecciones actuales y
asociación perfecta, el suelo es **49.94**. El único suelo por debajo de 30 es el
oráculo total (**26.39**), que usa como dron detecciones hoy etiquetadas clutter.

## 3. Recall necesario para 30

Con `N≈4.02` drones/timestamp, `GOSPA≈sqrt(1250·N·(1−r))`; para 30 hace falta
`r≈0.817` (**81.7 %**). La cobertura actual es **26.4 %** a 50 m 3D y **35.3 %**
a 50 m 2D. Hacen falta ~**3.1×** más detecciones de dron a 50 m.

## 4. Experimento nuevo: subir cobertura con el EKF

Config de alta cobertura: sin `drop_class_norm`, sin `drop_sensor_types`, `fusion`
incluida, `min_det_conf=0.5`, `min_class_conf=0.5`, `gate_distance_m=600`,
`chi2_gate=100`, `hits_to_confirm=2`, `max_coast_s=3`, postfiltro sin `top_k`.

| Iteración | GOSPA 50 | Recall 50 | Falsos 50 |
|---|---:|---:|---:|
| S1:I1 | 68.315 | 0.394 | 0.946 |
| S2:I2 | 73.556 | 0.191 | 1.108 |
| S3:I1 | 77.126 | 0.047 | 0.605 |
| S3:I2 | 74.947 | 0.265 | 0.790 |
| S3:I3 | 80.806 | 0.149 | 2.687 |
| S4:I4 | 75.005 | 0.163 | 0.470 |
| **Media** | **74.959** | **0.202** | **1.101** |

El recall sube de 0.150 a 0.202, pero los falsos pasan de 0.299 a 1.101 y el
GOSPA empeora de 68.515 a 74.959. **El EKF no puede convertir la cobertura
extra en tracks buenos**; el exceso de detecciones se convierte en cardinalidad
falsa. Esto cierra la vía “más detecciones con el mismo tracker”.

## 5. Comparación de configuraciones

| Configuración | S1:I1 | S2:I2 | S3:I1 | S3:I2 | S3:I3 | S4:I4 | Media | Recall | Falsos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vacío | 67.535 | 70.079 | 73.819 | 71.093 | 58.937 | 75.320 | 69.464 | 0 | 0 |
| Baseline | 63.918 | 65.301 | 74.169 | 70.149 | 64.066 | 73.488 | **68.515** | 0.150 | 0.299 |
| `top002` | 66.684 | 64.317 | 73.531 | 71.093 | 59.395 | 75.393 | **68.402** | 0.043 | 0.178 |
| `top016` | 64.375 | 64.632 | 72.415 | 70.113 | 60.521 | 75.004 | **67.843** | 0.104 | 0.255 |
| Alta cobertura | 68.315 | 73.556 | 77.126 | 74.947 | 80.806 | 75.005 | 74.959 | 0.202 | 1.101 |

`top002`/`top016` salen de la búsqueda masiva (1.025 configuraciones cribadas
en S2:I2, 150 validadas en las seis; >1.500 configuraciones y >10.000
ejecuciones). `top016` gana 0.672 en c50 pero pierde a c20/c30 y no bate al vacío
en S3:I1 ni S4:I4.

## 6. Causa raíz

La cobertura de detección es el cuello de botella, no la asociación:

- Cobertura GT→detección a ≤50 m: **26.4 % 3D / 35.3 % 2D**; a ≤100 m:
  **41.4 % 3D / 43.1 % horizontal**.
- Por dron: los azules (con `fusion`/cyber) llegan a 0.51–0.96; los rojos
  (solo radar) quedan en **0.00–0.58**, y varios por debajo de 0.05.
- Radar: 357.692 detecciones, pero solo ~48.2 k emparejadas a dron; 352 k son
  clutter. El prefiltro actual conserva ~0.6 % de las detecciones y el 78 % de ellas
  son dron, pero eso deja fuera a los rojos.
- `cyber` no aporta posición (posiciones estáticas de receptor/piloto); `fusion`
  solo existe en `test` y cubre sobre todo azules; `eval` no tiene `fusion`.
- La altitud/datum vertical cuesta ~4 puntos (3D 26.4 % vs 2D 35.3 %), pero
  desactivar la altitud empeora (71.13).
- El oráculo de pista con asociación perfecta da **67.45**: ni siquiera con
  asociación perfecta y cero falsos se baja de ~67 con las detecciones emparejadas.

## 7. Vía mínima (orden de probabilidad)

1. **Subir cobertura de radar de los rojos ~3×** (de 0.26 a ≥0.82 a 50 m 3D).
   Es la única palanca que mueve el GOSPA un orden de magnitud. Sin datos raw de
   radar (I/Q) no se puede bajar el umbral CFAR; con las detecciones actuales el
   margen es limitado. Si se consigue, un MHT/PMBM sí puede explotarlo.
2. **Clasificador temporal de detecciones** (no el logístico actual, AUC LOO 0.844):
   un modelo de grafo/secuencia con `track_id_raw` y consistencia multi-frame.
   Debe llevar la precisión de dron del 12 % al ≥40 % sin perder recall. Con el
   clasificador perfecto el suelo es 49.94; con uno realista, ~55–60.
3. **MHT/PMBM con existencia y asociación multi-frame**: puede acercarse al
   oráculo de pista (67.45) y, si el clasificador mejora, al suelo de 49.94. No
   baja de 30 por sí solo.
4. **Fusión radar + fusión + cyber/RF por serial**: útil en `test` para azules,
   pero no en `eval` (sin `fusion`); no cambia el orden de magnitud.

## 8. Familias exploradas y decisión

### `exp/det-coverage`
- Hipótesis: bajar el umbral y quitar filtros sube recall y baja GOSPA.
- Espacio: `drop_class_norm`, `drop_sensor_types`, `min_det_conf`,
  `min_class_conf`, `gate_distance_m`, `chi2_gate`, `hits_to_confirm`,
  `max_coast_s`, `merge_distance_m`, `top_k`.
- Mejor: alta cobertura 74.959 (recall 0.202, falsos 1.101); baseline 68.515.
- Conclusión: **descartada**; el EKF convierte la cobertura extra en falsos.

### `exp/rfs-mht`
- Hipótesis: un tracker multi-hipótesis puede explotar detecciones que el EKF
  descarta y acercarse al oráculo de pista.
- Evidencia previa: TBD multi-frame 68.65; motor `fused` compacto 69.46–94.48;
  multi-Bernoulli 76.6–94.5. Ninguno baja de 68.
- Techo: 67.45 con asociación perfecta; 49.94 con clasificador perfecto.
- Conclusión: **no alcanza 30**; solo tiene sentido si antes sube la cobertura.

### `exp/fusion-association`
- Hipótesis: usar `fusion`/`cyber`/`RF` y asociación por serial sube recall.
- Evidencia: `top002` (fusion + radar, sin cyber/rf/acoustic) 68.402; `top016`
  (radar + acoustic) 67.843; `cyber` cubre 0.00 de los GT (posiciones estáticas);
  `fusion` cubre azules 0.67–0.91 y rojos 0.00–0.23.
- Conclusión: **descartada como cambio de orden de magnitud**; ayuda en azules
  de `test`, no en `eval`.

### `exp/imm-jpda`
- Hipótesis: IMM (dos CV) y JPDA barata mejoran maniobra y asociación.
- Implementado correctamente: `src/imm.py` y `src/jpda.py`; activados por
  `tracker.motion.model: imm` y `tracker.association.method: jpda`.
- IMM: barrido en S1:I1 64.288 (mejor) frente a 63.918; en las seis **68.588**
  frente a 68.515. **No mejora.**
- JPDA: **69.651** en las seis; recall 0.150→0.021. **Descartado.**
- Conclusión: el movimiento es suave y CV con `q=4` ya es el mejor; el JPDA
  barato colapsa con detecciones dispersas. Ver `docs/experiments/IMM_JPDA.md`.

### `exp/rfs-mht`
- Hipótesis: MHT con haz de K hipótesis por track mantiene tracks a través de
  clutter y huecos.
- Implementado: `src/mht.py`, activado por `tracker.motion.model: mht` y
  `tracker.association.method: mht`.
- Resultado: **69.049** en las seis; recall 0.150→0.021. La mejor hipótesis suele
  ser el fallo y el track se pierde. **Descartado.**
- Ver `docs/experiments/MHT.md`.

### `exp/precision`
- Hipótesis: emitir solo los tracks más fiables (`top_k` + `track_classifier`).
- Resultado: `top098` **68.395** (recall 0.089, falsos 0.126); `top002_m0019`
  **68.754** (recall 0.079, falsos 0.133); S2:I2 de `top002_m0019` **63.276**
  con falsos **0.029**.
- Conclusión: **no sube el GOSPA**; bajar falsos de 0.299 a 0.126 solo baja 0.12
  porque el recall cae de 0.150 a 0.089. Cero falsos ≈ vacío (~69.5).
  Ver `docs/experiments/PRECISION.md`.

### `exp/postfilter-grid`
- Hipótesis: barrer los parámetros actuales de `tube_merge`/`stitch`/prune y
  probar `rescue_short`/`stitch_global` para reducir tracks cortos.
- Resultado: búsqueda por coordenadas (2 rondas, 142 configs/ronda): baseline
  68.515 → **68.159** (recall 0.131, falsos 0.220). `rescue_short` y
  `stitch_global` no mejoran.
- Conclusión: mejora real de **0.356**, pero sigue lejos de 30; el cuello es la
  cobertura. Ver `docs/experiments/POSTFILTER_GRID.md`.

## 9. Decisión

- No adoptar ninguna configuración nueva: `top016` sigue siendo el mejor c50
  (67.843) y `top002` el mejor equilibrio c20/c30/c50 (68.402).
- No tocar `eval`.
- El siguiente experimento con mayor probabilidad es **cobertura de radar de los
  rojos**: pedir/derivar detecciones radar por debajo del umbral actual o usar
  `track_id_raw`/`object_id` como pista de asociación, y validar con un
  clasificador temporal LOO. Sin eso, el objetivo ≤30 no es alcanzable.

## 10. Reproducción

```bash
# Baseline y alta cobertura
.venv/bin/python scripts/eval_config.py --config config.yaml --groups all \
  --c-list 20,30,50 --out reports/ceiling/baseline_eval.csv

.venv/bin/python scripts/eval_config.py --config config.yaml \
  --override 'prefilter.drop_class_norm=[]' \
  --override 'prefilter.drop_sensor_types=[]' \
  --override 'prefilter.drop_fusion=false' \
  --override 'prefilter.min_det_conf=0.5' \
  --override 'prefilter.min_class_conf=0.5' \
  --override 'tracker.gating.gate_distance_m=600.0' \
  --override 'tracker.gating.chi2_gate=100.0' \
  --override 'tracker.lifecycle.hits_to_confirm=2' \
  --override 'tracker.lifecycle.hits_to_confirm_unknown=2' \
  --override 'tracker.lifecycle.max_coast_s=3.0' \
  --override 'tracker.lifecycle.merge_distance_m=100.0' \
  --override 'postfilter.methods=["tube_merge","stitch_fragments","small_track_prune","altitude"]' \
  --groups all --c-list 20,30,50 --out reports/ceiling/highrecall_eval.csv
```

Artefactos: `reports/ceiling/ceiling_by_iteration.csv`,
`reports/ceiling/detection_floor.csv`, `reports/ceiling/baseline_eval.csv`,
`reports/ceiling/highrecall_eval.csv`.
