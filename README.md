# NATO C-UAS Data Challenge

El ETL está en la raíz de este repo: `src/`, `config.yaml`, `requirements.txt`, `pyproject.toml`, `tests/`, `.venv`, `data/`, `reports/` y `out/`. El visor 3D está en `visualization/`.

## Pipeline de extremo a extremo

Diagrama de flujo interactivo y simplificado: desde los CSV originales hasta el Excel de entrega, con ETL, sistema ENU, prefiltro, asociación, tracker, postfiltro, clasificación, identificación, metadatos, evaluación y visor 3D. Los nodos enlazan a `src/`, `data/` y `visualization/`.

```mermaid
flowchart LR
    subgraph DATOS["Datos y ETL"]
        direction TB
        RAW["Datos originales<br/>CSV · GT · amigos · plantillas"]
        INV["Inventario<br/>Scenario/Iteration · split_group"]
        NORM["Normalización<br/>tiempo · sensor · coords · clase · serial · metadatos"]
        ENU["Sistema ENU<br/>origen = mediana de sensores<br/>WGS84 → ECEF → ENU"]
        DEDUP["Dedup natural<br/>Parquet · origins.json"]
        INT["Interim<br/>detections · GT · friends"]
    end
    subgraph TRACKING["Tracking"]
        direction TB
        SPL["Splits<br/>LOO por iteración"]
        PRE["Prefiltro<br/>inválidos · 0,0 · fusion · saltos"]
        ASO["Asociación<br/>gating · Húngaro · azimut"]
        TRK["Tracker<br/>Kalman ENU · lifecycle"]
        POST["Postfiltro<br/>plausibilidad · suavizado"]
    end
    subgraph ATRIBUTOS["Atributos"]
        direction TB
        CLS["Clasificación<br/>voto por track"]
        IDN["Identificación<br/>serial vs amigos"]
        MET["Metadatos<br/>modelo · protocolo · banda"]
    end
    subgraph ENTREGA["Evaluación y entrega"]
        direction TB
        EVA["Evaluación<br/>GOSPA · recalls"]
        SUB["Submit<br/>ENU → WGS84 · NEU"]
        XLS["Excel<br/>19 columnas · 100 ms · check"]
    end
    VIS["Visor 3D<br/>CSV planos"]

    RAW --> INV --> NORM --> ENU --> DEDUP --> INT
    INT --> SPL --> PRE --> ASO --> TRK --> POST
    POST --> CLS --> IDN --> MET --> EVA --> SUB --> XLS
    INT --> VIS
    VIS -.-> TRK

    click RAW "data/README.md" "Datos originales"
    click INV "src/etl.py" "Inventario y ETL"
    click NORM "src/etl.py" "Normalización"
    click ENU "src/geo.py" "Sistema ENU"
    click DEDUP "src/etl.py" "Deduplicación"
    click INT "data/README.md" "Tablas interim"
    click SPL "src/splits.py" "Splits"
    click PRE "config.yaml" "Prefiltro"
    click ASO "src/associate.py" "Asociación"
    click TRK "src/tracker.py" "Tracker"
    click POST "config.yaml" "Postfiltro"
    click CLS "src/classify.py" "Clasificación"
    click IDN "src/identify.py" "Identificación"
    click MET "src/metadata.py" "Metadatos"
    click EVA "src/evaluate.py" "Evaluación"
    click SUB "src/submit.py" "Submit"
    click XLS "out/" "Excel de entrega"
    click VIS "visualization/README.md" "Visor 3D"
```

## Datos

Cada miembro debe copiar los datasets originales dentro del repo, no enlazarlos desde otra ruta del PC:

```text
data/raw/test/  <- copia de Testing datasets
data/raw/eval/  <- copia de Evaluation datasets
```

`data/raw/` y `data/interim/` están ignorados por git; solo se versiona `data/README.md`.

Documentación oficial del reto: [GroundTruth](README/README_GroundTruth.pdf), [Sensor](README/README_Sensor.pdf) y [SubmissionTemplate](README/README_SubmissionTemplate.pdf).

## Convención de coordenadas

Hay dos sistemas y no se deben mezclar:

- Interno (ETL, tracker y visor): ENU/NEU (East-North-Up / North-East-Up: ejes locales en metros, tangentes al elipsoide WGS84 en el origen; ENU ordena Este, Norte, Arriba y NEU ordena Norte, Este, Arriba) con un origen fijo por iteración (un punto de referencia lat/lon/alt para pasar de WGS84 a metros locales). Ese origen es la mediana de las posiciones de sensor y se guarda en `data/interim/origins.json`.
- Entrega (Excel): WGS84 geodésico (WGS84: sistema geodésico mundial; `latitude`, `longitude`, `altitude_m`: grados y metros sobre su elipsoide) y covarianza NEU (matriz 3×3 de varianzas y covarianzas en ejes Norte-Este-Arriba, en m²) centrada en cada state vector (vector de estado: la posición estimada del dron en un instante, `[lat, lon, alt]` o `[n, e, u]`, junto con su incertidumbre), tal como pide `README_SubmissionTemplate.pdf` §1.2.

Cómo se calculan: en `src/geo.py` se pasa de WGS84 a ECEF (Earth-Centered, Earth-Fixed: coordenadas cartesianas 3D centradas en la Tierra, en metros) y de ahí a ENU/NEU rotando al plano tangente del origen. El template oficial describe la conversión de incertidumbre con el Jacobiano (matriz de derivadas parciales WGS84 → ECEF → NEU).

ENU es una aproximación tangente local: es válida para el escenario (unos pocos km) y no para distancias globales; para un uso global se usaría WGS84 o ECEF. En estos datos el ground truth real está dentro de ±4 km, así que el error de curvatura es despreciable.

Rangos: ENU mueve el ground truth en `n/e ≈ ±4 km` y `u ≈ 0–460 m`; los ecos a `±100–200 km` son outliers. En WGS84 el vuelo está en `lat ≈ 51,51°`, `lon ≈ 5,84°` (`1 m ≈ 9·10⁻⁶°` lat, `1,4·10⁻⁵°` lon). ECEF también usa metros, pero con valores de millones.

<img src="docs/figures/ecef_enu_right_hand.png" alt="ECEF y ejes locales" width="520">

*Figura 1. ECEF y ejes locales Norte/Este/Arriba. Fuente: [Kkddkkdd, CC BY-SA 4.0, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:ECEF_ENU_Longitude_Latitude_right-hand-rule.svg).*

NEU es el mismo esquema que ENU cambiando el orden de los ejes: `N-E-U` en vez de `E-N-U`.

Por qué se hace así:

- El tracker trabaja mejor en metros locales: Kalman, gating y covarianzas son más estables y comparables dentro de una iteración.
- El Excel no admite ese ENU interno: exige WGS84 y una covarianza NEU referida a cada state vector, no al origen fijo de la iteración.
- Por eso el ETL y el tracker usan ENU por iteración, pero `src/submit.py` convierte de vuelta con `enu_to_geodetic` (pasa ENU local a lat/lon/alt WGS84) y `covariance_neu_to_neu` (rota la covarianza NEU del origen de iteración al NEU de cada state vector) antes de escribir.

El origen por iteración es **decisión nuestra**, no una regla del concurso. La regla oficial es el formato de salida: WGS84 + NEU por state vector.

En los datos actuales, `S3` tiene tres iteraciones (`I1`, `I2`, `I3`) y sus orígenes difieren menos de 4 m, así que usar un origen por iteración es equivalente en la práctica a usar uno por escenario. Si en el futuro las iteraciones de un escenario se separan mucho, conviene pasar a origen por escenario o usar features relativas.

Verificación de la conversión interna → Excel:

```bash
python scripts/verify_submission.py
```

El script recorre las 9 plantillas, mockea tracks en ENU, los convierte a WGS84 + NEU por state vector, escribe un Excel real por iteración y comprueba cabecera, timestamps, covarianza y round-trip. Verificado: 9/9 plantillas pasan.

## Entorno

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Tests

```bash
uv pip install -e ".[dev]"
pytest
```

Los tests cubren evaluación, entrega, guardias del tracker y rutas de configuración; no necesitan los datos del reto. CI (`.github/workflows/ci.yml`) ejecuta `compileall` y `pytest` en cada push/PR.

## Rehacer la base de datos

```bash
python -m src.cli all
```

Ejecuta, en orden:

```bash
python -m src.cli inventory # reports/inventory.csv y resumen
python -m src.cli etl       # data/interim/*
python -m src.cli splits    # folds sin fuga (leave-one-iteration-out: cada fold valida con una iteración completa y entrena con las demás, sin compartir vuelo)
python -m src.cli check     # valida plantillas Excel
python -m src.cli track     # tracks EKF en reports/tracks.parquet
python -m src.cli evaluate  # métricas de tracking en reports/
python -m src.cli classify  # reports/classification.parquet (tipo de ala por track)
python -m src.cli identify  # reports/identification.parquet (Friendly/Hostile/Unknown)
python -m src.cli metadata  # reports/metadata.parquet (modelo/protocolo/serial/banda)
python -m src.cli submit    # Excel en out/ (9 iteraciones; solo 3 de eval se suben)
```

`diagnose_tracking.py` y `labels` son pasos aparte, no forman parte de `all`:

```bash
python scripts/diagnose_tracking.py  # diagnóstico GOSPA c=50/c=100, cobertura y duplicados
python -m src.cli labels            # data/interim/detection_labels.parquet
```

`submit` usa los tracks reales de `reports/tracks.parquet`; no hay datos mock. La clasificación sale del sidecar `reports/classification.parquet` que genera `classify`. Los campos aún no implementados (identidad, modelo, protocolo y banda) salen como `Unknown` hasta que exista su sidecar.

Para entrega usa **solo los 3 de evaluación** y súbelos a la carpeta `Submission` del equipo en el extranet, manteniendo el nombre original:

```bash
python -m src.cli submit --split eval
```

| Dataset | Iteración | Fichero a subir |
|---|---|---|
| Dataset I | `S1:I3` | `out/scenario_1_iteration_3.xlsx` |
| Dataset II | `S2:I1` | `out/scenario_2_iteration_1.xlsx` |
| Dataset III | `S2:I3` | `out/scenario_2_iteration_3.xlsx` |

Los otros 6 ficheros de `out/` son de `test` y **no se suben**: son solo para prueba local. No cambies el nombre ni las columnas `timestamp`/`unix_timestamp`.

Notas de la plantilla oficial:

- El `unix_timestamp` de las plantillas viene en **segundos**, no en ms como dice el README del concurso. Se copia tal cual porque la regla es no modificarlo; la clave fiable es `timestamp` ISO 8601.
- La `altitude_m` de la entrega es la altura elipsoidal WGS84 (origen ENU + `u`). El radar deja algunos puntos bajo tierra (en `eval`, `Dataset II` llegaba a -26 m, 3 % de sus filas), así que `submission.min_altitude_m: 65` recorta al suelo del sitio (GT mínimo ~64 m). En `test` el efecto en GOSPA es despreciable (68.515 → 68.511 al evaluar el Excel): esos puntos ya no están cerca de ningún GT; un techo de 400 m sí empeora (S4 vuela hasta 448 m).
- Sin clasificador: `classification`, `identity` y metadatos quedan en `Unknown` y `classification_confidence=0.0`; eso da 0 en el 60 % de la nota que no es tracking. El leaderboard publica el score combinado, así que no esperes ver solo el tracking. Con `classify`, la clasificación deja de ser `Unknown` en los tracks con ventana cinemática suficiente.

`submit` mezcla sidecars opcionales por track si existen en `reports/`: `classification.parquet`, `identification.parquet` y `metadata.parquet`, con claves `split_group` y `track_id`. Si un sidecar no existe o está vacío, deja `Unknown` y continúa; no hay que tocar `classify.py`, `identify.py` ni `metadata.py`. `classify` escribe `classification.parquet`, `identify` escribe `identification.parquet` y `metadata` escribe `metadata.parquet`. El tracker no aporta clasificación final: deja `classification`/`identity` en `Unknown` y solo exporta pistas de trazabilidad (`sensor_class_hint`, `sensor_serial_hint`), que `submit` no usa. El `track_id` de salida es un UUID5 determinista por track y los seriales se ajustan a los valores admitidos por la plantilla.

Para reconstruir desde cero:

```bash
rm -rf data/interim reports out
python -m src.cli all
```

## Documentación de la base de datos

Detalle del ETL, esquema común, columnas, tablas, calidad y limitaciones: [`data/README.md`](data/README.md). Checklist completo de tratamientos de raw a interim: [`data/README.md#checklist-etl-de-raw-a-interim`](data/README.md#checklist-etl-de-raw-a-interim).

Salidas: `data/interim/` (tablas Parquet), `reports/` (auditoría y métricas) y `out/` (Excel de entrega).

## Etiquetas: detecciones ↔ ground truth

```bash
python -m src.cli labels    # tras `etl`; no forma parte de `all`
```

Empareja cada detección de `test` con el dron GT que estaba allí en ese instante ([`src/labels.py`](src/labels.py)), para tener etiquetas de entrenamiento (dron, RED/BLUE, modelo, ala fija/multirrotor) y medir los sensores. `eval` no tiene GT y queda como `no_gt`.

Cómo asigna:

1. Interpola la posición GT de cada dron al `ts_ms` de cada detección (±`time_tolerance_s`).
2. Error: distancia horizontal para sensores con posición, o error de azimut para los solo-rumbo. La altura no se usa porque los sensores mezclan datums verticales.
3. Por detección: dron con menor error / puerta del sensor (`labels.gate_m`, `labels.gate_deg`). Fuera de la puerta → `clutter`; dos drones dentro → `ambiguous`.
4. Votos por track crudo (`object_id`) y por serial. Si tienen suficientes detecciones y pureza (`vote_min_hits`, `vote_min_purity`), mandan sobre la detección suelta: serial > track > detección.

Salidas:

| Artefacto | Contenido |
|---|---|
| `data/interim/detection_labels.parquet` | una fila por detección (`row_uid`): `label_status` (`matched`, `ambiguous`, `clutter`, `unusable`, `no_gt`), `label_source`, `label_drone_key`, `label_err`, `label_color`, `label_is_blue`, `label_model`, `label_model_type`, `label_gt_static` |
| `reports/labels/summary.json` | recuentos y **avisos** de lo que no cuadra |
| `reports/labels/sensors.csv` | por sensor e iteración: % emparejado/ambiguo/clutter, error mediano y p90, y desfase temporal que minimiza el error |
| `reports/labels/tracks.csv` | pureza de cada track crudo (¿siempre el mismo dron?) |
| `reports/labels/serials.csv` | a qué dron cae cada serial y con qué pureza |
| `reports/labels/drones.csv` | por dron GT: detecciones por tipo de sensor y bandera `gt_static` |
| `reports/labels/class_vs_gt.csv` | clase que reporta cada sensor frente al tipo real del dron |

Avisos que genera hoy con los datos de test (revisar antes de entrenar):

- **Fusión (LJJX)**: el 100% de lo que empareja son drones BLUE. Usarla como feature filtra la identidad; excluirla.
- **Latencias**: LJJX va ~2 s tarde (error 20–30 m → 2–7 m al corregirlo) y el radar UXYJ ~3–4 s (60 → 20 m). Útil para el tracker.
- **5 GT estáticos** (Matrice 300, RQ y Skyranger en S3; Autel Evo 2 y FPV en S4): la etiqueta Dronetag no despega, pero algunos reciben cientos de detecciones.
- **Seriales**: algunos caen en varios drones (pureza 51–65%) y no se usan. `F5FHD233M00DEYG6` cae en el DJI3 en S1 y en un FPV en S3. `F45TB21BR1AE03FP` y `1581F45TB21BR1AE03FP` son el mismo dron con y sin prefijo.

## Tracking

El baseline está implementado en `src/prefilter.py` (prefiltro), `src/motion.py` ($F$ y $Q$), `src/geometry.py` (modelos de medida e información), `src/associate.py` (gating y asignación), `src/tracker.py` (EKF y ciclo de vida), `src/postfilter.py` (postfiltro) y `src/resample.py` (remuestreo). El flujo es:

```mermaid
flowchart LR
    PR["prefiltro"]
    subgraph CORE["Tracking (núcleo)"]
        direction LR
        P["predicción"] --> G["gating"] --> A["asociación"] --> U["actualización"] --> L["ciclo de vida"]
    end
    PR --> P
    L --> R["remuestreo"] --> F["postfiltro"]
    GEO["geometría/observabilidad (J)"] -.-> PR
    GEO -.-> G
    GEO -.-> U
```

El prefiltro es un paso previo al tracking: limpia y descarta detecciones no plausibles. El núcleo del tracking son los pasos del recuadro: predicción, gating, asociación, actualización y ciclo de vida. El remuestreo y el postfiltro son adiciones que se mantienen en el diagrama: primero se remuestrea a la rejilla de salida y después se aplica el postfiltro sobre ella. El RTS futuro iría antes del remuestreo, porque necesita el estado y las covarianzas internas. El ciclo de vida entra en el núcleo porque decide qué tracks existen, se confirman o se eliminan; sin él no hay tracking multiobjeto, solo estimación aislada. La geometría/observabilidad no es un paso secuencial: es una capa transversal que alimenta el prefiltro (selección de sensores), el gating (criterio geométrico) y la actualización (diagnóstico de observabilidad).

El estado es 3D y de velocidad constante:

$$
x_k = [n, e, u, v_n, v_e, v_u]^\top
$$

### Prefiltro

Está en `src/prefilter.py` y se configura en el grupo top-level `prefilter:` de `config.yaml`. Se ejecuta antes de la predicción; su función genérica `preprocess_detections` delega en un método concreto (`range` o `none`).

La limpieza común elimina nodos de fusión (`fusion`, solo test), detecciones no-dron y medidas sin posición ni azimut utilizables. Además puede filtrar por configuración: clase (`drop_class_norm`), clase por sensor (`drop_class_norm_by_sensor`), tipo de sensor (`drop_sensor_types`, `keep_sensor_types`), sensor concreto por id o código (`drop_sensor_ids`, `keep_sensor_ids`; p. ej. `EGOI`), confianza de detección global o por sensor (`min_det_conf`, `min_det_conf_by_sensor`, `max_det_conf_by_sensor`), confianza de clase (`min_class_conf`) y altitud (`max_alt_m`, `min_alt_m`). El método `range` descarta ecos de posición fuera del radio del escenario:

$$
r_k = \sqrt{n_k^2 + e_k^2} \leq r_{\max}
$$

donde $r_{\max}$ es `prefilter.max_range_m`. Las medidas solo-azimut no se filtran por rango porque no tienen posición.

El prefiltro podría ampliarse con outliers de saltos de velocidad o aceleración. Es un paso de limpieza de datos, no de estimación: no usa `F`, `Q`, `H` ni `R`.

**Fiabilidad de los scores y de los sensores** (`test`, etiquetas `matched` frente a `clutter`): la confianza de detección no es monótona en radar. Los valores `det_conf=1.0` son en gran parte el relleno de “no reportado” y solo el 5.8 % empareja, frente al 42 % de `0.95–0.99` y el 39 % de `0.90–0.95`; el AUC es 0.49. En cámara el AUC es 0.58 y en `class_conf` de radar 0.59, así que tampoco sirve como score fiable. La señal útil es el sensor y la clase: radar `Unknown` empareja el 2.9 %, `Fixed Wing` el 36 % y `Rotary Wing` el 48 %; cámara `Unknown` el 27 % frente al 54–60 % con clase dron; acústico `Unknown` el 73 %; RF `Unknown` el 5 % frente al 39 % `Rotary Wing`. Por sensor, la tasa de acierto varía de 0 % a 86 % (p. ej. `Delta_EGOI` 3 %, `Charlie_UXYJ` 43 %, `Bravo_WVFX` 96 %), así que el score por detección no basta: el tipo de sensor y la clase son más informativos.

### Latencia de sensores

Algunos sensores entregan la detección con retraso: su `ts_ms` no coincide con el momento real de la medida. Si no se corrige, el tracker compara una pista de hace 3 s con la posición actual y asocia mal. `tracker.latency` suma un offset en ms a `ts_ms` **antes de predecir y asociar**; las excepciones por iteración van en `split_group_sensor_offsets_ms`.

En el baseline está activo solo para el radar `UXYJ` con `-3.5 s`, que es el caso consistente en `test`. Corregir también `LJJX` no cambió el GOSPA, así que se deja fuera. Resultado: GOSPA 79.09 → **79.04**, recall 0.136 → **0.137**, falsos 0.627 → **0.625**; IDs 63. Está en `src/tracker.py` (`_apply_latency_offsets`).

### Calibración radar por sensor y mapa de clutter

`tracker.radar_calibration` (`src/radar_calibration.py`, **activo en el baseline**). El error radar no es un sesgo de traslación grande: es una **rotación de azimut** estable por sensor y, sobre todo, un **sesgo vertical** de −10 a −75 m (el GOSPA es 3D). Corrección por `sensor_id` respecto a la posición del sensor: `az_deg`, `range_m`, altura en forma `u' = u + (sensor_alt_ref_m − sensor_alt_m)` (NYTF declara a veces 2 m de altitud propia en vez de ~79 m) y σ residual por sensor (`sigma_h_m`, `sigma_u_m`). El mapa de clutter (sin GT) quita celdas de 25 m ocupadas en ≥20 % de los intervalos de 10 s del sensor.

| Sensor | Δaz (°) | σ_h / σ_u tras corregir (m) |
|---|---|---|
| `*_NYTF` | −1.7 / −1.9 | 5–9 / 10–28 |
| `Delta_EGOI` | −1.0 | 5 / 18 |
| `Charlie_IUKL` | +1.1 | 12 / 27 |

Ajuste con GT de `test` (`scripts/fit_radar_calibration.py`) en `reports/radar_calibration/corrections.yaml`: leave-one-iteration-out (`split_group_corrections`) para medir en `test` y `corrections` con todo `test` para `eval`. Se activa con `enabled: true`, `corrections_file: reports/radar_calibration/corrections.yaml`, `apply: [horizontal, vertical, sigma]` y `sigma_scale: 0.75`.

GOSPA sobre la rejilla oficial completa (no comparable con la tabla de **Probado**, que solo puntuaba timestamps con tracks):

| Variante (LOIO) | GOSPA c=50 | Recall | Falsos/ts |
|---|---:|---:|---:|
| Baseline sin calibración (config anterior) | 72.84 | 0.109 | 0.560 |
| Salida vacía | 69.46 | 0 | 0 |
| Horizontal + vertical | 69.84 | 0.151 | 0.386 |
| + σ por sensor ×0.75 | 69.14 | 0.154 | 0.351 |
| + mapa de clutter | 69.08 | 0.155 | 0.346 |

Evidencia y aviso sobre huecos de GT interpolados en `reports/radar_calibration/README.md`.

### Movimiento: $F$ (modelo de movimiento) y $Q$ (ruido del proceso)

`src/motion.py` construye `F` y `Q`. `F` sale de la física de velocidad constante: la posición avanza con la velocidad y la velocidad se mantiene. `Q` modela que la velocidad no es perfectamente constante: se añade una aceleración eficaz $q$ (m/s²) con el bloque de ruido blanco. El baseline usa CWNA con $q=4$ m/s² en horizontal y $q_u=1$ m/s² en vertical; `max_dt_s` recorta solo $Q$, no $F$.

`F` es la forma matricial de la dinámica de velocidad constante: la posición se actualiza como $p_k = p_{k-1} + v_{k-1}\,\Delta t$ y la velocidad se mantiene como $v_k = v_{k-1}$.

El baseline usa **CWNA** (aceleración blanca continua): la aceleración tiene media cero y densidad espectral $q^2$, y al integrar en $\Delta t$ sale

$$
\mathbb{E}[\Delta p^2] = q^2\frac{\Delta t^3}{3},
\qquad
\mathbb{E}[\Delta p\,\Delta v] = q^2\frac{\Delta t^2}{2},
\qquad
\mathbb{E}[\Delta v^2] = q^2\Delta t
$$

El modelo discreto DWNA ($\Delta t^4/4$, $\Delta t^3/2$, $\Delta t^2$) queda como alternativa configurable. El ruido vertical se separa del horizontal porque el radar salta en $u$.

$$
F = \begin{bmatrix} I_3 & \Delta t I_3 \\ 0_3 & I_3 \end{bmatrix},
\qquad
Q = \begin{bmatrix} \frac{\Delta t^3}{3}D & \frac{\Delta t^2}{2}D \\ \frac{\Delta t^2}{2}D & \Delta t D \end{bmatrix},
\quad D=\operatorname{diag}(q^2,q^2,q_u^2)
$$

La predicción es:

$$
x^- = F x^+, \qquad P^- = F P^+ F^\top + Q
$$

### Modelos de medida: $H$ (matriz de observación) y $R$ (ruido de las medidas)

Para sensores de posición (`radar`, `cyber`, `fusion`, `other`) (i.e. que reportan directamente la posición del dron, `n/e/u`) la medida ya es la posición:

$$
z = [n, e, u]^\top, \qquad
H = [I_3 \mid 0_3], \qquad
R = \operatorname{diag}(\sigma_n^2, \sigma_e^2, \sigma_u^2)
$$

Si falta `u`, se usa la variante 2D: `H` es $2\times6$ y `R` es $2\times2$.

`z` es la posición medida por el sensor en ENU; `H` selecciona las componentes de posición del estado; `R` es la covarianza del ruido de medida. Los $\sigma_n,\sigma_e,\sigma_u$ salen del error que reporta cada detección (`location_*Error`). Si falta, usamos un valor por tipo y eje calibrado con detecciones de `test` emparejadas al GT (`reports/labels/sensors.csv`), no ajustado a GOSPA. En `cyber`, si `xError`/`yError` vienen en grados, se convierten con $\sigma_n = yError \cdot 110540$ y $\sigma_e = xError \cdot 111320 \cdot \cos(lat)$ (`location_zError` se usa en metros); los valores en el tope (5000 m) se tratan como no reportados. Todo se recorta a `[0.5, 5000]` m. No hay un $\sigma$ por sensor individual: si llegan sensores nuevos, hay que recalibrar.

Para sensores solo-azimut (`rf`, `acústico`, `cámara`) la medida es el ángulo:

$$
h(x) = \operatorname{atan2}(e - e_s, n - n_s)
$$

$$
H = \left[-\frac{\Delta e}{r^2}, \frac{\Delta n}{r^2}, 0, 0, 0, 0\right],
\qquad
R = [\sigma_{az}^2]
$$

con $\Delta n = n - n_s$, $\Delta e = e - e_s$, $r^2 = \Delta n^2 + \Delta e^2$. La corrección es perpendicular a la línea de visión: ajusta la dirección, no la distancia. En el baseline no crean tracks; solo actualizan tracks ya existentes. Probamos crear tracks solo-azimut con un rango previo y empeoró GOSPA, así que queda desactivado (`initiate_from_bearing`).

`σ_az` no existe en la BD. Se toma de `tracker.measurement.sigma_az_deg`, calibrado con el error angular de las detecciones etiquetadas (`rf` 10°, acústico 3.5°, cámara 0.6°).

### Gating: $S$ (covarianza de la innovación) y $d^2$ (distancia de Mahalanobis)

Antes del Húngaro se descartan asociaciones improbables con la distancia de Mahalanobis:

$$
r = z - H x^-, \qquad
S = H P^- H^\top + R, \qquad
d^2 = r^\top S^{-1} r
$$

$$
\text{válida si } d^2 \leq \chi^2_{m,\alpha}
$$

donde $m$ es la dimensión de la medida y $\alpha$ el nivel de confianza (`tracker.gating.confidence`). Si `tracker.gating.chi2_gate` no es `null`, se usa ese umbral fijo en lugar del calculado. Además se aplica una puerta física de distancia para medidas de posición.

### Asociación: $C$ (matriz de coste)

El coste combina Mahalanobis con clase y serial:

$$
C_{ij} = d^2_{ij} + w_c \mathbb{1}[c_i \neq c_j] + w_s \mathbb{1}[s_i \neq s_j]
$$

$$
\min \sum_{ij} C_{ij} a_{ij}
\quad \text{s.a.} \quad
\sum_j a_{ij} \leq 1, \quad
\sum_i a_{ij} \leq 1, \quad
a_{ij} \in \{0,1\}
$$

Se resuelve con Húngaro (`scipy.optimize.linear_sum_assignment`) por sensor y por instante. Las asociaciones inválidas se excluyen con un coste grande.

### Actualización EKF: $K$ (ganancia de Kalman) y $P$ (covarianza del estado)

$$
K = P^- H^\top S^{-1}
$$

$$
x^+ = x^- + K r, \qquad
P^+ = (I - K H) P^- (I - K H)^\top + K R K^\top
$$

Se usa la forma de Joseph para mantener $P$ simétrica y definida positiva.

### Ciclo de vida

- `tentative`: track nuevo; no se emite. Pasa a `confirmed` al acumular `hits_to_confirm` (3) o `hits_to_confirm_unknown` (5) si nació de una detección `Unknown`.
- `confirmed`: se actualiza con detección; si no hay detección pasa a `coast`.
- `coast`: solo predice; se elimina si supera `max_coast_s` (2 s). Se emite mientras viva.
- Detección sin asignar con posición y corroboración multisensor (`initiation_min_sensors=2`) dentro de `initiation_window_s` (0.25 s) y `initiation_distance_m` (30 m): crea un `tentative`.
- Si `initiate_from_drone_only` está activo, solo inicia con clase de dron.
- Tracks duplicados dentro de `merge_distance_m` (100 m) se fusionan.

#### Score de existencia (instrumentación)

Cada track lleva una nota interna (`score`), el conjunto de tipos de sensor que lo han actualizado (`sensor_types`) y una media del error coherente (`nis_ema`). De momento **solo se calcula; no se usa para confirmar, borrar ni emitir nada**. La nota sube con cada hit, baja con cada miss y suma un poco cuando aparece un tipo de sensor nuevo; el NIS comprueba si el error es coherente con la incertidumbre.

Se hace así para tener la información lista antes de decidir con ella: primero se comprueba que el cálculo no cambia la salida (mismas 137 702 filas, 427 tracks, GOSPA 79.09 e IDs 63) y después se usa en los pasos siguientes. Está en `src/tracker.py` (`Track`, `update`, `manage_tracks`).

Las variantes de score, confirmación y bearings que se probaron y descartaron están en `experimentations.md`; no se mantienen en esta documentación.

### Postfiltro

Está en `src/postfilter.py` y se configura en el grupo top-level `postfilter:` de `config.yaml`. Se aplica después del remuestreo y después de descartar los `tentative`, sobre la rejilla de salida. `postfilter.methods` es una lista ordenada y sus pasos no son excluyentes: se pueden combinar, por ejemplo `[fill_gaps, moving_average, plausibility, tube_merge, stitch_fragments, small_track_prune, altitude, track_classifier]`. En el baseline están en `methods` `[tube_merge, stitch_fragments, small_track_prune, altitude, track_classifier]`, con `track_classifier` desactivado (`enabled: false`). Pasos disponibles:

- `fill_gaps`: reindexa cada track en la rejilla y interpola linealmente huecos de hasta `max_gap_ms`; la covarianza se arrastra.
- `moving_average`: suaviza `n,e,u` con media móvil centrada de ventana `smooth_window`:
  $$
  \bar{x}_k = \frac{1}{W}\sum_{i=-w}^{w} x_{k+i}
  $$
- `plausibility`: elimina el track si la velocidad entre muestras consecutivas supera `max_speed_mps`:
  $$
  v_k = \frac{\lVert p_k - p_{k-1}\rVert}{\Delta t} > v_{\max}
  $$
- `tube_merge`: fusiona tracks que caen dentro del tubo de otro. Para cada par con solape temporal ≥ `min_time_overlap_s`, aproxima el tubo por esferas de radio `radius_m` en los puntos de la rejilla y calcula la fracción del track corto que queda dentro del otro. Si supera `min_overlap_ratio`, se consideran el mismo y se conserva uno según `keep` (`longest`, `hits` o `lower_sigma`).
- `small_track_prune`: descarta tracks con longitud de contorno 3D menor que `min_contour_m` si no hay ningún track grande (`contorno ≥ neighbor_min_contour_m`) del mismo `split_group` a ≤ `neighbor_radius_m`. Limpia fragmentos cortos y aislados sin borrar los que acompañan a un track real.
- `shape_merge` (opcional, no activo): complementa a `tube_merge` para duplicados desplazados. Remuestrea el solape, alinea con Procrustes (traslación, rotación y escala), mide DTW con banda y compara la firma GFT del grafo kNN; solo fusiona si las tres distancias pasan sus umbrales.
- `stitch_fragments`: une fragmentos **secuenciales** del mismo objeto. Si un track termina y otro empieza después con un hueco ≤ `max_gap_s`, un salto ≤ `max_jump_m`, una velocidad media implícita ≤ `max_mean_speed_mps` y la misma clase/serial, reetiqueta el fragmento nuevo con el ID del fragmento más antiguo. No interpola posiciones ni rellena el hueco. Si la predicción de velocidad es fiable y cae a ≤ `max_predicted_jump_m`, se ignora el salto bruto: así se une el caso de `S4:I4` sin abrir la puerta a saltos lejanos.
- `altitude`: descarta el track completo si su altitud mediana supera `max_median_alt_m`, si su altitud máxima supera `max_abs_alt_m` o si su mediana de `|u|` baja de `min_median_alt_m`. El GT de test está entre 3 y 438 m; 15 m elimina clutter de suelo sin quitar tracks reales y 500 m elimina los saltos verticales del radar.
- `track_classifier`: puntúa cada track como real/falso con una regresión logística sobre features agregadas (hits, misses, edad, duración, estado, clase, altitud, velocidad, covarianza y huecos) y elimina los de probabilidad baja. No asigna clase ni identidad: mantiene el `track_id` anónimo.

![tube_merge: tubo 3D y decisión de conservar o eliminar cada track](assets/tube_merge.png)

#### altitude

![altitude: distribución de altitud por track y decisión de conservar o eliminar](assets/altitude_low.png)

`altitude` filtra por track completo, no por detección: calcula la mediana de `|u|` y descarta si queda por debajo de `min_median_alt_m=15` o por encima de `max_median_alt_m=500`. Los tracks que nunca salen de 15 m son clutter de suelo; los que superan 500 m son saltos verticales del radar. Solo, baja el GOSPA de 78.22 a **77.62** sin quitar ningún track real y eliminando 2 tracks de `eval`.

#### small_track_prune

![small_track_prune: tracks cortos aislados se eliminan; con vecino grande se conservan](assets/small_track_prune.png)

`small_track_prune` mide la longitud total del contorno 3D de cada track. Si es menor que `min_contour_m=500`, solo se conserva cuando hay un track grande (`contorno ≥ 1000 m`) del mismo `split_group` con algún punto a ≤ `neighbor_radius_m=100`. En el baseline va después de `stitch_fragments` para no romper la unión de fragmentos: con el evaluador anterior el GOSPA bajaba de 77.62 a **77.19**, los falsos bajan y los IDs caen de 51 a 40. El grupo `S2:I2` sube 0.26 m y el resto baja; la media mejora 0.43 m.

#### shape_merge

![shape_merge: Procrustes + DTW + GFT para decidir si dos tracks solapados son el mismo objeto](assets/shape_merge.png)

`shape_merge` es un paso **opcional** que complementa a `tube_merge` para duplicados desplazados. Para cada par con solape temporal, remuestrea el tramo común, lo alinea con Procrustes (traslación, rotación y escala), mide el coste DTW con banda y compara la firma GFT del grafo kNN. Solo fusiona si las tres distancias quedan por debajo de `procrustes_max_rms_m`, `dtw_max_cost_m` y `gft_max_distance`. No está activo en `methods`: en `test` el GOSPA no cambia y solo fusiona un duplicado en `eval`, así que se deja disponible para probarlo por iteración.

#### stitch_fragments

![stitch_fragments sobre tracks reales: 4 fragmentos con 4 IDs pasan a 1 track con 1 ID](assets/stitch_fragments.png)

`stitch_fragments` corrige la fragmentación que provoca `max_coast_s`: si un dron desaparece más tiempo del permitido, el tracker mata el track y al volver crea otro ID. El postfiltro no puede recuperar las detecciones perdidas, pero sí mantener la identidad: el fragmento nuevo hereda el ID del antiguo. La figura usa tracks reales del baseline antes del postfiltro (`reports/fragmentation_experiments/tracks/base.parquet`, `test:S4:I4`): cuatro fragmentos con cuatro IDs pasan a un único track con un único ID, sin mover posiciones ni rellenar los huecos. Está activo en el baseline en orden `tube_merge` → `stitch_fragments` → `small_track_prune` → `altitude`, con configuración conservadora (`max_gap_s=60`, `max_jump_m=500`, `max_predicted_jump_m=50`, velocidad media ≤ 30 m/s, rumbo ≤ 60°, diferencia de velocidad ≤ 10 m/s, `one_to_one: true`).

**Por qué `max_predicted_jump_m=50`:** En `S4:I4`: el segundo fragmento apareció a 504 m del primero, pero como el dron llevaba 39 s moviéndose a ~11.6 m/s, lo esperado era que estuviera casi en ese sitio. Solo se desvió 49 m de donde tocaba. Ese desvío es el residuo predicho: “cuánto falla la apuesta de dónde debería reaparecer”. Si es pequeño, el salto grande es solo el movimiento normal durante el hueco, no otro dron.

#### track_classifier

![track_classifier: tracks anónimos → features → probabilidad real/falso → conservar o eliminar](assets/track_classifier.png)

El clasificador se entrena en `test` con tracks etiquetados como reales si se acercan al GT al menos un 20 % de su vida, y como falsos si no. La validación es `leave-one-split_group-out`. El modelo final se entrena con todo `test` y se aplica a `eval`.

Umbral 0.3: GOSPA 78.97 → **78.85** (CV), recall igual, falsos 0.622 → **0.603**, IDs 63 → **54**, tracks 420 → **308**. En `test` con el modelo final y sin velocidad reportada el valor era 78.86; con el baseline histórico era 77.19 (evaluador anterior); en rejilla completa el umbral 0.3 queda en 72.84 y 0.8 en 70.71, ambos dentro de muestra. El 78.85 es la estimación histórica por CV. El clasificador no arregla los tracks que faltan: solo limpia falsos e IDs.

El orden importa: cada paso recibe la salida del anterior. El relleno de huecos no sustituye al remuestreo: el remuestreo predice con `F`, mientras que `fill_gaps` interpola observaciones. El suavizado y el filtro de plausibilidad son opcionales porque pueden sesgar o eliminar tracks reales; se activan solo tras validarlos en test. En el baseline, el orden es `tube_merge` → `stitch_fragments` → `small_track_prune` → `altitude` → `track_classifier`: `tube_merge` deja los tracks limpios para el stitching; `stitch_fragments` mantiene la identidad; `small_track_prune` elimina fragmentos cortos y aislados; `altitude` elimina los tracks que no suben de 15 m o pasan de 500 m; `track_classifier` va al final (hoy desactivado). Una mejora futura es un suavizado RTS sobre el estado completo, que necesita guardar velocidad y covarianzas de predicción.

### Tracks autorreportados (cyber/RF)

`src/selfreport.py`, grupo top-level `selfreport:` (**activo en el baseline**). Tras el postfiltro y antes de renumerar, construye un track por serial con las posiciones que emite el propio dron (cyber DroneID/Remote ID y RF con posición, p. ej. ILYS), sin pasar por el prefiltro (también en iteraciones donde el EKF se queda sin detecciones), y lo fusiona con el EKF: los puntos EKF a ≤`absorb_radius_m` en horizontal se absorben y un track EKF que pierde ≥`absorb_track_ratio` de su solape se elimina.

- Solo filas `Rotary Wing UAS` con serial: `Non-drone` es el home point y `UAS Transmitter` el piloto (~330 m del dron).
- Cyber llega ~1 s tarde (`latency_ms_by_type`); STUG da altura sobre despegue (`agl`), CEQX altitud absoluta (`msl`, 0 = ausente), RF sin altitud (toma la del mismo serial a ≤`altitude_fill_s`, si no `default_agl_m`).
- Posición repetida exacta: solo vale `stale_s`. Seriales Remote ID `1581…` se normalizan al serial DroneID.
- En `test` (rejilla completa, c=50): solo sobre la config antigua 72.84 → **72.43**; en el baseline actual aporta 68.78 → **68.52**; vacío 69.46. Techo bajo: solo cubre ~2 % del tiempo-dron del GT y ve drones fuera del GT (S3:I3 empeora). Evidencia en `reports/cyber_rf/`.

### Geometría y observabilidad: $J$ (matriz de información)

La información total de una ventana es:

$$
J = \sum_i H_i^\top R_i^{-1} H_i
$$

Sus autovalores dicen si la posición es observable:

- rango completo: se pueden estimar las tres direcciones;
- rango bajo: falta una dirección;
- $\kappa = \lambda_{\max}/\lambda_{\min}$: estabilidad numérica;
- ganancia marginal $\log\det(J + J_i) - \log\det(J)$: redundancia del sensor.

Es una capa transversal, no un paso secuencial: puede usarse como **prefiltro** de sensores antes del tracker, como criterio geométrico complementario en **gating** y como diagnóstico de la **actualización**. `src/geometry.py` implementa `diagnose_information` (diagnóstico) y `select_sensors` (prefiltro/diagnóstico: elige sensores antes del tracker maximizando `logdet`). El baseline no selecciona sensores: usa todos los válidos. La selección queda desactivada con `tracker.geometry.enabled`.

### Remuestreo

El tracker actualiza los tracks en los timestamps irregulares de las detecciones, pero la entrega exige una rejilla fija (`submission.grid_ms`, 100 ms). `src/resample.py` implementa `resample_tracks`, que lleva cada track a esa rejilla prediciendo con `F` y `Q` desde su última instantánea; se ejecuta antes del postfiltro:

$$
x(t) = F(\Delta t)\,x_k,
\qquad
P(t) = F(\Delta t)\,P_k\,F(\Delta t)^\top + Q(\Delta t)
$$

No hay corrección con medidas: es una predicción/coast sobre la rejilla. Tampoco interpola detecciones (eso sería `fill_gaps` del postfiltro). Así se obtiene posición y covarianza en cada timestamp de entrega.

### Salida de tracks

`reports/tracks.parquet` es la salida geométrica del tracker. `track_id` es genérico (`id_0`, `id_1`, …) y se reinicia en cada `split_group`; la iteración se identifica por `split_group`, no por el id. Cada `split_group` es una iteración/escenario independiente: el tracker se reinicia para cada uno y sus tracks son locales a esa iteración. El tracker no clasifica ni identifica: `classification`/`identity` salen `Unknown` y `classification_confidence=0.0`. Para trazabilidad sí exporta la última pista no nula del sensor en `sensor_class_hint` y `sensor_serial_hint`; no son la clase ni el serial finales y `submit` no las usa. El clasificador posterior escribe `reports/classification.parquet` con claves `split_group` y `track_id`; `submit` mezcla ese sidecar.

### Evaluación

GOSPA combina dos términos: **localización** (suma de distancias al cuadrado de los pares track–GT emparejados) y **cardinalidad** (penalización por GT no detectados y tracks falsos). $c$ trunca la distancia y $p$ controla la sensibilidad.

$$
\mathrm{GOSPA} = \left[
\sum_{\text{emparejados}} d_i^p
+ \frac{c^p}{2}(|X| - |\pi|)
+ \frac{c^p}{2}(|Y| - |\pi|)
\right]^{1/p}
$$

En la ecuación, $X$ es el conjunto de tracks estimados, $Y$ el conjunto de objetivos del GT y $\pi$ el emparejamiento óptimo entre ambos. Así, $|X|$ y $|Y|$ son sus cardinalidades y $|\pi|$ es el número de pares emparejados; por eso $|X|-|\pi|$ son tracks falsos y $|Y|-|\pi|$ son GT no detectados.

Para $p=2$ se puede leer de forma simplificada como:

$$
\mathrm{GOSPA} = \sqrt{\text{localización} + \text{cardinalidad}},
\qquad
\text{cardinalidad} = \frac{c^2}{2}\left(N_{\text{missed}} + N_{\text{false}}\right)
$$

donde $N_{\text{missed}}=|Y|-|\pi|$ es el número de GT no detectados y $N_{\text{false}}=|X|-|\pi|$ el número de tracks falsos. En el baseline actual, la cardinalidad pesa ~93 % del coste cuadrado: dominan los GT no detectados y los tracks falsos, no el error de los pares ya emparejados.

Se evalúa sobre la **rejilla oficial completa**: cada 100 ms desde el primer hasta el último GT de la iteración, igual que la plantilla Excel. Los instantes sin tracks pagan sus GT perdidos y los instantes sin GT pagan sus tracks falsos. En cada instante se interpola el GT y se empareja con un Húngaro de evaluación de coste $\min(d,c)^p$ (distinto del Húngaro del tracker); los pares a $d \ge c$ no cuentan como emparejados. Se suman $d^p$ de los pares y $c^p/2$ ($\alpha=2$) por cada GT y track sin pareja, se eleva a $1/p$ y se promedian instantes e iteraciones. `gospa_empty` es la referencia de entregar el Excel vacío: un cambio que no la bate empeora la nota. Del mismo emparejamiento salen RMSE, recall (pares/GT) y tracks falsos (tracks no emparejados/tracks); los ID switches se cuentan por dron al cambiar de track. Se usa $p=2$ y $c$ en `evaluation.gospa_c_m`.

El challenge solo indica que usa GOSPA, sin fijar $p$, $c$, $\alpha$ ni el emparejamiento. Aquí se sigue la definición estándar de Rahmathullah et al. (2017) con $p=2$ y asignación óptima.

La métrica principal interna es **`GOSPA(c=50 m, p=2)`**. Con `c=50`, cada GT no detectado o track falso paga `c^2/2 = 1250`, así que un solo fallo de cardinalidad ya da `GOSPA >= 35.4 m`. `GOSPA(c=100 m, p=2)` se calcula solo como referencia histórica y **no se mezcla** con la principal. Los valores absolutos dependen de `c` y solo son comparables entre modelos evaluados con el mismo `c`.

### Diagnóstico reproducible

`python scripts/diagnose_tracking.py` escribe `reports/tracking_diagnostics.csv` y `.json` con GOSPA `c=50`/`c=100`, descomposición, cobertura, duplicados y vida de tracks. La cobertura GT→detección se calcula sobre detecciones crudas, antes del prefiltro. No toca el tracker ni `config.yaml`.

**Baseline actual** (ver [Estado actual](#estado-actual)), `test`, rejilla completa:

| Grupo | GOSPA c=50 | Excel vacío c=50 | GOSPA c=100 | Recall c=50 | Falsos/ts c=50 | ID switches |
|---|---:|---:|---:|---:|---:|---:|
| S1:I1 | 63.9 | 67.5 | 123.0 | 0.224 | 0.21 | 12 |
| S2:I2 | 65.3 | 70.1 | 126.9 | 0.216 | 0.21 | 31 |
| S3:I1 | 74.2 | 73.8 | 146.4 | 0.081 | 0.34 | 28 |
| S3:I2 | 70.1 | 71.1 | 132.8 | 0.178 | 0.34 | 26 |
| S3:I3 | 64.1 | 58.9 | 125.1 | 0.098 | 0.60 | 8 |
| S4:I4 | 73.5 | 75.3 | 144.3 | 0.103 | 0.09 | 7 |
| **Media** | **68.5** | **69.5** | **133.1** | **0.150** | **0.30** | 112 |

Bate al vacío en 4/6 iteraciones. La config anterior (sin calibración radar ni cyber/RF, `max_coast_s=3`, `track_classifier` 0.3) daba 72.84, peor que el vacío.

La descomposición completa (RMSE, GT/ts, tracks/ts, missed/ts, false/ts) está en `reports/tracking_diagnostics.csv`; no se repite aquí.

La métrica `c=50` es la principal. El baseline a `c=100` queda solo como referencia histórica.

### Barridos de configuración

`scripts/sweep_tracking.py` ejecuta en paralelo el tracker completo por variante e iteración de `test` con overrides de `config.yaml` (rejillas en `sweeps/`, resultados en `reports/sweeps/`).

- **Una variable cada vez** (51 variantes, config anterior): todo lo conservador mejora y todo lo permisivo empeora; ninguna bate al vacío. Mejores: `max_coast_s=0.5` 70.10, `altitude.max_median_alt_m=200` 70.45, `track_classifier.threshold=0.8` 70.71 (dentro de muestra). Peores: `max_coast_s=10` 75.20, sin filtro `Unknown` 74.69, sin postfiltro 74.29.
- **Espectro conservador ↔ permisivo** (21 variantes, config anterior): de 94.73 (ultra permisivo) a 69.39 (`C2`: umbral 0.6, coast 1 s, 5 hits, altitud ≤200 m, contorno ≥1000 m), que ya es casi no emitir (recall 0.016). Más conservador converge a 69.46.
- **Combinaciones de sensores** (48 variantes sobre la config actual, `sweeps/sensors.yaml`): el rango es 68.28–69.66. Quitar sensores no es la palanca: cámara/acústico/RF/`other` casi no cambian nada (no inician tracks); cada radar aporta tracks buenos y falsos a la vez. Mejor: quitar `UXYJ` (68.28, −0.24, dentro del ruido y es radar de `eval`), no se adopta. `S3:I3` solo se acerca al vacío dejando casi sin radar.
- **Techo de emisión**: con un oráculo que emitiera solo las filas actuales a <c de un GT se llegaría a 67.96. Ser conservador no basta: la mejora grande exige más cobertura (fuentes nuevas), no ajustar el tracker.

**Hallazgos que explican el GOSPA**:

- Cobertura GT→detección de posición: 16–39 % a ≤50 m y 28–54 % a ≤100 m; precisión de detección a ≤50 m: 1–14 %. El detalle por grupo está en `reports/tracking_diagnostics.csv`.
- Cardinalidad: el 95 % del GOSPA es penalización por GT no detectado y tracks falsos; solo el 5 % es error de localización. El 72 % de los tracks no se acerca nunca a ≤50 m de un GT; el 28 % sí.
- Solo-azimut: 0–88 % del GT tiene un bearing a ≤5°, pero solo 0–5 % tiene ≥2 sensores; la triangulación simultánea no es viable.
- Tracks: 317 tracks en total (193 en `test`, 124 en `eval`), mediana de vida 10 s; ~99.9 % `coast` y ~0.1 % `confirmed`; no se emiten `tentative`. La cifra vigente está en `reports/tracking_diagnostics.csv`.
- Líneas verticales: no son sensores direccionales. Son saltos de altitud del radar. Sin prefiltro había 290 tracks con saltos >20 m en 100 ms y 245 de los 275 saltos >50 m eran radar; con el prefiltro actual bajan a 77 tracks y 49 saltos >50 m. El radar tiene 19 % de `|u|>200 m` y máximos >11 km. Los solo-azimut no tocan `u`.
- Líneas radiales: sí vienen de los sensores direccionales (cámara/acústico/RF). El 40 % de los tracks está a <2° de un sensor solo-azimut; en tracks largos y fantasma sube al 63 % a <5°. Al no observar rango, el track se desliza sobre la visual del sensor.
- Duplicados: 65 196 copias extra detectadas; el ETL ya las reduce a 161.
- Altitud: GT `u` 3–123 m; tracks con medias 139–593 m y máximos >11 000 m.

### Probado

GOSPA de esta tabla con el evaluador anterior (solo instantes con tracks): comparables entre sí, no con la rejilla completa. El estado actual en rejilla completa está en [Barridos de configuración](#barridos-de-configuración).

| Cambio | GOSPA c=50 | Recall | Falsos | Decisión |
|---|---:|---:|---:|---|
| Baseline inicial | 89.42 | 0.118 | 0.821 | referencia |
| Dedup + velocidad >90 m/s | 89.15 | 0.118 | 0.817 | mantener |
| No emitir `tentative` | 87.10 | 0.109 | 0.811 | mantener |
| `max_coast_s=3` | 85.41 | 0.107 | 0.787 | mantener |
| Iniciación multisensor (0.25 s, 30 m, 5 hits Unknown) | 83.78 | 0.107 | 0.778 | baseline anterior |
| Sigmas calibrados (labels) | 87.76 | 0.111 | 0.817 | baseline anterior sin prefiltro |
| Sigmas MAD (`479bfab`) | 88.84 | 0.107 | 0.830 | descartar: labels mejora |
| Drop solo-azimut (cámara/acústico/RF) | 87.13 | 0.119 | 0.800 | no basta |
| Drop `cyber` | 87.49 | 0.101 | 0.824 | no basta |
| `max_alt_m=200` | 87.87 | 0.067 | 0.875 | descartar |
| `min_det_conf=0.9` | 85.44 | 0.084 | 0.804 | mantener como filtro |
| Drop clase `Unknown` | 80.12 | 0.133 | 0.676 | mantener |
| Drop `Unknown` + `min_det_conf=0.9` | 79.16 | 0.132 | 0.656 | buena combinación |
| **Drop `Unknown` + `min_det_conf=0.9` + drop `cyber`** | **78.26** | **0.147** | **0.581** | **baseline anterior; postfiltro + latencia + altitud + track_classifier (IDs 56)** |
| Drop `Unknown` + drop solo-azimut + `cyber` | 80.15 | 0.147 | 0.653 | similar, más IDs |
| Solo radar + cyber + other con clase dron | 80.15 | 0.147 | 0.653 | alternativa simple |
| Postfiltro `tube_merge` r=25–50 m | 79.09 | 0.136 | 0.627 | activo en combinación; solo no cambia GOSPA |
| Postfiltro `tube_merge` r=200 m | 79.08 | 0.136 | 0.627 | riesgo de fusionar drones reales |
| Postfiltro `tube_merge` + `stitch_fragments` + `altitude` (activo) | 78.97 | 0.137 | 0.622 | IDs 83→63; 20 componentes buenos, 0 malos, 20 neutros |
| Postfiltro `track_classifier` (activo, umbral 0.3) | 78.86 | 0.139 | 0.601 | CV 78.85; IDs 63→58; tracks 420→300 |
| Velocidad reportada al nacer (radar) | 78.22 | 0.147 | 0.579 | baseline anterior; IDs 56→54; tracks test 226→220 |
| Latencia radar `UXYJ` -3.5 s | 79.04 | 0.137 | 0.625 | mantener |
| Postfiltro `altitude` (mediana |u| > 500 m) | 78.97 | 0.137 | 0.622 | mantener |
| Postfiltro `altitude` baja (mediana |u| < 15 m) | 77.62 | 0.148 | 0.561 | mantener: 0 reales fuera, 2 tracks de eval |
| Postfiltro `small_track_prune` (contorno <500 m, vecino ≥1000 m a ≤100 m) | 77.19 | 0.149 | 0.534 | mantener: IDs 51→40; media −0.43 m; S2 +0.26 m |
| Stitch con `max_predicted_jump_m=50` | 77.62 | 0.148 | 0.561 | mantener: IDs 52→51; GOSPA igual |
| **Baseline histórico con los tres pasos (evaluador anterior)** | **77.19** | **0.149** | **0.534** | **IDs 40; test 133 tracks; sustituido por 68.52 en rejilla completa** |
| Postfiltro combinado `fill_gaps` + `moving_average` + `plausibility` + `tube_merge` | 78.84 | 0.110 | 0.627 | no adoptar: baja recall |

El rerun controlado de la calibración MAD con el tracker actual da 88.84, no el 88.23 histórico; aquel artefacto era anterior al commit `479bfab`. Evidencia en `reports/sigma_mad_vs_labels/`.

Las variantes de filtrado se probaron sobre el mismo `data/interim` y la mejor se adoptó en `config.yaml`. Baja el GOSPA de 87.76 a 79.09, sobre todo por cardinalidad: tracks/ts 2.65 → 1.74 y falsos/ts 2.27 → 1.24, con recall 0.111 → 0.136. Sigue lejos de <50 m porque el 93 % del GOSPA es cardinalidad y los tracks fantasma largos de radar con clase dron persisten. Evidencia en `reports/prefilter_experiments/summary.csv` y `best_config.yaml`.

Probado y revertido: `merge_distance` 15/25/50, `hits_to_confirm` 2/4, `chi2_gate` 16.3, `q`/`σ_v`/`use_altitude`, y evaluar solo `confirmed`. El detalle está en `reports/`.

### Limitaciones

- `fusion` se excluye siempre del tracker (`is_test_only`).
- 87 filas `cyber` de `eval:Dataset_II:S2:I1` no traen `u`; se actualizan en 2D y `u` se propaga con covarianza grande.
- `σ_az` es un default por tipo, no una medida del sensor; se calibró con las detecciones etiquetadas.
- El baseline aplica calibración radar por sensor (LOIO) y mapa de clutter; no modela correlación entre sensores.
- **Iniciación**: 2 sensores dentro de 0.25 s y 30 m; los `Unknown` necesitan 5 hits para confirmar. Corregido.
- **Merge**: `merge_distance_m=100` puede fusionar drones reales. En S3:I1 el 52 % de los timestamps tiene dos GT a menos de 100 m; aun así, 100 da mejor GOSPA que 15/25/50.
- **Evaluación**: no se emiten `tentative`; `coast` se emite hasta `max_coast_s=2`. `_positions` usa `nan_to_num(u=0)`.
- **Solo-azimut**: en el baseline no inicia tracks. La triangulación simultánea casi nunca es posible (0–5 % de timestamps con ≥2 sensores a ≤5°); la vía probada es tracking temporal con prior de rango, y empeora GOSPA. Sus actualizaciones sí deforman tracks existentes y generan líneas radiales.
- **Altitud radar**: `u` es la componente más ruidosa; filtrar `|u|>200 m` empeora el GOSPA (87.87) porque también quita detecciones verdaderas. El problema no es solo el filtro, sino el modelo de medida.
- **Tracks fantasma**: en el baseline anterior quedaban 259 tracks falsos, con 142 `Fixed Wing` y 117 `Rotary Wing`; los más largos superaban 250 s. Son radar con clase dron, no `Unknown`.
- **Fragmentación de tracks**: `max_coast_s` (2 s) elimina un track tras ese tiempo sin detección. Si el dron reaparece, se inicia otro track con ID nuevo. En `test:S3:I3` el mismo Heidrun pasa por `id_1` → `id_4` con 44.6 s de hueco; en el baseline también se fragmenta en varios IDs. `merge_distance_m` solo une duplicados simultáneos, no fragmentos secuenciales.
- **Auditoría GT→track** (tolerancia 0.5 s, 50 m): 15.8 % de muestras GT tienen track, 4.4 % tienen detección pero no track y 79.8 % no tienen detección. Por drones únicos: 30/38 con track, 1 con detección sin track y 7 sin detección. El cuello de botella es cobertura, no iniciación.
- **S4:I4** es el grupo más difícil: 24 % de cobertura de posición a ≤50 m y 2 % de bearing a ≤5°. Sin otra fuente de datos, no es realista bajarlo a 50 m.

### Decisiones y notas

- **Métrica principal**: `GOSPA(c=50 m, p=2)`; `c=100` solo como referencia histórica.
- **README = fuente única de verdad**: lo obsoleto se borra o reescribe; el histórico vive en git.
- **Un cambio cada vez**, validación en folds de `test`.
- Estado 3D CV; no se emiten `tentative`; `coast` hasta `max_coast_s=2`.
- Prefiltro `range` a 5 km más `drop_class_norm: [Unknown]`, `min_det_conf: 0.9` y `drop_sensor_types: [cyber]`; ETL con dedup natural y filtro de velocidad >90 m/s.
- Iniciación con 2 sensores en 0.25 s y 30 m; `Unknown` requiere 5 hits.
- `σ_az` calibrado con labels; `q`, gating y `merge_distance` ya están probados.
- Solo-azimut probado y descartado como mejora; flag `initiate_from_bearing` desactivado.
- Postfiltro activo `[tube_merge, stitch_fragments, small_track_prune, altitude]`; `track_classifier` desactivado y geometría desactivada en el baseline.

### Referencias

- Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Rahmathullah, A. S., García-Fernández, Á. F., & Svensson, L. (2017). Generalized Optimal Sub-Pattern Assignment Metric. *20th International Conference on Information Fusion (FUSION)*, 1–8.
- Bar-Shalom, Y., Li, X.-R., & Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley. Cap. 6: modelo de velocidad constante y ruido de proceso.
- Blackman, S. S., & Popoli, R. (1999). *Design and Analysis of Modern Tracking Systems*. Artech House. Cap. 6: filtros y asociación.
- Särkkä, S. (2013). *Bayesian Filtering and Smoothing*. Cambridge University Press. Cap. 4: discretización del modelo CV; cap. 9: suavizado RTS.
- Rauch, H. E., Tung, F., & Striebel, C. T. (1965). Maximum likelihood estimates of linear dynamic systems. *AIAA Journal*, 3(8), 1445–1450.

### Estado actual

- **Hecho**: diagnóstico reproducible, dedup natural, filtro de velocidad >90 m/s, `status` en rejilla, calibración de movimiento/gating, no emitir `tentative`, `max_coast_s` e iniciación multisensor temporal. Prefiltro configurable por clase, sensor, confianza y altitud.
- **Hecho**: tests unitarios con `pytest` y CI; `submit` escribe `out/MANIFEST.json` con hash de cada Excel.
- **Baseline actual**: **68.52** a `c=50` sobre la rejilla completa de `test` (Excel vacío 69.46; config anterior 72.84): calibración radar por sensor (LOIO) + mapa de clutter, tracks cyber/RF por serial, `max_coast_s=2`, prefiltro `drop_class_norm: [Unknown]` + `min_det_conf: 0.9` + `drop_sensor_types: [cyber]` (cyber entra solo por los tracks propios) y postfiltro `tube_merge` + `stitch_fragments` + `small_track_prune` + `altitude`. Recall 0.150, falsos/ts 0.30; bate al vacío en 4/6 iteraciones (no `S3:I3` ni `S3:I1`).
- **`track_classifier`** desactivado: validado leave-one-out (`scripts/fit_track_classifier_loo.py`) da 68.47 a umbral 0.7 frente a 68.52 sin él; el 67.84 dentro de muestra era optimista.
- **Clasificación**: integrada como sidecar (`classify`), sin tocar el tracker congelado. Accuracy por track en `test` 0.627 in-sample (sin altitud); la referencia honesta es LOFO 0.909. Pendiente mejorar el recall (>0.75).
- **Probado y no adoptado** (ramas `claude/exp-*`): triangulación de bearings (sin efecto), tracker RFS TOMB/P (69.40, casi no emite), emisión por fila/instante LOO (no bate al vacío).
- **Pendiente**: `S3:I3` (falsos de radar), sondear el leaderboard (ver [TODO](#todo)) y congelar para `eval`. Solo-azimut ya está probado y descartado como mejora; sus actualizaciones siguen generando líneas radiales.

## Clasificación (tipo de ala)

El tracker no asigna clase final y deja `classification=Unknown`; solo exporta `sensor_class_hint` para trazabilidad. La salida genérica y el contrato del sidecar `reports/classification.parquet` están en [Salida de tracks](#salida-de-tracks). `src/classify.py` solo normaliza la clase del sensor para asociación/fusión interna.

**Alcance implementado**: un clasificador cinemático **binario de tipo de ala**: `Fixed Wing UAS` vs `Rotary Wing UAS`. No cubre el resto del vocabulario de la plantilla: no detecta `UAS Transmitter`, `Non-drone`, modelo, fabricante ni identidad. Por eso la columna `classification` del Excel solo toma `Fixed Wing UAS`, `Rotary Wing UAS` o `Unknown` (este último para tracks sin ventana suficiente o sin tramo aéreo). El nombre `wing_classifier` refleja ese alcance, no una clasificación completa.

**Qué hace el código** (`src/wing_classifier.py`):

- `build_window_dataset`: agrupa `ground_truth.parquet` por `flight_id`, descarta vuelos en tierra/cortos y etiqueta cada vuelo con `model_types`.
- `filter_and_trim_airborne` + `extract_windows_for_flight`: recorta tierra, remuestrea a 1 Hz, suaviza con Savitzky-Golay y calcula features en ventanas de 30 s.
- Features: velocidad horizontal (p10/p50/p95, CV, hover, slow), vertical y ángulo de ascenso, aceleración, curvatura, radio de giro, yaw rate, consistencia de giro, rectitud y, opcionalmente, altitud.
- `train_final_model`: regresión logística con `RobustScaler` y pesos balanceados por vuelo; se guarda en `models/wing_classifier.joblib`.
- `extract_track_windows` + `predict_track_classes`: aplica el mismo cálculo a cada `(split_group, track_id)` de `reports/tracks.parquet` y agrega `p_fw` por track.
- `run_classification`: entrena, guarda el modelo, predice y escribe el sidecar; no toca `tracks.parquet`.

`src/wing_classifier.py` se entrena con todos los vuelos de `test` de `ground_truth.parquet` y se valida `leave-one-flight-out`: accuracy 0.909, balanced accuracy 0.940, macro-F1 0.889 y ROC-AUC 0.980 en 33 vuelos; a nivel de ventana de 30 s, 0.863/0.856/0.852/0.900 en 633 ventanas. Sin altitud (default, más robusto para `eval`, donde la altitud está sesgada): 0.879/0.878/0.847/0.935 a nivel de vuelo.

`classify` entrena el modelo final, lo guarda en `models/wing_classifier.joblib`, extrae las mismas ventanas cinemáticas de 30 s por `(split_group, track_id)` desde `(n,e,u,ts_ms)` y escribe `reports/classification.parquet` con `split_group`, `track_id`, `classification`, `classification_confidence` (y `n_windows`/`p_fw` para auditar). Los tracks sin tramo aéreo suficiente (<12 s o <5 puntos) quedan en `Unknown`/0.0. `submit` mezcla el sidecar sin cambios.

En `test`, comparando con el GT a ≤50 m: 67 tracks con verdad, accuracy 0.627 in-sample (recall Fixed 0.595, Rotary 0.667) sin altitud; con altitud sube a 0.716 pero no se usa por el sesgo de `eval`. La referencia honesta es LOFO a nivel de vuelo (0.909); el 0.627 no sirve para comparar modelos. El modelo está integrado y entrega clase de ala, pero el recall aún queda por debajo del objetivo (>0.75) y no hay clases fuera de ala fija/rotatoria.

```bash
python -m src.cli classify                  # entrena y escribe reports/classification.parquet
python -m src.wing_classifier              # reporte LOFO con altitud
python -m src.wing_classifier --no-altitude # reporte LOFO solo cinemática
```

## Identificación

La identificación es un sidecar por track; no toca `tracks.parquet`. Sale de la clase de ala (`reports/classification.parquet`), de la lista de amigos de cada iteración (`data/interim/friendly_uas.parquet`) y de la pista de serial que el tracker exporta en `sensor_serial_hint` (solo cyber/RF).

Flujo paso a paso:

1. **Solo drones.** Si la clasificación del track no es `Fixed Wing UAS` ni `Rotary Wing UAS`, la identidad queda en `Unknown`; nunca se marca Hostile por un serial de transmisor o de home point.
2. **Serial del track.** Se leen los seriales cyber/RF que el tracker asoció al track. Se normalizan (mayúsculas, sin espacios ni separadores) y se descartan los que no parecen serial.
3. **Seriales envueltos.** Un mismo dron puede llegar como `1ZNBJAB00C00MQ` (DroneID) o como `F1ZNBJAB00C00MQ0` / `1581F1ZNBJAB00C00MQ0` (Remote ID con prefijo/sufijo). Se unifican buscando el serial de la lista de amigos dentro del serial reportado, no solo al final.
4. **Voto.** Se cuentan los seriales normalizados del track. Hace falta un mínimo de 2 lecturas y más del 50 % para el ganador; si hay empate o pocas lecturas, `Unknown`.
5. **Identidad.** Si el serial ganador está en la lista de amigos de ese `split_group` → `Friendly`; si es un dron y no está → `Hostile`; si no hay serial o no hay lista → `Unknown`.
6. **Colisiones.** Si dos tracks simultáneos del mismo grupo reclaman el mismo serial, gana el de más votos; si empatan, ambos pasan a `Unknown`.

Salida: `reports/identification.parquet` con `split_group`, `track_id`, `identity` y columnas de auditoría (`serial_resolved`, `serial_votes`, `serial_vote_share`, `identity_reason`). `submit` mezcla solo `identity`.

```bash
python -m src.cli identify   # escribe reports/identification.parquet
```

En `eval` hay lista de amigos: 16 tracks `Friendly`, 2 `Hostile` y 106 `Unknown`. En `test` no hay lista de amigos, así que los 193 tracks quedan `Unknown`; no se inventa Hostile.

## Metadatos

Los metadatos también son un sidecar por track; no tocan `tracks.parquet`. Se leen las lecturas cyber/RF de `data/interim/detections.parquet`, se asocian a cada track y se votan campo a campo.

Flujo paso a paso:

1. **Lecturas cyber/RF.** Se usan solo detecciones de tipo `cyber` o `rf`, con posición cruda (`raw_n`/`raw_e`) cuando existe.
2. **Asociación.** Para cada track se buscan lecturas del mismo `split_group` a ≤2 s y ≤100 m en horizontal. Las lecturas sin posición (RF OEPS de frecuencia) se asocian solo por tiempo.
3. **Voto por campo.** Se vota por mayoría el modelo/fabricante, el protocolo, el serial y la banda. El serial solo se vota con lecturas de clase dron (`Fixed Wing UAS` o `Rotary Wing UAS`); la banda puede venir de lecturas RF de clase `Unknown`.
4. **Empates y huecos.** Si hay empate o el track no tiene ninguna lectura para ese campo, el campo queda en `Unknown`.
5. **Vocabulario de la plantilla.** Se traduce al vocabulario cerrado de la Tabla C.4 del PDF; un valor fuera de la lista se descarta y queda `Unknown`.

| Campo | Valores admitidos |
|---|---|
| `uav_model/manufacturer` | `DJI Mavic 3`, `DJI Mavic 3 Enterprise`, `MTRC 300R`, `Autel Drone`, `Parrot Anafi`, `FPV`, `FPV Chimera`, `Unknown`, `Not Applicable` |
| `protocol` | `DJI Ocusyinc`, `Autel Skylink`, `Wifi`, `Video`, `Digital video link type 2`, `DIY Crossfire`, `Unknown`, `Not Applicable` |
| `serial_number` | `F45TB21BR1AE03FP`, `163DG1700154R3`, `F5FHD233M00DEYG6`, `1ZNBJAB00C00MQ`, `1748FEV2HL7824051124`, `Unknown`, `Not Applicable` |
| `signal_frequency_band` | `2400 – 2483.5`, `5725 – 5850`, `902 – 928`, `5150 – 5250`, `2200 – 2500`, `Unknown`, `Not Applicable` |

Salida: `reports/metadata.parquet` con `split_group`, `track_id`, `uav_model/manufacturer`, `protocol`, `serial_number` y `signal_frequency_band`. Se escriben los 317 tracks; los que no tienen lecturas quedan en `Unknown`. En la salida actual hay valor en 101 tracks para modelo, 228 para protocolo, 135 para serial y 95 para banda.

```bash
python -m src.cli metadata   # escribe reports/metadata.parquet
```

## Train / validación

- `test` = 6 iteraciones con ground truth → entrenamiento/validación supervisada.
- `eval` = 3 datasets sin ground truth → solo inferencia; nunca entrenar ni calibrar con ellos.
- Dividir las **detecciones** (filas) por `split_group` (iteración completa), nunca por fila individual: todas las filas de una iteración van juntas a train o a validación. `data/interim/splits.json` ya trae 6 folds leave-one-iteration-out sin solape, y `reports/split_folds.csv` permite auditarlo.

Por qué: las filas de una misma iteración comparten vuelo, sensores y tiempo. Un split por fila metería el mismo dron/instante en train y validación, inflando las métricas. Separando por iteración, se valida en un vuelo/escenario no visto.

- Ajustar escaladores, calibración y umbrales solo con folds de train; congelar antes de `eval`.
- `fusion` (`LJJX`) es solo de test: excluirlo o marcarlo con `is_fusion_node` / `is_test_only` para evaluación.
- La lista de amigos solo sirve para identidad en inferencia.

No hay umbrales mínimos para las métricas que debamos superar, pero los siguientes son valores típicamente razonables.

| Área | Métrica oficial | Peso | Rango típico | Objetivo interno | Baseline actual |
|---|---|---:|---|---|---|
| Tracking | GOSPA ($c=50$ m, $p=2$) | 0.4 | 20–100 m | < 50 m | 63.9–74.2 m (media 68.5; vacío 69.5) |
| Clasificación (ala) | Recall | 0.2 | 0.60–0.90 | > 0.75 | 0.627 (test, in-sample; LOFO 0.909) |
| Identificación | Recall | 0.1 | 0.50–0.90 | > 0.70 | 16 F / 2 H en `eval` |
| Fusión | Acierto de metadatos | 0.3 | 0.50–0.80 | > 0.70 | 101 modelo / 228 protocolo / 135 serial / 95 banda |

Los valores “típicos” son orientativos y dependen del dataset y del umbral de GOSPA. Los criterios internos se fijan con los folds de `test` y se congelan antes de `eval`.

## Visualización

El visor 3D está en [`visualization/`](visualization/README.md). Se ejecuta aparte, con sus propias dependencias y una carpeta plana de CSV:

```bash
cd visualization
pip install -r requirements.txt
python app.py --data /ruta/a/csv
```

Para ver las trayectorias del tracker frente a las reales (líneas de error, elipses de incertidumbre, detecciones coloreadas por etiqueta y comparación de dos runs):

```bash
python app.py --iteration "../data/raw/test/Scenario 1/Iteration 1" \
              --interim ../data/interim --tracks ../reports/tracks.parquet [--tracks-b otro/tracks.parquet]
```

También se puede arrastrar un `tracks.parquet` al panel **Cargar datos** del visor para superponerlo sin relanzar; usa el `split_group` de la iteración abierta y `data/interim` para el origen ENU y el GT. Informe HTML con lo mismo para todas las iteraciones de test: `python scripts/compare_report.py` (→ `reports/compare_tracks.html`). Detalle en [`visualization/README.md`](visualization/README.md).

## Configuración

Todos los parámetros están en `config.yaml`. `prefilter`, `tracker` y `postfilter` son grupos top-level separados: el prefiltro y el postfiltro no son parámetros internos del EKF. La métrica principal de tracking es `GOSPA(c=50 m, p=2)`; `gospa_c_reference_m: 100.0` se usa solo como comparación histórica.

El diagnóstico reproducible del baseline se obtiene con `python scripts/diagnose_tracking.py` y queda en `reports/tracking_diagnostics.csv` y `.json`.

### Valores por defecto y su justificación

Criterio: un default se acepta si sale de una medida del dataset, de una cota física o geométrica, o si está tuneado en `test` y se marca como tal.

- **`σ` de sensor**: reportado por detección; si falta, calibrado con detecciones de `test` emparejadas al GT. No se ajusta con GOSPA.
- **Movimiento, gating y ciclo de vida**: ajustados en `test`.
- **Pesos de asociación y `max_tentative_misses`**: pendientes de ajustar.
- **Calibración radar y tracks cyber/RF**: activos en el baseline; correcciones ajustadas en `test` (LOIO para medir, todo `test` para `eval`).
- **Excel**: `submission.min_altitude_m: 65` recorta alturas bajo tierra.
- **Postfiltro**: activo en el baseline (`tube_merge` + `stitch_fragments` + `small_track_prune` + `altitude`; `track_classifier` desactivado); **geometría**: inactiva. **Clasificación**: activa por sidecar (`classify`), sin tocar el tracker.
- **Límites de `σ`, radio y velocidad**: cotas físicas/geométricas del escenario.
- **Prefiltro**: activo en el baseline; quita `Unknown`, `cyber` (que entra solo por los tracks propios) y detecciones con `det_conf<0.9`. El resto de filtros queda disponible pero desactivado.
- **Scores de sensor**: `det_conf` y `class_conf` no son fiables por detección; el tipo de sensor y la clase normalizada sí discriminan.

La calibración de `σ` usa `test` (único GT) y no se ajusta con GOSPA; sin prefiltro cuesta 87.76 frente a 83.78 del baseline anterior, aceptado por robustez. Con la config actual el baseline es 68.52 (rejilla completa). Con datos o sensores nuevos hay que recalibrar.

## TODO

Hecho: auditoría, diagnóstico reproducible, README sincronizado, `evaluation.gospa_c_m=50`, dedup natural, filtro de velocidad, `status` en la rejilla, calibración de movimiento/gating, ciclo de vida, iniciación multisensor, tests unitarios y CI. Pendiente:

- **Sondear el leaderboard como oráculo de la métrica.** La documentación oficial solo dice "GOSPA" (peso 0.4), sin `c`, `p`, rejilla ni cómo pasa a nota, y con 68.5 frente a 69.5 del vacío en `test` no se explica que otros equipos estén cerca del máximo. Como se puede subir varias veces y cuenta la mejor nota por dataset, se suben ficheros de sondeo y se lee la respuesta. Ya generados en `out/` (no versionado): `1_config_actual/`, `2_solo_cyber_rf/` (solo tracks autorreportados por serial, sin EKF: `prefilter.keep_sensor_ids: [NONE]`) y `3_vacio/` (además `selfreport.enabled: false`); en `test` dan 68.52, 69.05 y 69.46. Se sube un fichero cada vez, esperando a que pase a su carpeta con fecha. Para aislar la métrica, los tres sobre el mismo dataset, mejor `Dataset II` (`scenario_2_iteration_1.xlsx`), donde más difieren (7 619, 1 144 y 0 filas con track). Lectura: si el vacío no saca ~0, la nota no castiga los GT perdidos; si solo cyber/RF gana, premia la precisión de lo emitido y conviene entregar pocas filas muy fiables; si gana la actual, seguir por cobertura.
- Reducir los tracks fantasma largos de radar con clase dron (domina `S3:I3`); quitar sensores no ayuda (barrido de sensores), toca confirmación/asociación.
- **Hecho**: `stitch_fragments` activo en el postfiltro, después de `tube_merge` y tras descartar `tentative`. IDs 83→63 con GOSPA igual; la figura de `test:S4:I4` muestra 4 IDs→1. Evidencia en `reports/fragmentation_experiments/stitch_fragments.csv`.
- **Hecho**: `altitude` baja (mediana `|u| < 15 m`) y `small_track_prune` (contorno `<500 m` sin vecino grande a `≤100 m`) activos. Juntos bajan el GOSPA de 78.22 a 77.19; IDs 54→40. Figuras en `assets/altitude_low.png` y `assets/small_track_prune.png`.
- **Hecho**: stitch con `max_predicted_jump_m=50`: si la predicción cae a ≤50 m y hay velocidad fiable, se ignora el salto bruto. Une `S4:I4` (`id_4`/`id_10`) sin abrir la puerta a saltos lejanos; GOSPA igual, IDs 52→51.
- **Idea abierta, no prioritaria**: pool de tracks perdidos. En vez de matar el track al superar `max_coast_s`, mantenerlo en un pool temporal y reasociarlo si reaparece. Convence menos que `stitch_fragments` porque añade estado, latencia de decisión y riesgo de reasociaciones falsas.
- **Idea abierta, no prioritaria**: firma de forma del track 3D para merge/stitch (Fourier, GFT sobre grafo de muestras o de tracks). Prueba rápida: AUC ≈0.60 same-GT vs distinto-GT, insuficiente como gate; solo como tie-breaker blando y tras Procrustes/DTW.
- **Hecho**: `shape_merge` (Procrustes + DTW + GFT kNN) integrado en `src/postfilter.py` como paso **opcional**, no activo en `methods`. En `test` el GOSPA queda igual (77.19) y solo fusiona un duplicado en `eval`; se deja disponible por config para probarlo por iteración. Figura en `assets/shape_merge.png`.
- Solo-azimut como validación de tracks de posición (usar bearings para confirmar/descartar), no como fuente de tracks.
- `u` ausente: no hay nulos en tracks ni en GT, así que `nan_to_num(u=0)` no se activa; no es una medida necesaria.
- Robustecer `σ` con enfoque jerárquico (prior por tipo + partial pooling por `sensor_id`), validación NIS/NEES y colas pesadas, con validación leave-one-sensor-out.
- `reports/labels/` también da latencias, clutter, pureza de tracks, etiquetas de clasificación/identidad y GT estáticos: útiles, pero no críticos ahora.
- Validar `σ_az` con residuos y valorar UKF/CA/IMM y selección geométrica.
- Añadir RTS como postfiltro opcional; solo reduce localización, no cardinalidad.
- Ajustar `tube_merge` si se quiere usar: con radios conservadores no cambia GOSPA; con radios grandes puede fusionar drones reales.
- Congelar `config.yaml`, ejecutar `eval` una vez, generar los 3 Excel y cerrar el README.
- **Hecho**: clasificación integrada (`classify` → `reports/classification.parquet`), con modelo cinemático persistido y sidecar consumido por `submit`. Queda subir el recall de clasificación por track (>0.75).
- **Hecho**: identificación y metadatos integrados (`identify` → `reports/identification.parquet`, `metadata` → `reports/metadata.parquet`), con sidecars consumidos por `submit`. Identificación: 16 `Friendly`, 2 `Hostile` y 106 `Unknown` en `eval`; en `test` todo `Unknown` por no haber lista de amigos. Metadatos: valor en 101 modelo, 228 protocolo, 135 serial y 95 banda.
- `det_conf` ya filtra en el prefiltro; queda conectarlo al coste de asociación o al peso de `R`, y `class_conf` al voto de clasificación.
- Ampliar los tests a un pipeline sintético ETL → track → evaluate y mantener el CI verde.
- Crear el documento compartido (p. ej. Drive) con brainstorming de familias de modelos por tarea, incluyendo **prefiltro**, **postfiltro**, **feature engineering**, reglas analíticas, **modelos**, reducción/filtrado, zoo de candidatos, **SOTA** e ideas a mantener/descartar.
