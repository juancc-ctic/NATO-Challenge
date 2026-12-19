# `exp/fusion-association` — fusión y asociación

## Hipótesis

Usar `fusion`, `cyber` y `RF` por serial, y asociación por clase/serial/geometría,
sube recall y baja GOSPA.

## Evidencia

| Fuente | Cobertura GT | Comentario |
|---|---:|---|
| `radar` | 26.4 % 3D / 35.3 % 2D a 50 m | fuente principal |
| `fusion` | 0.00–0.23 por dron; 0.67–0.91 en azules | solo `test` |
| `cyber` | 0.00 (posiciones estáticas de receptor/piloto) | no aporta |
| `RF`/`acústico`/`cámara` | solo-azimut; no inicia en baseline | no aporta posición |

Configuraciones: `top002` (radar + fusion, sin cyber/rf/acústico) **68.402**;
`top016` (radar + acústico) **67.843**; `top018` (radar + fusion + other)
68.18; baseline con `selfreport` cyber/RF **68.515**.

## Conclusión

**Descartada como cambio de orden de magnitud.** La fusión ayuda a los azules de
`test`, pero no existe en `eval` y no cubre a los rojos. La asociación por serial
solo aplica a cyber/RF, que no dan posición de dron. El siguiente paso es usar
`track_id_raw`/`object_id` del radar como pista de asociación multi-frame, no como
fuente de posición.
