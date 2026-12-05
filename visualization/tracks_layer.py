"""Capa de trayectorias estimadas (tracker) y comparación con el GT para el visor.

Carga `reports/tracks.parquet` (uno o dos runs), el GT y las etiquetas del
interim del ETL, y lo deja todo en las coordenadas del visor:

- Los tracks están en ENU con el origen del ETL (`data/interim/origins.json`).
  El visor usa otro origen (mediana de sensores y drones). Para no mezclarlos,
  los tracks se pasan a lat/lon con su origen y se reproyectan con el del visor.
- La comparación (emparejamiento, errores, cobertura) se calcula con
  `src/compare.py` en ENU del ETL, igual que el evaluador.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compare import (add_geodetic, detections_vs_tracks, horizontal_ellipse, load_origins,  # noqa: E402
                         run_compare)

_DRONE_RE = re.compile(r"DroneTag_([A-Z]+)_\d{6}_(\d{4})_\d{4}_(.+?)(?:-\d+)?$")
TRACK_COLORS = ["#ffe066", "#7cf29a", "#c9a2ff", "#5fe1d3", "#ff9de2", "#d9f27c", "#ffc285", "#a0d8ff",
                "#f7f7f7", "#b5f5c8"]
# Detecciones sin track: un color por sensor, distintos de los de tracks y drones.
ORPHAN_COLORS = ["#ff5c5c", "#ff9f1c", "#2ec4b6", "#f15bb5", "#00bbf9", "#c77dff", "#80ed99", "#e9c46a",
                 "#ef476f", "#06d6a0"]
DET_COLUMNS = ["row_uid", "split_group", "sensor_id", "sensor_type", "ts_ms", "n", "e", "raw_n", "raw_e",
               "has_position", "az_deg", "sensor_n", "sensor_e", "has_sensor_location", "lat", "lon", "alt_m",
               "raw_lat", "raw_lon", "raw_alt_m"]


def viewer_drone_key(drone_key: str) -> str:
    """`test:S1:I1:DroneTag_RED_240916_0731_0736_FPV` -> `RED · FPV 07:31` (clave de dron del visor).

    Debe coincidir con `data_loader._read_drone`.
    """
    stem = str(drone_key).split(":")[-1]
    m = _DRONE_RE.search(stem)
    return f"{m.group(1)} · {m.group(3)} {m.group(2)[:2]}:{m.group(2)[2:]}" if m else stem


def infer_split_group(iteration_dir: str) -> str | None:
    """Deduce `test:S1:I1` de una ruta `.../Testing datasets/Scenario 1/Iteration 1`."""
    path = str(iteration_dir).replace("\\", "/")
    sc = re.search(r"Scenario\s*(\d+)", path)
    it = re.search(r"Iteration\s*(\d+)", path)
    if not (sc and it):
        return None
    # Vale para la estructura del reto ("Testing datasets/…") y la del repo ("data/raw/test/…").
    if "Testing" in path or re.search(r"/test/", path, re.IGNORECASE):
        return f"test:S{sc.group(1)}:I{it.group(1)}"
    ds = re.search(r"Dataset\s*([IVX]+)", path)
    return f"eval:Dataset_{ds.group(1)}:S{sc.group(1)}:I{it.group(1)}" if ds else None


@dataclass
class Run:
    name: str
    tracks: pd.DataFrame                    # 1 fila por (track, segundo) en coords del visor
    colors: dict = field(default_factory=dict)
    compare: dict = field(default_factory=dict)  # tablas de src.compare (vacío si no hay GT)
    durations: pd.Series = field(default_factory=pd.Series)  # duración de cada track (s)
    orphans: pd.DataFrame = field(default_factory=pd.DataFrame)  # detecciones sin track cerca, coords del visor
    orphan_stats: pd.DataFrame = field(default_factory=pd.DataFrame)  # resumen por sensor
    seen_by: dict = field(default_factory=dict)  # track_id -> "D·NYTF 120 · D·LJJX 40" (sensores que lo ven)
    # Rellenados por prepare_for_playback (una vez al cargar) para que cada frame solo corte:
    groups: dict | None = None              # track_id -> filas del track ordenadas por ts (+ hover)
    color_idx: dict = field(default_factory=dict)  # track_id -> índice en TRACK_COLORS
    pairs_sorted: pd.DataFrame | None = None       # compare["pairs"] ordenado por ts_ms
    ellipses: dict | None = None            # track_id -> elipses 2σ de cada fila (se calcula al usarla)
    errors: pd.DataFrame | None = None      # segmentos dron↔track por segundo (se calcula al usarlos)


@dataclass
class TrackLayer:
    split_group: str
    runs: dict                              # nombre -> Run
    gt_has: bool
    labelled: pd.DataFrame                  # detecciones con posición y etiqueta, coords del visor
    gt_view: dict                           # drone_key -> clave de dron del visor
    sensor_precision: dict = field(default_factory=dict)  # sensor_id -> % de sus detecciones que son drones (test)


def _to_view(frame: pd.DataFrame, ds, t0: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    out["ve"], out["vn"] = ds.proj.enu(out["lon"].to_numpy(), out["lat"].to_numpy())
    out["z_raw"] = out["alt_m"]
    out["z_agl"] = out["alt_m"] - ds.ground_ref
    out["ts"] = (pd.to_datetime(out["ts_ms"], unit="ms") - t0).dt.total_seconds()
    # 0,1 m basta para dibujar y el JSON de cada frame pesa mucho menos.
    for c in ("ve", "vn", "z_raw", "z_agl"):
        out[c] = out[c].round(1)
    return out


def sensor_short(sensor_id) -> str:
    """'Delta_NYTF' -> 'D·NYTF' (Charlie/Delta tienen nodos con el mismo nombre)."""
    site, _, node = str(sensor_id).partition("_")
    return f"{site[:1]}·{node}" if node else str(sensor_id)


def _seen_by(d) -> dict:
    """track_id -> texto 'D·NYTF 120 · D·LJJX 40': detecciones de cada sensor dentro de su puerta.

    El tracker no guarda qué sensores alimentan cada track; esto lo deduce con las mismas
    puertas que el etiquetado. Es "qué sensores lo ven", no la asociación exacta del tracker.
    """
    near = d[d["near"] & d["track"].notna()]
    if near.empty:
        return {}
    counts = near.groupby(["track", "sensor_id"]).size().reset_index(name="n")
    out = {}
    for tid, g in counts.groupby("track"):
        g = g.sort_values("n", ascending=False)
        out[str(tid)] = " · ".join(f"{sensor_short(r.sensor_id)} {r.n}" for r in g.itertuples())
    return out


def _orphans(dets, tracks, cfg, real, precision, ds, t0):
    """Detecciones sin ningún track cerca (con los tracks completos, a 100 ms), resumen por sensor
    y qué sensores ven cada track."""
    if dets is None or dets.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    near = detections_vs_tracks(dets, tracks, cfg)
    d = dets.join(near)
    d = d[d["mode"].notna()].copy()
    d["real"] = d["row_uid"].map(real).fillna(False).astype(bool) if real is not None else False
    seen = _seen_by(d)
    rows = []
    for sid, g in d.groupby("sensor_id"):
        r = {"Sensor": str(sid).replace("_", " "), "Tipo": str(g.sensor_type.iloc[0]), "Detecciones": len(g),
             "Sin track": int((~g.near).sum()), "% sin track": float((~g.near).mean() * 100)}
        if real is not None:
            dr = g[g.real]
            r["Drones sin track"] = f"{int((~dr.near).sum())} de {len(dr)}" if len(dr) else "–"
        else:
            prec = precision.get(sid)
            r["% drones en test"] = prec if prec is not None else np.nan
        rows.append(r)
    stats = pd.DataFrame(rows).sort_values("Sin track", ascending=False) if rows else pd.DataFrame()
    # Para dibujar: solo las de sensores con posición (las de solo rumbo no tienen punto).
    o = d[(d["mode"] == "pos") & ~d["near"]].copy()
    if len(o):
        o["lat"] = o["lat"].fillna(o["raw_lat"])
        o["lon"] = o["lon"].fillna(o["raw_lon"])
        o["alt_m"] = o["alt_m"].fillna(o["raw_alt_m"])
        o = o[o.lat.notna() & o.lon.notna()]
        o = _to_view(o, ds, t0)
    return o, stats, seen


def _load_run(name, path, group, origins, gt, ds, t0, cfg, dets=None, real=None, precision=None) -> Run:
    tracks = pd.read_parquet(path)
    tracks = tracks[tracks.split_group == group].copy()
    tracks["track_id"] = tracks.track_id.astype(str)
    compare = run_compare(tracks, gt, cfg) if len(gt) and len(tracks) else {}
    orphans, orphan_stats, seen = (_orphans(dets, tracks, cfg, real, precision or {}, ds, t0)
                                   if len(tracks) else (pd.DataFrame(), pd.DataFrame(), {}))
    durations = (tracks.groupby("track_id").ts_ms.agg(lambda x: x.max() - x.min()) / 1000.0) if len(tracks)         else pd.Series(dtype=float)
    # Para dibujar basta 1 punto por segundo y track.
    tracks["sec"] = tracks.ts_ms // 1000
    draw = tracks.sort_values("ts_ms").drop_duplicates(["track_id", "sec"])
    draw = _to_view(add_geodetic(draw, origins), ds, t0)
    ids = sorted(draw.track_id.unique())
    colors = {tid: TRACK_COLORS[i % len(TRACK_COLORS)] for i, tid in enumerate(ids)}
    return Run(name=name, tracks=draw, colors=colors, compare=compare, durations=durations,
               orphans=orphans, orphan_stats=orphan_stats, seen_by=seen)


def load_run_frame(name, tracks, group, origins, gt, ds, t0, cfg) -> Run:
    """Construye un `Run` a partir de un DataFrame de tracks ya cargado."""
    tracks = tracks.copy()
    if "split_group" in tracks.columns:
        tracks = tracks[tracks["split_group"].astype(str) == str(group)].copy()
    if tracks.empty:
        return Run(name=name, tracks=pd.DataFrame(), colors={}, compare={}, durations=pd.Series(dtype=float))
    tracks["track_id"] = tracks["track_id"].astype(str)
    compare = run_compare(tracks, gt, cfg) if len(gt) and len(tracks) else {}
    durations = (tracks.groupby("track_id").ts_ms.agg(lambda x: x.max() - x.min()) / 1000.0)
    # Para dibujar basta 1 punto por segundo y track.
    tracks["sec"] = tracks.ts_ms // 1000
    draw = tracks.sort_values("ts_ms").drop_duplicates(["track_id", "sec"])
    draw = _to_view(add_geodetic(draw, origins), ds, t0)
    ids = sorted(draw.track_id.unique())
    colors = {tid: TRACK_COLORS[i % len(TRACK_COLORS)] for i, tid in enumerate(ids)}
    return Run(name=name, tracks=draw, colors=colors, compare=compare, durations=durations)


def load_origins_for(interim: str):
    """Carga `origins.json` del interim para reproyectar tracks ENU."""
    return load_origins(Path(interim) / "origins.json")


def load_gt_for(interim: str, split_group: str) -> pd.DataFrame:
    """Carga el GT de una iteración concreta desde el interim."""
    gt = pd.read_parquet(Path(interim) / "ground_truth.parquet")
    return gt[gt.split_group == split_group]


def load_layer(ds, t0, interim: str, split_group: str, tracks_paths: dict, cfg=None) -> TrackLayer:
    """Carga runs, comparación y detecciones etiquetadas de una iteración."""
    interim = Path(interim)
    origins = load_origins(interim / "origins.json")
    gt = pd.read_parquet(interim / "ground_truth.parquet")
    gt = gt[gt.split_group == split_group]
    det_all = pd.read_parquet(interim / "detections.parquet", columns=DET_COLUMNS)
    dets = det_all[det_all.split_group == split_group].reset_index(drop=True)

    # Etiquetado (si existe): qué detecciones son de un dron real, y fiabilidad de cada sensor en test.
    lab_path = interim / "detection_labels.parquet"
    lab_all = pd.read_parquet(lab_path) if lab_path.exists() else pd.DataFrame()
    real, precision = None, {}
    if len(lab_all):
        t = lab_all[lab_all.split_group.str.startswith("test")
                    & lab_all.label_status.isin(["matched", "ambiguous", "clutter"])]
        precision = (t.label_status.isin(["matched", "ambiguous"]).groupby(t.sensor_id).mean() * 100).to_dict()
        if len(gt):
            g = lab_all[lab_all.split_group == split_group]
            real = g.set_index("row_uid").label_status.isin(["matched", "ambiguous"])

    runs = {name: _load_run(name, p, split_group, origins, gt, ds, t0, cfg, dets, real, precision)
            for name, p in tracks_paths.items() if p}

    labelled = pd.DataFrame()
    if len(lab_all):
        lab = lab_all[lab_all.split_group == split_group]
        det = dets[["row_uid", "lat", "lon", "alt_m", "has_position"]]
        lab = lab.merge(det, on="row_uid", how="left")
        lab = lab[lab.has_position.fillna(False) & lab.lat.notna() & lab.lon.notna()]
        if len(lab):
            labelled = _to_view(lab, ds, t0)
            labelled["drone_view"] = labelled.label_drone_key.map(
                lambda k: viewer_drone_key(k) if isinstance(k, str) else None)
    gt_view = {k: viewer_drone_key(k) for k in gt.drone_key.unique()}
    return TrackLayer(split_group=split_group, runs=runs, gt_has=len(gt) > 0, labelled=labelled, gt_view=gt_view,
                      sensor_precision=precision)


def orphan_traces(go, layer, run_name, t_now, t_lo, zc, z_max, include_radar=False):
    """Detecciones con posición sin ningún track cerca, con una x del color de su sensor.

    Los radares se excluyen por defecto: su ruido (pájaros, ecos) es lo que el tracker *debe* ignorar.
    """
    run = layer.runs.get(run_name)
    if run is None or run.orphans.empty:
        return []
    o = _tslice(run.orphans, t_lo, t_now)
    if not include_radar:
        o = o[o.sensor_type != "radar"]
    o = o[o[zc].fillna(0) <= z_max]
    sensors = sorted(run.orphans.sensor_id.unique())
    colors = {s: ORPHAN_COLORS[i % len(ORPHAN_COLORS)] for i, s in enumerate(sensors)}
    traces = []
    for sid, g in o.groupby("sensor_id"):
        unit = np.where(g["mode"] == "pos", " m", "°")
        err = np.where(g["no_tracks"], "ningún track activo",
                       g["err"].round(0).astype("Int64").astype(str).to_numpy() + unit)
        cols = [err]
        extra = ""
        if layer.gt_has:
            cols.append(np.where(g["real"], "sí (según el etiquetado)", "no consta"))
            extra = "<br>¿Era un dron real?: %{customdata[1]}"
        name = str(sid).replace("_", " ")
        traces.append(go.Scatter3d(
            x=g.ve, y=g.vn, z=g[zc].fillna(0), mode="markers", meta="orphans",
            marker=dict(size=3.5, color=colors[sid], symbol="x", opacity=0.9),
            name=f"Sin track · {name}", customdata=np.stack(cols, -1), _t=g.ts.to_numpy(), _m="win", _s=True,
            hovertemplate=f"<b>Sin track · {name}</b><br>Track más cercano: %{{customdata[0]}}{extra}<extra></extra>"))
    return traces


def _tslice(df, t_lo, t_hi, col="ts"):
    """Filas con t_lo <= col <= t_hi de un DataFrame ordenado por `col` (búsqueda binaria)."""
    v = df[col].to_numpy()
    return df.iloc[np.searchsorted(v, t_lo, "left"):np.searchsorted(v, t_hi, "right")]


def _sort_ts(df, col="ts"):
    return df.sort_values(col, kind="stable").reset_index(drop=True) if len(df) and col in df else df


def prepare_for_playback(layer):
    """Deja todo ordenado por tiempo y los tracks agrupados, para que cada frame del Play solo corte.

    Se llama una vez al cargar. Sin esto, cada frame filtraba y agrupaba las tablas enteras.
    """
    if layer is None:
        return
    layer.labelled = _sort_ts(layer.labelled)
    for run in layer.runs.values():
        run.orphans = _sort_ts(run.orphans)
        groups = {}
        for tid, g in run.tracks.groupby("track_id", sort=True):
            g = g.sort_values("ts", kind="stable").reset_index(drop=True)
            hint = g["sensor_class_hint"] if "sensor_class_hint" in g.columns else g["classification"]
            sigma = np.sqrt(np.clip(g.C_nn.to_numpy() + g.C_ee.to_numpy(), 0, None)).round(1)
            # Sin HTML en el dato (el JSON lo escapa y pesa el triple); la plantilla pone el formato.
            # "Pista sensor" solo si el tracker la da (Unknown no aporta nada en el hover).
            h = hint.fillna("Unknown").astype(str)
            pista = ("Pista sensor: " + h + " · ").where(~h.str.lower().isin(["unknown", "none", "nan", ""]), "")
            g["hover"] = (pista + "1σ horizontal " + sigma.astype(str) + " m").to_numpy()
            g["hover_id"] = str(tid)
            g["seen"] = run.seen_by.get(str(tid), "ningún sensor dentro de la puerta")
            groups[tid] = g
        run.groups = groups
        run.color_idx = {tid: TRACK_COLORS.index(c) if c in TRACK_COLORS else 0 for tid, c in run.colors.items()}
        if run.compare and "pairs" in run.compare:
            run.pairs_sorted = _sort_ts(run.compare["pairs"], "ts_ms")


def _track_colorscale():
    """Escala por escalones: el valor k+0.5 pinta el color k de TRACK_COLORS (una sola traza para todos)."""
    n = len(TRACK_COLORS)
    out = []
    for i, c in enumerate(TRACK_COLORS):
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


TRACK_SCALE = _track_colorscale()


# Reproducción en el navegador: cada traza lleva el periodo completo y, por punto, su tiempo (`_t`).
# El JS del visor (app.py) oculta en cada frame lo que no toca. Modos (`_m`):
#   "win"  -> puntos con t_inicio <= ts <= t (t_inicio = -inf en acumulado, t - ventana en deslizante)
#   "all"  -> puntos con ts <= t, ignora la ventana (trayectoria real del dron)
#   "last" -> por grupo (`_g`), solo el instante más reciente con t - `_d` < ts <= t (posición actual,
#             elipse, línea de error)
FAR = 1e12


def _ellipse_cache(run):
    """Elipse 2σ (sin escalar) de cada fila de cada track, calculada una vez por run."""
    if getattr(run, "ellipses", None) is not None:
        return run.ellipses
    out = {}
    for tid, g in run.groups.items():
        ts, cx, cy, zr, za, oe, on, txt = [], [], [], [], [], [], [], []
        for row in g.itertuples():
            # 16 lados bastan para verla y la escena (todo el periodo) pesa 5 veces menos que con 36.
            pts = horizontal_ellipse(row.C_nn, row.C_ne, row.C_ee, k=2.0, n_points=17)
            if not len(pts):
                continue
            m = len(pts) + 1
            ts.append(np.full(m, row.ts)); cx.append(np.full(m, row.ve)); cy.append(np.full(m, row.vn))
            zr.append(np.full(m, row.z_raw)); za.append(np.full(m, row.z_agl))
            oe.append(np.append(pts[:, 1], np.nan)); on.append(np.append(pts[:, 0], np.nan))
        if ts:
            out[tid] = {k: np.concatenate(v) for k, v in
                        dict(ts=ts, cx=cx, cy=cy, z_raw=zr, z_agl=za, oe=oe, on=on).items()}
    run.ellipses = out
    return out


def _error_cache(run, layer, ds):
    """Segmentos dron real ↔ track que lo sigue, uno por dron y segundo, calculados una vez por run."""
    if getattr(run, "errors", None) is not None:
        return run.errors
    run.errors = pd.DataFrame()
    pairs = getattr(run, "pairs_sorted", None)
    if pairs is None or pairs.empty:
        return run.errors
    p = pairs.copy()
    t0ms = int(pd.Timestamp(ds.t0).value // 1_000_000)
    p["ts"] = (p.ts_ms - t0ms) / 1000.0
    p["sec"] = p.ts_ms // 1000
    p = p.drop_duplicates(["drone_key", "sec"], keep="last")
    rows = []
    for (dk, tid), g in p.groupby(["drone_key", "track_id"]):
        dr = ds.drones.get(layer.gt_view.get(dk))
        tr = run.groups.get(str(tid))
        if dr is None or tr is None or dr.df.empty or tr.empty:
            continue
        ts = g.ts.to_numpy()
        i = np.searchsorted(dr.df.ts.to_numpy(), ts, "right") - 1
        j = np.searchsorted(tr.ts.to_numpy(), ts, "right") - 1
        ok = (i >= 0) & (j >= 0)
        if not ok.any():
            continue
        gd, tt = dr.df.iloc[i[ok]], tr.iloc[j[ok]]
        rows.append(pd.DataFrame({
            "ts": ts[ok], "drone": dk, "ge": gd.e.to_numpy(), "gn": gd.n.to_numpy(),
            "gz_raw": gd.z_raw.to_numpy() if "z_raw" in gd else gd.z_agl.to_numpy(), "gz_agl": gd.z_agl.to_numpy(),
            "te": tt.ve.to_numpy(), "tn": tt.vn.to_numpy(), "tz_raw": tt.z_raw.to_numpy(),
            "tz_agl": tt.z_agl.to_numpy(), "dist": g.dist_m.to_numpy()[ok]}))
    if rows:
        run.errors = pd.concat(rows, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    return run.errors


DASH_M, GAP_M = 60.0, 40.0   # trazo y hueco de la línea discontinua de los tracks (metros)


def _dashed(x, y, z, ts, dash=DASH_M, gap=GAP_M):
    """Corta la polilínea de un track en trazos de `dash` m separados por `gap` m.

    Plotly 3D (WebGL) apenas respeta line.dash: los tracks salían como rayas sólidas sueltas.
    Aquí la discontinuidad va en la geometría (cortes con NaN), así se ve igual con cualquier zoom.
    Devuelve x, y, z, tiempo interpolado y el índice del punto original de cada vértice (-1 en cortes).
    """
    n = len(x)
    seg = np.hypot(np.hypot(np.diff(x), np.diff(y)), np.diff(z)) if n > 1 else np.array([])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1] if n else 0.0
    nan1 = np.array([np.nan])
    if n < 2 or L <= 0:
        return (np.append(x, np.nan), np.append(y, np.nan), np.append(z, np.nan), np.append(ts, np.nan),
                np.append(np.arange(n), -1))
    parts = []
    for a in np.arange(0.0, L, dash + gap):
        b = min(a + dash, L)
        inner = s[(s > a) & (s < b)]
        parts.append(np.concatenate([[a], inner, [b]]))
    pos = np.concatenate([np.append(q, np.nan) for q in parts])
    ok = ~np.isnan(pos)
    out = [np.full(len(pos), np.nan) for _ in range(4)]
    for o, v in zip(out, (x, y, z, ts)):
        o[ok] = np.interp(pos[ok], s, v)
    idx = np.full(len(pos), -1)
    idx[ok] = np.clip(np.searchsorted(s, pos[ok], "right") - 1, 0, n - 1)
    out[0], out[1] = out[0].round(1), out[1].round(1)
    return out[0], out[1], out[2], out[3], idx


def track_traces(go, layer: TrackLayer, run_name: str, t_now: float, t_lo: float, zc: str, z_max: float,
                 opts: list, ds, drone_colors: dict, ell_scale: float = 1.0, min_dur: float = 0.0):
    """Trazas 3D del periodo completo: tracks estimados, posición actual, elipses 2σ y líneas de error.

    `t_now`/`t_lo` se ignoran: el recorte por tiempo lo hace el navegador con `_t` (ver arriba).
    `ell_scale` amplía la elipse solo para verla (radio 2σ típico ~10 m en escenas de ~3 km);
    la leyenda indica la ampliación para no confundirla con la incertidumbre real.
    Todos los tracks van en una sola traza (color por punto): Plotly 3D dibuja más rápido pocas trazas.
    """
    traces = []
    run = layer.runs.get(run_name)
    if run is None:
        return traces
    if getattr(run, "groups", None) is None:
        prepare_for_playback(layer)
    # Filtro de duración mínima: oculta los tracks cortos (suelen ser ruido) para ver qué quedaría
    # si el postfiltro los eliminara. Solo afecta a lo que se dibuja, no a las métricas.
    keep = set(run.durations[run.durations >= float(min_dur or 0)].index)
    active = [(tid, g) for tid, g in run.groups.items() if tid in keep and len(g)]
    gidx = {tid: i for i, (tid, _) in enumerate(active)}
    cat = lambda v, dt=None: np.concatenate(v) if v else np.array([], dtype=dt)
    zf = lambda v: np.minimum(np.nan_to_num(np.asarray(v, dtype=float), nan=0.0), z_max)

    if "tracks" in opts:
        xs, ys, zs, cv, tx, tid_l, tt, sb = [], [], [], [], [], [], [], []
        mx, my, mz, mc, mt, mg = [], [], [], [], [], []
        for tid, g in active:
            k = run.color_idx.get(tid, 0) + 0.5
            z = zf(g[zc])
            dx, dy, dz, dt, di = _dashed(g.ve.to_numpy(), g.vn.to_numpy(), z, g.ts.to_numpy())
            xs.append(dx); ys.append(dy); zs.append(dz); tt.append(dt)
            cv.append(np.full(len(dx), k))
            hv, hid = g.hover.to_numpy(), g.hover_id.to_numpy()
            tx.append(np.where(di >= 0, hv[np.clip(di, 0, None)], ""))
            tid_l.append(np.where(di >= 0, hid[np.clip(di, 0, None)], ""))
            sb.append(np.where(di >= 0, g.seen.iat[0], ""))
            mx.append(g.ve.to_numpy()); my.append(g.vn.to_numpy()); mz.append(z)
            mc.append(np.full(len(g), run.colors[tid], dtype=object)); mt.append(g.ts.to_numpy())
            mg.append(np.full(len(g), gidx[tid]))
        traces.append(go.Scatter3d(
            x=cat(xs), y=cat(ys), z=cat(zs), mode="lines", showlegend=False, name="Tracks", legendgroup="tracks",
            line=dict(color=cat(cv), colorscale=TRACK_SCALE, cmin=0, cmax=len(TRACK_COLORS), width=3),
            text=cat(tid_l, object), hovertext=cat(tx, object), customdata=cat(sb, object), connectgaps=False,
            hovertemplate=("<b>Track estimado %{text}</b><br>%{hovertext}"
                           "<br>Visto por: %{customdata}<extra></extra>"),
            _t=cat(tt), _m="win"))
        traces.append(go.Scatter3d(
            x=cat(mx), y=cat(my), z=cat(mz), mode="markers",
            marker=dict(size=6, color=cat(mc, object), symbol="diamond-open", line=dict(width=2)),
            showlegend=False, hoverinfo="skip", meta="tracker", name="Posición actual de los tracks",
            _t=cat(mt), _m="last", _g=cat(mg), _d=1.5))
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", name=f"Tracks estimados ({run_name})",
                                   line=dict(color="#ffe066", width=3, dash="dash"), legendgroup="tracks"))

    if "ellipse" in opts:
        scale = float(ell_scale or 1.0)
        cache = _ellipse_cache(run)
        parts = [(gidx[tid], cache[tid]) for tid, _ in active if tid in cache]
        x = cat([e["cx"] + e["oe"] * scale for _, e in parts]).round(1)
        y = cat([e["cy"] + e["on"] * scale for _, e in parts]).round(1)
        z = cat([zf(e[zc]) for _, e in parts])
        label = "Incertidumbre 2σ" + ("" if scale == 1 else f" (dibujada ×{scale:g})")
        traces.append(go.Scatter3d(
            # Sin hover: la incertidumbre (1σ) ya sale en el hover del track y el texto por punto pesaba mucho.
            x=x, y=y, z=z, mode="lines", line=dict(color="#ffe066", width=3), opacity=0.8, name=label,
            hoverinfo="skip",
            _t=cat([e["ts"] for _, e in parts]), _m="last", _d=1.5,
            _g=cat([np.full(len(e["ts"]), i) for i, e in parts])))

    if "errors" in opts and run.compare:
        e = _error_cache(run, layer, ds)
        if len(e):
            sfx = "raw" if zc == "z_raw" else "agl"
            n = len(e)
            inter = lambda a, b: np.column_stack([a, b, np.full(n, np.nan)]).ravel()
            drones = {k: i for i, k in enumerate(e["drone"].unique())}
            txt = (e["dist"].round(0).astype(int).astype(str) + " m").to_numpy()
            traces.append(go.Scatter3d(
                x=inter(e["ge"], e["te"]), y=inter(e["gn"], e["tn"]),
                z=inter(zf(e[f"gz_{sfx}"]), zf(e[f"tz_{sfx}"])), mode="lines",
                line=dict(color="#ffffff", width=4), name="Error real↔estimado",
                text=np.column_stack([txt, txt, np.full(n, "", dtype=object)]).ravel(),
                hovertemplate="Error: %{text}<extra></extra>",
                _t=np.repeat(e["ts"].to_numpy(), 3), _m="last", _d=1.5,
                _g=np.repeat(e["drone"].map(drones).to_numpy(), 3)))
    return traces


def label_traces(go, layer: TrackLayer, t_now: float, t_lo: float, zc: str, z_max: float, drone_colors: dict):
    """Detecciones con posición coloreadas por el dron al que las asignó el etiquetado."""
    lab = layer.labelled
    if lab.empty:
        return []
    d = _tslice(lab, t_lo, t_now)
    d = d[d[zc].fillna(0) <= z_max]
    traces = []
    clutter = d[d.drone_view.isna()]
    if len(clutter):
        traces.append(go.Scatter3d(x=clutter.ve, y=clutter.vn, z=clutter[zc].fillna(0), mode="markers",
                                   marker=dict(size=2, color="#56606b", opacity=0.35),
                                   name="Ruido (sin dron)", hoverinfo="skip", _t=clutter.ts.to_numpy(), _m="win", _s=True))
    for key, g in d[d.drone_view.notna()].groupby("drone_view"):
        col = drone_colors.get(key, "#cccccc")
        traces.append(go.Scatter3d(
            x=g.ve, y=g.vn, z=g[zc].fillna(0), mode="markers",
            marker=dict(size=3, color=col, opacity=0.85, symbol="circle"),
            name=f"Etiqueta: {key}", customdata=np.stack([g.sensor_id, g.label_status, g.label_source], -1),
            _t=g.ts.to_numpy(), _m="win", _s=True,
            hovertemplate=(f"<b>Etiquetada: {key}</b><br>Sensor %{{customdata[0]}}"
                           "<br>%{customdata[1]} · por %{customdata[2]}<extra></extra>")))
    return traces


def comparison_figure(go, make_subplots, layer: TrackLayer, run_name: str, ds, t_now: float, drone_colors: dict,
                      bg: str, text: str, muted: str):
    """Panel inferior: error vs tiempo, cobertura por dron (qué track lo sigue) y tracks falsos."""
    run = layer.runs.get(run_name)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.38, 0.47, 0.15],
                        subplot_titles=("Error real↔estimado por dron (m)",
                                        "Cobertura: barra de color = seguido por ese track · franja roja = sin track",
                                        "Tracks falsos por instante"))
    if run is None or not run.compare:
        fig.add_annotation(text="Sin GT o sin tracks para esta iteración", showarrow=False, x=0.5, y=0.5,
                           xref="paper", yref="paper", font=dict(color=muted))
    else:
        c = float(run.compare["c"].c.iloc[0])
        pairs = run.compare["pairs"].copy()
        missed = run.compare["missed"].copy()
        inst = run.compare["instants"].copy()
        to_t = lambda s: pd.to_datetime(s, unit="ms")  # UTC sin zona, como el visor
        keys = sorted(set(pairs.drone_key) | set(missed.drone_key), key=lambda k: layer.gt_view.get(k, k))
        views = [layer.gt_view.get(k, k) for k in keys]

        def spans(ts: pd.Series):
            """Agrupa segundos consecutivos en tramos (inicio, fin)."""
            ts = ts.sort_values().to_numpy()
            if not len(ts):
                return []
            cut = np.where(np.diff(ts) > 1500)[0]
            starts = np.r_[ts[0], ts[cut + 1]]
            ends = np.r_[ts[cut], ts[-1]]
            return list(zip(starts, ends + 1000))

        for i, key in enumerate(keys):
            view = views[i]
            col = drone_colors.get(view, "#cccccc")
            p = pairs[pairs.drone_key == key].sort_values("ts_ms")
            if len(p):
                gap = p.ts_ms.diff().fillna(1000) > 1500
                y = p.dist_m.mask(gap)  # cortar la línea donde se pierde el dron
                fig.add_trace(go.Scatter(x=to_t(p.ts_ms), y=y, mode="lines", line=dict(color=col, width=1.5),
                                         name=view, legendgroup=view, connectgaps=False,
                                         hovertemplate=f"{view}<br>%{{x|%H:%M:%S}} · %{{y:.1f}} m<extra></extra>"),
                              row=1, col=1)
            # Primero los huecos (franja roja fina y translúcida), encima las barras de los tracks.
            xs, ys = [], []
            for a, b in spans(missed[missed.drone_key == key].ts_ms):
                xs += [to_t(a), to_t(b), None]
                ys += [i, i, None]
            if xs:
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,92,92,0.45)", width=4),
                                         showlegend=False, hovertemplate=f"{view}: sin track<extra></extra>"),
                              row=2, col=1)
            if len(p):
                seg = (p.track_id != p.track_id.shift()) | (p.ts_ms.diff() > 1500)
                p = p.assign(seg=seg.cumsum())
                for _, s in p.groupby("seg"):
                    tid = s.track_id.iloc[0]
                    fig.add_trace(go.Scatter(
                        x=[to_t(s.ts_ms.iloc[0]), to_t(s.ts_ms.iloc[-1] + 1000)], y=[i, i], mode="lines",
                        line=dict(color=run.colors.get(tid, col), width=11), showlegend=False,
                        hovertemplate=f"{view}<br>Track {tid}<br>%{{x|%H:%M:%S}}<extra></extra>"), row=2, col=1)
        # Todas las filas con su nombre (con ejes categóricos Plotly ocultaba algunas).
        fig.update_yaxes(tickmode="array", tickvals=list(range(len(views))), ticktext=views,
                         range=[-0.6, len(views) - 0.4], showgrid=False, row=2, col=1)
        fig.add_hline(y=c, line=dict(color=muted, dash="dot", width=1), row=1, col=1,
                      annotation_text=f"corte GOSPA {c:.0f} m", annotation_font_color=muted)
        fig.add_trace(go.Scatter(x=to_t(inst.ts_ms), y=inst.n_false, mode="lines", line=dict(color="#ffb347", width=1),
                                 fill="tozeroy", showlegend=False,
                                 hovertemplate="%{x|%H:%M:%S} · %{y} tracks falsos<extra></extra>"), row=3, col=1)
    if t_now is not None:
        fig.add_vline(x=ds.t0 + pd.Timedelta(seconds=t_now), line=dict(color=text, width=1))
    axis = dict(gridcolor="#2a3540", zerolinecolor="#3a4855", color=muted)
    fig.update_layout(paper_bgcolor=bg, plot_bgcolor=bg, font=dict(color=text, size=11),
                      margin=dict(l=120, r=150, t=28, b=24), uirevision="cmp",
                      # Leyenda a la derecha: arriba se pisaba con el título del primer gráfico.
                      legend=dict(orientation="v", x=1.01, xanchor="left", y=1, yanchor="top", font=dict(size=10),
                                  title=dict(text="Error por dron", font=dict(size=10, color=muted))),
                      hovermode="closest")
    fig.update_xaxes(axis)
    fig.update_yaxes(axis)
    fig.update_annotations(font=dict(size=11, color=muted))
    return fig


def summary_tables(layer: TrackLayer):
    """Tablas (DataFrames ya formateados) por dron e iteración, y diferencia A/B si hay dos runs."""
    out = {}
    for name, run in layer.runs.items():
        if not run.compare:
            continue
        d = run.compare["drones"].copy()
        d["Dron"] = d.drone_key.map(lambda k: layer.gt_view.get(k, k))
        out[name] = {
            "drones": d[["Dron", "pct_tracked", "err_mean_m", "err_p90_m", "n_tracks", "id_switches",
                         "first_track_delay_s"]].rename(columns={
                "pct_tracked": "% seguido", "err_mean_m": "Error medio (m)", "err_p90_m": "Error p90 (m)",
                "n_tracks": "Tracks usados", "id_switches": "Cambios de track",
                "first_track_delay_s": "Retraso 1er track (s)"}),
            "iteration": run.compare["iterations"],
        }
    return out
