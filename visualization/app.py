"""
Visor 3D de detecciones multisensor y trayectorias de drones.

Uso:
    pip install -r requirements.txt
    python app.py                 # usa ./data
    python app.py --data RUTA     # carpeta con los CSV Delta_* y DroneTag_*
    python app.py --port 8051

    # Iteración original + tracks del tracker + comparación con el GT:
    python app.py --iteration "../data/raw/test/Scenario 1/Iteration 1" \
                  --interim ../data/interim --tracks ../reports/tracks.parquet
    # Comparar dos runs del tracker (antes / después de un cambio):
    python app.py ... --tracks ../reports/tracks.parquet --tracks-b otra/tracks.parquet

Abrir después http://127.0.0.1:8050 en el navegador.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update  # noqa: F401
from plotly.subplots import make_subplots

import submission_layer as SUBL
import tracks_layer as TL
from data_loader import _read_drone, _read_sensor, bearing_rays, build_dataset, load_dataset, load_iteration
from src.classify import map_class

# --------------------------------------------------------------------------- #
# Configuración visual
# --------------------------------------------------------------------------- #
BG = "#0f1419"
PANEL = "#161d24"
TEXT = "#d9e1e8"
MUTED = "#8a97a3"

# Colores de sensor (evitan el rojo/azul puros, reservados a los drones)
SENSOR_COLORS = ["#f2d33c", "#5ee36a", "#b98cff", "#1fd1b5", "#e04dff",
                 "#c6d84a", "#d2b48c", "#eeeeee", "#80ffd4", "#ffd6a0"]
SENSOR_SYMBOLS = ["circle", "square", "diamond", "cross", "x",
                  "circle-open", "square-open", "diamond-open", "circle", "square"]
DRONE_COLORS = {"BLUE": ["#2f6bff", "#4fb6ff", "#7a8cff", "#1e90ff"],
                "RED": ["#ff2a2a", "#ff8a00", "#c00000", "#ff6f61", "#ffb347"]}
CONF_SCALE = "RdYlGn"   # escala global de confianza (rojo = baja, verde = alta)

# El Play avanza en el navegador según el tiempo real transcurrido y no pide un frame nuevo
# mientras el anterior no se ha dibujado: un tick corto solo da más fluidez, no satura.
PLAY_TICK_MS = 60


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _intensity_scale(hex_color, bg=BG, floor=0.18):
    """Escala de un solo tono: confianza 0 -> casi fondo, confianza 1 -> color pleno."""
    c = np.array(_hex_to_rgb(hex_color), float)
    b = np.array(_hex_to_rgb(bg), float)
    lo = b + (c - b) * floor
    mid = b + (c - b) * 0.55
    f = lambda v: "rgb(%d,%d,%d)" % tuple(np.clip(v, 0, 255))
    return [[0.0, f(lo)], [0.5, f(mid)], [1.0, f(c)]]


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(description="Visor 3D multisensor")
parser.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
parser.add_argument("--port", type=int, default=8050)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--iteration", default=None,
                    help="Carpeta de una iteración original (con SensorData/ y GroundTruthData/); sustituye a --data")
parser.add_argument("--interim", default=None, help="data/interim del ETL (origins, GT, detecciones, etiquetas)")
parser.add_argument("--split-group", default=None, help="p. ej. test:S1:I1; se deduce de --iteration si se omite")
parser.add_argument("--tracks", default=None, help="tracks.parquet del tracker (run A)")
parser.add_argument("--tracks-b", default=None, help="segundo tracks.parquet para comparar (run B)")
parser.add_argument("--config", default=None, help="config.yaml (corte GOSPA); por defecto el del repo")
parser.add_argument("--data-root", default=None,
                    help="Carpeta con todas las iteraciones (p. ej. ../data/raw) para el selector de iteración; "
                         "se deduce de --iteration si se omite")
parser.add_argument("--submission", default=None,
                    help="Carpeta con los Excel de entrega (por defecto <repo>/out junto a --interim)")
args, _ = parser.parse_known_args()

# Selector de iteración: todas las iteraciones bajo la carpeta raíz de los datos.
DATA_ROOT = args.data_root or (SUBL.data_root_from_iteration(args.iteration) if args.iteration else None)
ITERATIONS = SUBL.find_iterations(DATA_ROOT) if DATA_ROOT else []
# Rutas normalizadas: si no, la de --iteration ("/") no coincide con las del selector ("\\") y sale vacío.
ITERATION_DIR = (os.path.normpath(os.path.abspath(args.iteration)) if args.iteration
                 else (ITERATIONS[0][1] if ITERATIONS else None))
SUB_DIR = args.submission or (str(Path(args.interim).resolve().parents[1] / "out") if args.interim else None)

DS = load_iteration(ITERATION_DIR) if ITERATION_DIR else load_dataset(args.data)
LAYER = None
SUB = None
_CMP_CACHE = {}


def _cfg():
    path = args.config or os.path.join(TL.ROOT, "config.yaml")
    try:
        import yaml
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


def _interim_dir():
    """Interim a usar para GT, orígenes y etiquetas; por defecto el del repo."""
    if args.interim:
        return args.interim
    default = os.path.join(TL.ROOT, "data", "interim")
    return default if os.path.exists(os.path.join(default, "origins.json")) else None


def _load_layer():
    """Carga tracks, comparación y etiquetas si se pasó --interim (y --tracks para los tracks)."""
    global LAYER
    if not args.interim:
        LAYER = None
        return
    inferred = TL.infer_split_group(ITERATION_DIR) if ITERATION_DIR else None
    group = inferred or args.split_group
    if not group:
        print("Aviso: no se pudo deducir --split-group; no se cargan tracks ni etiquetas.")
        LAYER = None
        return
    paths = {"A": args.tracks, "B": args.tracks_b}
    LAYER = TL.load_layer(DS, DS.t0, args.interim, group, {k: v for k, v in paths.items() if v}, _cfg())
    TL.prepare_for_playback(LAYER)
    for name, run in LAYER.runs.items():
        it = run.compare.get("iterations") if run.compare else None
        if it is not None and len(it):
            r = it.iloc[0]
            print(f"Run {name}: {run.tracks.track_id.nunique()} tracks · GOSPA medio {r.gospa_mean:.1f} m · "
                  f"{r.pct_tracked:.0f}% del tiempo seguido · {int(r.id_switches)} cambios de track")
T0 = DS.t0
DURATION = 60
ALL_CLASSES = []
CLASS_COLORS = {}
XR = [-1000.0, 1000.0]
YR = [-1000.0, 1000.0]
MARGIN = 700


# Un color por sensor (lista, mini-mapa, rombo de posición y modo "Color por sensor"). 16 colores
# distinguibles en fondo oscuro, sin rojo/azul puros (reservados a los drones).
# Orden pensado para que sensores vecinos en la lista (y el mismo nodo en Charlie/Delta) no se parezcan.
SENSOR_PALETTE = ["#f2d33c", "#5ee36a", "#b98cff", "#1fd1b5", "#e04dff", "#ff9f1c", "#00bbf9", "#c6d84a",
                  "#eeeeee", "#d2b48c", "#ff7eb6", "#9b5de5", "#94a3b8", "#a3e635", "#ffd6a0", "#80ffd4"]


def _short(s):
    """'Delta · EGOI · RADAR' -> 'D·EGOI'."""
    return f"{s.key.split(' · ')[0][:1]}·{s.node}"


def _sensor_hover(s):
    """Texto del hover de cada detección, calculado una vez al cargar (no en cada frame).

    Corto a propósito: va dentro de cada frame y con miles de puntos es lo que más pesa.
    """
    d = s.df
    site = s.key.split(" · ")[0][:1]                   # Charlie/Delta: hay nodos con el mismo nombre en ambos
    conf_txt = np.where(d["conf_missing"].to_numpy(), "n/d", np.round(d["conf"].to_numpy(), 2).astype(str))
    cls = d["cls"].astype(str)
    sub = d["subcls"].astype(str).replace({"nan": "", "None": ""})
    what = np.where((sub == "") | (sub == cls), cls, cls + " " + sub)
    # Sin etiquetas HTML: el JSON las escapa (<br>) y triplican su tamaño. Las pone la plantilla.
    head = f"{site}·{s.node} " + d["tlabel"].astype(str).str[:-2] + " · conf " + conf_txt
    body = what + " · …" + d["obj"].astype(str).str[-6:]
    if s.bearing_only:
        el = d["el"] if "el" in d else pd.Series(0.0, index=d.index)
        body = body + " · az " + d["az"].round(1).astype(str) + "° el " + el.round(1).astype(str) + "° (sin distancia)"
    return head.to_numpy(), body.to_numpy()


def _tslice(df, t_lo, t_hi):
    """Filas con t_lo <= ts <= t_hi de un DataFrame ordenado por ts."""
    ts = df["ts"].to_numpy()
    return df.iloc[np.searchsorted(ts, t_lo, "left"):np.searchsorted(ts, t_hi, "right")]


def _refresh_globals():
    global T0, DURATION, ALL_CLASSES, CLASS_COLORS, XR, YR
    T0 = DS.t0
    DURATION = max(1, int((DS.t1 - DS.t0).total_seconds()))

    for s in DS.sensors.values():
        s.df["cls_norm"] = [
            map_class(str(cls), [str(sub)] if str(sub) not in ("", "nan", "None") else [], str(cls))[0]
            for cls, sub in zip(s.df["cls"], s.df["subcls"])
        ]

    ALL_CLASSES = sorted({str(c) for s in DS.sensors.values() for c in s.df["cls_norm"].dropna().unique()})
    CLASS_COLORS = {}
    _c_idx = 0
    for _c in ALL_CLASSES:
        if _c.strip().lower() in ("unknown", "desconocido", "unk", "none", ""):
            CLASS_COLORS[_c] = "#555d66"
        else:
            CLASS_COLORS[_c] = SENSOR_COLORS[_c_idx % len(SENSOR_COLORS)]
            _c_idx += 1

    for i, s in enumerate(DS.sensors.values()):
        s.color = SENSOR_PALETTE[i % len(SENSOR_PALETTE)]
        s.symbol = SENSOR_SYMBOLS[i % len(SENSOR_SYMBOLS)]
        s.df["ts"] = (s.df["t"] - T0).dt.total_seconds()
        # Ordenado por tiempo: cada frame corta con searchsorted en vez de filtrar todo el DataFrame.
        s.df = s.df.sort_values("ts", kind="stable").reset_index(drop=True)
        # Coordenadas a 0,1 m y confianza a 3 decimales: el JSON de cada frame pesa la mitad.
        for c in ("e", "n", "z_agl", "z_raw"):
            if c in s.df:
                s.df[c] = s.df[c].round(1)
        s.df["conf"] = s.df["conf"].round(3)
        s.df["tlabel"] = s.df["t"].dt.strftime("%H:%M:%S.%f").str[:-3]
        s.df["hover"], s.df["hover2"] = _sensor_hover(s)

    _team_idx = {}
    for d in DS.drones.values():
        k = _team_idx.get(d.team, 0)
        d.color = DRONE_COLORS.get(d.team, ["#cccccc"])[k % len(DRONE_COLORS.get(d.team, ["#cccccc"]))]
        _team_idx[d.team] = k + 1
        d.df["ts"] = (d.df["t"] - T0).dt.total_seconds()
        d.df = d.df.sort_values("ts", kind="stable").reset_index(drop=True)
        d.df["tlabel"] = d.df["t"].dt.strftime("%H:%M:%S")

    e_series = [d.df["e"] for d in DS.drones.values()] + [pd.Series([s.pos_e]) for s in DS.sensors.values()]
    n_series = [d.df["n"] for d in DS.drones.values()] + [pd.Series([s.pos_n]) for s in DS.sensors.values()]
    # Detecciones con posición: en eval no hay drones GT y sin ellas los ejes quedaban ceñidos a los
    # sensores. Percentiles 2–98 y < 6 km (el GT de test vuela en ±4 km) para no estirar los ejes con
    # ruido lejano del radar (ecos hasta ~200 km).
    det_e, det_n = [], []
    for s in DS.sensors.values():
        if not s.bearing_only and {"e", "n"} <= set(s.df.columns):
            ok = np.hypot(s.df["e"], s.df["n"]) < 6000
            det_e.append(s.df.loc[ok, "e"])
            det_n.append(s.df.loc[ok, "n"])
    if det_e and pd.concat(det_e).notna().any():
        de, dn = pd.concat(det_e).dropna(), pd.concat(det_n).dropna()
        e_series.append(de.quantile([0.02, 0.98]))
        n_series.append(dn.quantile([0.02, 0.98]))
    if e_series and n_series:
        _e = pd.concat(e_series).dropna()
        _n = pd.concat(n_series).dropna()
        if len(_e) and len(_n):
            XR = [float(_e.min()) - MARGIN, float(_e.max()) + MARGIN]
            YR = [float(_n.min()) - MARGIN, float(_n.max()) + MARGIN]


def _load_sub():
    """Carga y comprueba el Excel de entrega de la iteración actual, si existe."""
    global SUB
    SUB = None
    path = SUBL.find_submission(ITERATION_DIR, SUB_DIR)
    if not path:
        return
    try:
        run = LAYER.runs.get("A") if LAYER is not None else None
        SUB = SUBL.load_submission(path, DS, DS.t0, run)
        if not SUB.rows.empty:
            SUB.rows = SUB.rows.sort_values("ts", kind="stable").reset_index(drop=True)
    except Exception as exc:  # un Excel roto no debe tumbar el visor
        SUB = SUBL.Submission(path=path, rows=pd.DataFrame(), checks=[("fail", f"No se pudo leer: {exc}")])


def _load_all(iteration_dir=None):
    """(Re)carga todo para una iteración: sensores, drones, tracks, etiquetas y Excel."""
    global DS, ITERATION_DIR
    if iteration_dir is not None and not os.path.isdir(iteration_dir):
        raise FileNotFoundError(f"No existe la iteración: {iteration_dir}")
    new_ds = load_iteration(iteration_dir) if iteration_dir is not None else DS
    DS = new_ds
    if iteration_dir is not None:
        ITERATION_DIR = iteration_dir
    _refresh_globals()
    _load_layer()
    _load_sub()
    _CMP_CACHE.clear()


_load_all()


def _drone_colors():
    return {k: d.color for k, d in DS.drones.items()}


# --------------------------------------------------------------------------- #
# Construcción de la figura
# --------------------------------------------------------------------------- #
class FG:
    """Sustituto de `go` para la figura 3D: devuelve diccionarios en vez de objetos de Plotly.

    Validar cada go.Scatter3d y el layout costaba ~70 % del tiempo de cada frame del Play;
    Dash acepta la figura como diccionario y el navegador la dibuja igual.
    """
    @staticmethod
    def Scatter3d(**kw):
        return {"type": "scatter3d", **kw}


class _FigDict:
    def __init__(self):
        self.data, self.layout = [], {}

    def add_trace(self, tr):
        self.data.append(tr)

    def update_layout(self, **kw):
        self.layout.update(kw)

    def to_dict(self):
        return {"data": self.data, "layout": self.layout}


def build_figure(t_now, sensors_on, drones_on, opts, color_mode, min_conf, ray_len,
                 z_max, play_mode, window_s, use_agl, tr_opts=(), run_name="A", ell_scale=1,
                 min_dur=0, show_sub=False):
    fig = _FigDict()
    zc = "z_agl" if use_agl else "z_raw"
    show_rays = "rays" in opts
    show_pos = "sensor_pos" in opts
    size_by_conf = "size_conf" in opts
    t_lo = -1e9 if play_mode == "cum" else t_now - float(window_s or 30)

    global_scale_drawn = False
    
    # Leyenda de clases 
    if color_mode == "sensor":
        for cls_name, c_col in CLASS_COLORS.items():
            is_unk = cls_name.strip().lower() in ("unknown", "desconocido", "unk", "none", "")
            fig.add_trace(FG.Scatter3d(
                x=[None], y=[None], z=[None], mode="markers", name=f"Clase: {cls_name}",
                legendgroup=f"cls_{cls_name}",
                marker=dict(size=8, color=c_col, symbol="circle", opacity=0.35 if is_unk else 0.9),
                hoverinfo="skip", showlegend=True))
    elif color_mode == "bysensor":
        for key in sensors_on:
            s = DS.sensors[key]
            fig.add_trace(FG.Scatter3d(
                x=[None], y=[None], z=[None], mode="markers", name=f"{_short(s)}", legendgroup=f"cls_{s.key}",
                marker=dict(size=8, color=s.color, symbol="circle"), hoverinfo="skip", showlegend=True))

    # Detecciones: una traza por clase (todas los sensores juntos) en vez de una por sensor y clase.
    # Plotly 3D redibuja mucho más rápido pocas trazas grandes que muchas pequeñas.
    parts = {}
    for key in sensors_on:
        s = DS.sensors[key]
        d = _tslice(s.df, t_lo, t_now)
        if min_conf > 0:
            d = d[d["conf"] >= min_conf]
        if not s.bearing_only:
            d = d[d[zc] <= z_max]
        if d.empty:
            continue
        if color_mode == "bysensor":
            # Color por sensor: una traza por sensor, en su color (el mismo de la lista y del mini-mapa).
            parts.setdefault(s.key, []).append((s, d))
        else:
            for cls_name, d_cls in d.groupby("cls_norm", sort=False):
                parts.setdefault(str(cls_name), []).append((s, d_cls))

    for cls_name in sorted(parts):
        if color_mode == "bysensor":
            is_unk = False
            scale = _intensity_scale(DS.sensors[cls_name].color, floor=0.18)
        else:
            is_unk = cls_name.strip().lower() in ("unknown", "desconocido", "unk", "none", "")
            c_color = CLASS_COLORS.get(cls_name, "#555d66")
            scale = _intensity_scale(c_color, floor=0.08 if is_unk else 0.18) if color_mode == "sensor" else CONF_SCALE
        xs_l, ys_l, zs_l, conf_l, txt_l, txt2_l, ts_l, rays = [], [], [], [], [], [], [], []
        for s, d_cls in parts[cls_name]:
            if s.bearing_only:
                xs, ys, zs = (np.round(np.asarray(v, dtype=float), 1)
                              for v in bearing_rays(s, d_cls, ray_len, use_agl))
                if show_rays:
                    n = len(xs)
                    lx, ly, lz = np.empty(3 * n), np.empty(3 * n), np.empty(3 * n)
                    lx[0::3], ly[0::3], lz[0::3] = s.pos_e, s.pos_n, (s.pos_z_agl if use_agl else s.pos_z_raw)
                    lx[1::3], ly[1::3], lz[1::3] = xs, ys, zs
                    lx[2::3] = ly[2::3] = lz[2::3] = np.nan
                    rays.append((lx, ly, lz, np.repeat(d_cls["conf"].to_numpy(), 3), np.repeat(d_cls["ts"].to_numpy(), 3)))
            else:
                xs, ys, zs = d_cls["e"].to_numpy(), d_cls["n"].to_numpy(), d_cls[zc].to_numpy()
            xs_l.append(xs); ys_l.append(ys); zs_l.append(zs)
            conf_l.append(d_cls["conf"].to_numpy()); txt_l.append(d_cls["hover"].to_numpy())
            txt2_l.append(d_cls["hover2"].to_numpy()); ts_l.append(d_cls["ts"].to_numpy())
        # Orden global por tiempo (estable: los rayos siguen en tríos): el navegador corta el tramo visible.
        tsa = np.concatenate(ts_l)
        o = np.argsort(tsa, kind="stable")
        conf = np.concatenate(conf_l)[o]
        marker = dict(color=conf, colorscale=scale, cmin=0, cmax=1, symbol="circle", showscale=False,
                      size=(2 + 4.5 * conf) if size_by_conf else 3.5, line=dict(width=0),
                      opacity=0.35 if is_unk else 0.9)
        if color_mode == "global" and not global_scale_drawn:
            marker.update(showscale=True, colorbar=dict(
                title=dict(text="Confianza", font=dict(color=TEXT)), tickfont=dict(color=TEXT), len=0.4,
                x=0.995, xanchor="right", y=0.99, yanchor="top", thickness=14))
            global_scale_drawn = True
        fig.add_trace(FG.Scatter3d(
            x=np.concatenate(xs_l)[o], y=np.concatenate(ys_l)[o], z=np.concatenate(zs_l)[o], mode="markers",
            name=cls_name, legendgroup=f"cls_{cls_name}", showlegend=False, marker=marker,
            text=np.concatenate(txt_l)[o], hovertext=np.concatenate(txt2_l)[o],
            hovertemplate="<b>%{text}</b><br>%{hovertext}<br>Punto: E %{x:.0f} m · N %{y:.0f} m · z %{z:.0f} m"
                          "<extra></extra>", _t=tsa[o], _m="win", _s=True))
        if rays:
            rt = np.concatenate([r[4] for r in rays])
            ro = np.argsort(rt, kind="stable")
            fig.add_trace(FG.Scatter3d(
                x=np.concatenate([r[0] for r in rays])[ro], y=np.concatenate([r[1] for r in rays])[ro],
                z=np.concatenate([r[2] for r in rays])[ro], mode="lines",
                line=dict(color=np.concatenate([r[3] for r in rays])[ro], colorscale=scale, cmin=0, cmax=1, width=1.5),
                opacity=0.12 if is_unk else 0.25, name=f"{cls_name} (rayos)", legendgroup=f"cls_{cls_name}",
                showlegend=False, hoverinfo="skip", connectgaps=False,
                _t=rt[ro], _m="win", _s=True))

    if show_pos and sensors_on:
        ss = [DS.sensors[k] for k in sensors_on]
        fig.add_trace(FG.Scatter3d(
            x=[s.pos_e for s in ss], y=[s.pos_n for s in ss],
            z=[s.pos_z_agl if use_agl else s.pos_z_raw for s in ss], mode="markers",
            marker=dict(size=6, color=[s.color for s in ss], symbol="diamond", line=dict(color="#000", width=1)),
            name="Sensores", showlegend=False, meta="sensor_pos",
            text=[f"<b>Sensor {s.key}</b><br>{s.file}<br>Confianza usada: {s.conf_source}<br>{s.z_note}" for s in ss],
            hovertemplate="%{text}<extra></extra>"))
    # Trayectorias de drones
    for key in drones_on:
        dr = DS.drones[key]
        d = _tslice(dr.df, -1e9, t_now)
        if d.empty:
            continue
        custom = np.stack([d["tlabel"].values, np.round(d["geo_altitude"].values, 1),
                           np.round(d["height"].values, 1), np.round(d["speed"].values, 1)], -1)
        ts = d["ts"].to_numpy()
        fig.add_trace(FG.Scatter3d(
            x=d["e"].to_numpy(), y=d["n"].to_numpy(), z=d[zc].to_numpy(), mode="lines", name=f"Drone {dr.key}",
            line=dict(color=dr.color, width=6), customdata=custom,
            hovertemplate=(f"<b>Drone {dr.key}</b><br>%{{customdata[0]}}<br>Alt. GNSS %{{customdata[1]}} m · "
                           "altura %{customdata[2]} m<br>Velocidad %{customdata[3]} m/s<extra></extra>"),
            _t=ts, _m="all", _s=True))
        # Marcador de posición actual: todos los puntos, el navegador deja solo el último <= t.
        fig.add_trace(FG.Scatter3d(
            x=d["e"].to_numpy(), y=d["n"].to_numpy(), z=d[zc].to_numpy(), mode="markers+text",
            text=np.full(len(d), dr.name, dtype=object),
            textposition="top center", textfont=dict(color=dr.color, size=12),
            marker=dict(size=8, color=dr.color, symbol="circle", line=dict(color="#fff", width=2)),
            showlegend=False, name=dr.key, hoverinfo="skip", meta="drone_pos",
            _t=ts, _m="last", _d=TL.FAR))

    # Tracker: trayectorias estimadas, error real↔estimado, incertidumbre y etiquetas
    if LAYER is not None:
        if "labels" in tr_opts:
            for tr in TL.label_traces(FG, LAYER, t_now, t_lo, zc, z_max, _drone_colors()):
                fig.add_trace(tr)
        for tr in TL.track_traces(FG, LAYER, run_name, t_now, t_lo, zc, z_max, list(tr_opts), DS, _drone_colors(),
                                  ell_scale, min_dur):
            fig.add_trace(tr)

    # Detecciones que ningún track tiene cerca (qué está ignorando el tracker)
    if LAYER is not None and "orphans" in tr_opts:
        for tr in TL.orphan_traces(FG, LAYER, run_name, t_now, t_lo, zc, z_max, "orphans_radar" in tr_opts):
            fig.add_trace(tr)

    # Excel de entrega (lo que se envía de verdad)
    if show_sub and SUB is not None:
        for tr in SUBL.submission_traces(FG, SUB, t_now, t_lo, zc, z_max):
            fig.add_trace(tr)

    ztitle = "Altura aprox. sobre terreno (m)" if use_agl else "Cota original (m)"
    axis = dict(backgroundcolor=BG, gridcolor="#2a3540", zerolinecolor="#3a4855", color=MUTED,
                showspikes=False)
    zlo = -30 if use_agl else -30
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=0, r=0, t=0, b=0), uirevision=f"keep-{ITERATION_DIR}",
        legend=dict(bgcolor="rgba(22,29,36,0.85)", bordercolor="#2a3540", borderwidth=1,
                    x=0.995, xanchor="right", y=0.01, yanchor="bottom", font=dict(size=10),
                    itemsizing="constant"),
        scene=dict(
            uirevision=f"keep-{ITERATION_DIR}",
            xaxis=dict(axis, title="Este (m)", range=XR),
            yaxis=dict(axis, title="Norte (m)", range=YR),
            zaxis=dict(axis, title=ztitle, range=[zlo, z_max]),
            aspectmode="manual",
            aspectratio=dict(x=1.0 * (XR[1] - XR[0]) / max(YR[1] - YR[0], 1), y=1.0, z=0.45),
            camera=dict(eye=dict(x=0.9, y=-1.5, z=0.9)),
        ),
    )
    return fig


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
def swatch(color, label, sub=""):
    return html.Span([
        html.Span(style={"display": "inline-block", "width": "11px", "height": "11px",
                         "background": color, "borderRadius": "2px", "marginRight": "7px",
                         "verticalAlign": "middle"}),
        html.Span(label, style={"verticalAlign": "middle"}),
        html.Span(f"  {sub}", className="sub", style={"fontSize": "11px", "verticalAlign": "middle"}),
    ])


def section(title, *children):
    return html.Div([html.Div(title, className="sec-title"), *children], className="section")


def upload_box(title, hint):
    return html.Div([
        html.Div("Drag & Drop", style={"fontSize": "12px", "fontWeight": 600, "color": TEXT}),
        html.Div(title, style={"fontSize": "12px", "color": TEXT, "marginTop": "2px"}),
        html.Div(hint, className="help", style={"fontSize": "10px", "marginTop": "2px"}),
    ], style={"border": "1.5px dashed #3a4855", "borderRadius": "10px", "padding": "10px 8px",
               "textAlign": "center", "background": "#1b242c", "cursor": "pointer"})


def _get_sensor_options():
    # Punto de color del sensor: el mismo en el mini-mapa, en su rombo del 3D y en "Color por sensor".
    return [{"label": swatch(s.color, s.key, f"{len(s.df)}" + (" · marcación" if s.bearing_only else "")),
             "value": k} for k, s in DS.sensors.items()]

def _get_drone_options():
    return [{"label": swatch(d.color, d.key, f"{d.df['t'].min():%H:%M:%S}–{d.df['t'].max():%H:%M:%S}"),
            "value": k} for k, d in DS.drones.items()]

def _get_marks():
    step = max(60, (DURATION // 10 // 60) * 60)
    return {int(s): (T0 + pd.Timedelta(seconds=int(s))).strftime("%H:%M") for s in range(0, DURATION + 1, step)}

def _sensors_checklist():
    with_tracks = LAYER is not None and LAYER.runs
    return dcc.Checklist(id="sensors", options=_get_sensor_options(),
                         value=[] if with_tracks else list(DS.sensors.keys()))


def _sensor_map():
    """Mini-mapa cenital: dónde está cada sensor y en qué zona detecta, en el color de su punto de la lista.

    Una traza por sensor y papel (detecciones / abanico de rumbos / posición) con meta = {k, c, r}: el
    navegador las colorea según estén activas, resalta la que se señala en la lista y pone las etiquetas.
    Detecciones con posición: una muestra (≤ 300 por sensor). Solo rumbo: abanico de ≤ 60 rayos.
    Clic en una detección o en el rombo de un sensor lo activa o desactiva.
    """
    rng = np.random.default_rng(0)
    data = []
    for k, s in DS.sensors.items():
        d = s.df
        meta = {"k": k, "c": s.color}
        if s.bearing_only and "az" in d and np.isfinite(s.pos_e):
            az = np.radians(d["az"].dropna().to_numpy())
            if len(az) > 60:
                az = rng.choice(az, 60, replace=False)
            L = 1500.0
            xs = np.column_stack([np.full(len(az), s.pos_e), s.pos_e + L * np.sin(az), np.full(len(az), np.nan)]).ravel()
            ys = np.column_stack([np.full(len(az), s.pos_n), s.pos_n + L * np.cos(az), np.full(len(az), np.nan)]).ravel()
            data.append(go.Scatter(x=xs.round(0), y=ys.round(0), mode="lines", line=dict(color=s.color, width=0.6),
                                   opacity=0.15, hoverinfo="skip", showlegend=False, meta=dict(meta, r="fan")))
        elif {"e", "n"} <= set(d.columns):
            p = d[np.hypot(d["e"], d["n"]) < 6000]
            if len(p) > 300:
                p = p.iloc[rng.choice(len(p), 300, replace=False)]
            data.append(go.Scattergl(
                x=p["e"], y=p["n"], mode="markers", marker=dict(size=3, color=s.color), opacity=0.15,
                customdata=np.full(len(p), k), name=_short(s), meta=dict(meta, r="det"),
                hovertemplate=f"<b>{s.key}</b><br>{len(d)} detecciones<br>(clic: activar/desactivar)<extra></extra>"))
    # Posiciones: un rombo por sensor. Etiquetas: los sensores a < 350 m comparten una lista (están casi todos
    # juntos y si no se pisan). En pequeño solo se ve la del sensor señalado; maximizado, todas.
    groups = []
    for k, s in DS.sensors.items():
        if np.isfinite(s.pos_e) and np.isfinite(s.pos_n):
            data.append(go.Scatter(
                x=[s.pos_e], y=[s.pos_n], mode="markers", customdata=[k], meta=dict(k=k, c=s.color, r="pos"),
                marker=dict(size=9, color=s.color, symbol="diamond", line=dict(color="#000", width=1)),
                hovertemplate=f"<b>{s.key}</b><br>posición del sensor<br>(clic: activar/desactivar)<extra></extra>",
                showlegend=False))
            item = (s.pos_e, s.pos_n, [k, _short(s), s.color])
            for grp in groups:      # se une al primer grupo cuyo centro esté a < 350 m
                if np.hypot(np.mean([v[0] for v in grp]) - s.pos_e, np.mean([v[1] for v in grp]) - s.pos_n) < 350:
                    grp.append(item)
                    break
            else:
                groups.append([item])
    if groups:
        g = groups
        data.append(go.Scatter(
            x=[np.mean([v[0] for v in it]) for it in g], y=[np.mean([v[1] for v in it]) for it in g],
            mode="text", text=[""] * len(g), textposition="middle right", textfont=dict(size=11),
            hoverinfo="skip", showlegend=False, meta=dict(r="lbl", items=[[v[2] for v in it] for it in g])))
    ax = dict(showgrid=False, zeroline=False, showticklabels=False, range=XR)
    fig = go.Figure(data=data)
    # Sin height fijo: el div manda (210 px en el panel, casi toda la pantalla maximizado).
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=PANEL, plot_bgcolor=BG,
                      showlegend=False, dragmode=False, hovermode="closest", meta={"xr": XR, "yr": YR},
                      xaxis=ax, yaxis=dict(ax, range=YR, scaleanchor="x", scaleratio=1))
    return html.Div(className="smap-box", id="smap-box", children=[
        html.Button("⤢", id="smap-max", n_clicks=0, className="smap-max", title="Maximizar / cerrar (Esc)"),
        dcc.Graph(id="sensor-map", figure=fig, config={"displayModeBar": False, "doubleClick": "reset"},
                  style={"height": "100%"}),
    ])


def _sensors_block():
    """Mini-mapa + lista de sensores (se regenera entero al cambiar de iteración)."""
    return [html.Div("Mini-mapa (vista cenital, norte arriba): en color los sensores activos, en gris los "
                     "demás. Clic en un sensor para activarlo/desactivarlo; al pasar el ratón por la lista se "
                     "resalta su zona. ⤢ para verlo en grande.", className="help",
                     style={"marginBottom": "4px"}),
            _sensor_map(), _sensors_checklist()]


def _drones_checklist():
    return dcc.Checklist(id="drones", options=_get_drone_options(), value=list(DS.drones.keys()))


def _tracker_state():
    """Valores dinámicos de la sección del tracker (cambian al cambiar de iteración)."""
    if LAYER is None:
        return dict(group=("Sin tracks cargados. Lanza con --interim (y --tracks) para ver las trayectorias "
                           "estimadas, compararlas con las reales y colorear las detecciones por etiqueta."),
                    opts=[], value=[], runs=[{"label": " A ", "value": "A"}], run="A",
                    run_style={"display": "none"})
    runs = list(LAYER.runs)
    opts = []
    if runs:
        opts += [{"label": "Trayectorias estimadas (discontinuas)", "value": "tracks"},
                 {"label": "Error real↔estimado (línea blanca)", "value": "errors"} if LAYER.gt_has else None,
                 {"label": "Elipse de incertidumbre 2σ", "value": "ellipse"},
                 {"label": "Detecciones sin track cercano (✕)", "value": "orphans"},
                 {"label": "   … incluir radares (mucho ruido)", "value": "orphans_radar"}]
        opts = [o for o in opts if o]
    if not LAYER.labelled.empty:
        opts.append({"label": "Detecciones coloreadas por etiqueta", "value": "labels"})
    n_tr = len(LAYER.runs["A"].durations) if "A" in LAYER.runs else 0
    group = f"Iteración {LAYER.split_group}" + (f" · {n_tr} tracks" if n_tr else " · sin tracks")
    if not LAYER.gt_has:
        group += " · sin GT (no se puede comparar)"
    return dict(group=group, opts=opts, value=[o["value"] for o in opts if o["value"] in ("tracks", "errors")],
                runs=[{"label": f" {r} ", "value": r} for r in runs] or [{"label": " A ", "value": "A"}],
                run=runs[0] if runs else "A",
                run_style={"display": "flex" if len(runs) > 1 else "none", "alignItems": "center",
                           "marginTop": "4px"})


def _orphan_children():
    """Resumen por sensor de las detecciones sin track cercano (run A)."""
    run = LAYER.runs.get("A") if LAYER is not None else None
    if run is None or run.orphan_stats.empty:
        return []
    st = run.orphan_stats.drop(columns=["Tipo"])
    last = "Drones sin track" if "Drones sin track" in st.columns else "% drones en test"
    help_txt = ("Drones sin track: detecciones que el etiquetado asigna a un dron real y que ningún track recoge."
                if last == "Drones sin track" else
                "% drones en test: qué parte de lo que detecta ese sensor era un dron real en test. "
                "Alto + muchas sin track = probables drones perdidos.")
    return [html.Div("Detecciones sin track cercano (run A)", className="sec-title", style={"marginBottom": "4px"}),
            html.Div(_table(st), style={"overflowX": "auto"}),
            html.Div(help_txt + " Los radares tienen mucho ruido: es normal que la mayoría no tenga track.",
                     className="help")]


def _tracker_section():
    st = _tracker_state()
    return section(
        "Tracker y comparación",
        html.Div(st["group"], id="tr-group", className="help", style={"marginBottom": "4px"}),
        dcc.Checklist(id="tr-opts", options=st["opts"], value=st["value"]),
        # La elipse 2σ real mide ~10 m: invisible en una escena de km. Se puede ampliar solo para verla.
        html.Div([html.Span("Tamaño de la elipse", className="help", style={"marginRight": "8px"}),
                  dcc.Dropdown(id="ell-scale", clearable=False, value=1, style={"width": "120px", "color": "#000"},
                               options=[{"label": "real", "value": 1}, {"label": "×5 (ampliada)", "value": 5},
                                        {"label": "×10 (ampliada)", "value": 10}])],
                 style={"display": "flex", "alignItems": "center", "marginTop": "4px"}),
        # Ocultar tracks cortos (suelen ser ruido): qué quedaría si el postfiltro los quitara.
        html.Div("Ocultar tracks de menos de (s)", className="help", style={"marginTop": "8px"}),
        dcc.Slider(id="min-dur", min=0, max=120, step=5, value=0, allow_direct_input=False,
                   marks={0: "0", 10: "10", 30: "30", 60: "60", 120: "120"}),
        html.Div([html.Span("Run", className="help", style={"marginRight": "8px"}),
                  dcc.RadioItems(id="run", value=st["run"], inline=True, options=st["runs"])],
                 id="run-wrap", style=st["run_style"]),
        html.Div("Al activar las etiquetas conviene ocultar los sensores para ver solo los colores "
                 "del etiquetado. Gris = ruido (no casa con ningún dron real).", className="help",
                 style={"marginTop": "4px"}),
        html.Div(_orphan_children(), id="orphan-info", style={"marginTop": "10px"}))


CHECK_ICON = {"ok": ("✔", "#5ee36a"), "warn": ("!", "#f2d33c"), "fail": ("✖", "#ff6f61")}


def _sub_children():
    """Estado y comprobaciones del Excel de entrega de la iteración actual."""
    if not SUB_DIR:
        return [html.Div("Lanza con --interim (o --submission) para comprobar el Excel de entrega.", className="help")]
    if SUB is None:
        return [html.Div(f"No hay Excel de entrega para esta iteración en {SUB_DIR}. "
                         "Genéralo con `python -m src.cli submit`.", className="help")]
    items = [html.Div(f"{os.path.basename(SUB.path)} · {SUB.n_tracks} tracks · {SUB.n_rows:,} filas".replace(",", "."),
                      className="help", style={"marginBottom": "4px", "color": TEXT})]
    for status, text in SUB.checks:
        icon, color = CHECK_ICON[status]
        items.append(html.Div([html.Span(icon, style={"color": color, "fontWeight": 700, "marginRight": "6px",
                                                      "display": "inline-block", "width": "12px"}),
                               html.Span(text)], className="help", style={"marginBottom": "2px"}))
    return items


def _bottom_style():
    # Panel de comparación solo si hay GT: en eval no hay trayectorias reales y quedaba vacío.
    show = LAYER is not None and LAYER.runs and LAYER.gt_has
    return {"display": "flex" if show else "none"}


def _iteration_section():
    if not ITERATIONS:
        return html.Div(id="iteration-wrap", style={"display": "none"},
                        children=[dcc.Dropdown(id="iteration", options=[], value=None)])
    return html.Div(id="iteration-wrap", children=[section(
        "Iteración",
        dcc.Dropdown(id="iteration", clearable=False, value=ITERATION_DIR, style={"color": "#000"},
                     options=[{"label": label, "value": path} for label, path in ITERATIONS]),
        # Mientras recarga (10–25 s) se muestra "Cargando…": antes no se notaba y parecía que no cambiaba.
        dcc.Loading(html.Div(id="iter-loading", style={"minHeight": "4px"}), type="dot", color="#1fd1b5"),
        html.Div("Cambiar de iteración recarga sensores, drones, tracks, etiquetas y Excel (unos segundos).",
                 className="help", style={"marginTop": "4px"}))])


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "–" if not np.isfinite(v) else f"{v:.1f}"
    return str(v)


def _table(df, highlight=None):
    head = html.Tr([html.Th(c) for c in df.columns])
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            style = {}
            if highlight and c in highlight and isinstance(r[c], (int, float, np.number)) and np.isfinite(r[c]) and r[c] != 0:
                better = (r[c] < 0) if highlight[c] == "low" else (r[c] > 0)
                style = {"color": "#5ee36a" if better else "#ff6f61", "fontWeight": 600}
            cells.append(html.Td(_fmt(r[c]), style=style))
        rows.append(html.Tr(cells))
    return html.Table([html.Thead(head), html.Tbody(rows)], className="tbl")


def _summary_children():
    if LAYER is None or not LAYER.runs:
        return [html.Div("Sin tracks cargados.", className="help")]
    tabs = TL.summary_tables(LAYER)
    if not tabs:
        return [html.Div("Esta iteración no tiene ground truth: solo se pueden ver los tracks, no compararlos.",
                         className="help")]
    out = []
    for name, t in tabs.items():
        it = t["iteration"]
        if len(it):
            r = it.iloc[0]
            out.append(html.Div([
                html.B(f"Run {name}: "),
                f"GOSPA medio {r.gospa_mean:.1f} m (posición {r.gospa_loc:.1f} · perdidos {r.gospa_missed:.1f} · "
                f"falsos {r.gospa_false:.1f}) · {r.pct_tracked:.0f}% del tiempo seguido · "
                f"{int(r.id_switches)} cambios de track · {int(r.tracks_never_matched)} tracks que nunca casan con un dron"],
                className="help", style={"margin": "6px 0", "color": TEXT}))
        out.append(_table(t["drones"]))
    if len(tabs) == 2:
        a, b = tabs["A"]["drones"], tabs["B"]["drones"]
        m = a.merge(b, on="Dron", suffixes=(" A", " B"))
        diff = pd.DataFrame({"Dron": m["Dron"]})
        for col, better in (("% seguido", "high"), ("Error medio (m)", "low"), ("Cambios de track", "low")):
            diff[f"{col} A"] = m[f"{col} A"]
            diff[f"{col} B"] = m[f"{col} B"]
            diff[f"Δ {col}"] = m[f"{col} B"] - m[f"{col} A"]
        out.insert(0, html.Div([html.B("A → B"), " (verde = B mejora, rojo = B empeora)"],
                               className="help", style={"margin": "6px 0", "color": TEXT}))
        out.insert(1, _table(diff, highlight={"Δ % seguido": "high", "Δ Error medio (m)": "low",
                                              "Δ Cambios de track": "low"}))
    return out



app = Dash(__name__, title="Visor 3D multisensor")
app.index_string = app.index_string.replace("</head>", f"""
<style>
 body {{ margin:0; background:{BG}; color:{TEXT}; font-family: Inter, 'Segoe UI', sans-serif; }}
 .sidebar {{ width:330px; min-width:330px; height:100vh; overflow-y:auto; background:{PANEL};
            padding:14px 16px; box-sizing:border-box; border-right:1px solid #24303a; font-size:13px; }}
 .section {{ margin-bottom:14px; }}
 .sec-title {{ font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:{MUTED};
              margin-bottom:6px; font-weight:600; }}
 .btn {{ background:#24303a; color:{TEXT}; border:1px solid #33414d; border-radius:6px;
        padding:6px 12px; cursor:pointer; font-size:13px; margin-right:6px; }}
 .btn:hover {{ background:#2e3c48; }}
 .btn-play {{ background:#1f6f4a; border-color:#2a8a5e; min-width:86px; }}
 .mini {{ font-size:11px; color:{MUTED}; cursor:pointer; margin-right:10px; text-decoration:underline; }}
 label {{ display:block; margin:2px 0; cursor:pointer; }}
 input[type=checkbox], input[type=radio] {{ margin-right:6px; }}
 .Select-control, .Select-menu-outer {{ background:#24303a !important; color:{TEXT} !important; }}
 .rc-slider-mark-text {{ color:{MUTED} !important; font-size:10px; }}
 .help {{ color:{MUTED}; font-size:11px; line-height:1.4; }}
 .sidebar label, .sidebar label span {{ color:{TEXT} !important; }}
 /* Menú de los desplegables (fondo blanco): texto oscuro. Solo .dash-dropdown-content: las casillas y
    botones de opción usan también "dash-options-list-option" y quedaban negro sobre oscuro. */
 .dash-dropdown-content, .dash-dropdown-content *,
 .sidebar .dash-dropdown-content label, .sidebar .dash-dropdown-content label span,
 .sidebar .dash-dropdown-content .dash-dropdown-option, .sidebar .dash-dropdown-content .dash-dropdown-option * {{
    color:#111 !important; opacity:1 !important; }}
 /* Casillas de sensores y drones: texto claro siempre, aunque el hijo traiga su propio color. */
 #sensors, #sensors *, #drones, #drones * {{ color:{TEXT} !important; opacity:1 !important; }}
 #sensors .sub, #drones .sub {{ color:{MUTED} !important; }}
 .sidebar .sub {{ color:{MUTED} !important; }}
 .dash-slider-mark, .rc-slider-mark-text, [class*="mark"] {{ color:{MUTED} !important; font-size:10px; }}
 .bottom {{ height:420px; min-height:420px; border-top:1px solid #24303a; display:flex; flex-direction:column; }}
 .bottom .tab-content {{ flex:1; min-height:0; overflow:auto; }}
 .bottom.collapsed {{ height:auto; min-height:0; }}
 .bottom.collapsed #bottom-body {{ display:none !important; }}
 .bottom-toggle {{ background:{PANEL}; color:{MUTED}; border:none; border-bottom:1px solid #24303a; text-align:left;
                   padding:4px 18px; font-size:12px; cursor:pointer; }}
 .bottom-toggle:hover {{ color:{TEXT}; }}
 .smap-box {{ position:relative; height:210px; margin-bottom:6px; border-radius:6px; overflow:hidden; }}
 .smap-box.max {{ position:fixed; inset:5vh 6vw; height:auto; z-index:3000; border:1px solid #33414d;
                  box-shadow:0 0 0 100vmax rgba(0,0,0,.65); }}
 .smap-max {{ position:absolute; top:4px; right:4px; z-index:10; background:#24303acc; color:{TEXT};
              border:1px solid #33414d; border-radius:4px; font-size:14px; line-height:1; padding:3px 6px; cursor:pointer; }}
 .smap-max:hover {{ background:#33414d; }}
 #sensors label.smap-hl {{ background:#24303a; border-radius:4px; }}
 .tbl {{ border-collapse:collapse; font-size:12px; margin:4px 0 12px; font-variant-numeric:tabular-nums; }}
 .tbl th, .tbl td {{ padding:4px 10px; border-bottom:1px solid #24303a; text-align:right; white-space:nowrap; }}
 .tbl th:first-child, .tbl td:first-child {{ text-align:left; }}
 .tbl th {{ color:{MUTED}; font-weight:600; font-size:11px; }}
</style></head>""")

def serve_layout():
    """La página se construye en cada recarga con el estado actual (iteración elegida, etc.)."""
    return html.Div(style={"display": "flex", "height": "100vh"}, children=[
        html.Div(className="sidebar", children=[
            html.H3("Visor 3D multisensor", style={"margin": "0 0 4px 0", "fontSize": "17px"}),
        html.Div(f"{T0:%d/%m/%Y} · {DS.t0:%H:%M:%S}–{DS.t1:%H:%M:%S} UTC", id="date-range", className="help",
                     style={"marginBottom": "12px"}),

            _iteration_section(),

            section("Cargar datos",
                    dcc.Upload(
                        id="upload-data",
                        children=upload_box("Sensor / drone CSV", "o clic para elegir varios"),
                        multiple=True,
                        accept=".csv"
                    ),
                    html.Div(id="upload-status", className="help", style={"marginTop": "4px"}),
                    dcc.Upload(
                        id="upload-tracks",
                        children=upload_box("tracks.parquet", "o clic para elegir uno"),
                        multiple=False,
                        accept=".parquet",
                        style={"display": "block", "marginTop": "8px"}
                    ),
                    html.Div(id="tracks-upload-status", className="help", style={"marginTop": "4px"})),

            section("Reproducción",
                    html.Div([
                        html.Button("▶ Play", id="btn-play", className="btn btn-play", n_clicks=0),
                        html.Button("⟲ Inicio", id="btn-reset", className="btn", n_clicks=0),
                        html.Button("Fin", id="btn-end", className="btn", n_clicks=0),
                    ], style={"marginBottom": "8px"}),
                    html.Div([html.Span("Velocidad", className="help", style={"marginRight": "8px"}),
                              dcc.Dropdown(id="speed", clearable=False, value=5, style={"width": "100px", "color": "#000"},
                                           options=[{"label": f"{v}×", "value": v} for v in (1, 2, 5, 10, 20, 40)])],
                             style={"display": "flex", "alignItems": "center", "marginBottom": "6px"}),
                    dcc.RadioItems(id="play-mode", value="cum", options=[
                        {"label": "Acumulado (todo hasta t)", "value": "cum"},
                        {"label": "Ventana deslizante", "value": "win"}]),
                    html.Div([html.Span("Ventana (s)", className="help", style={"marginRight": "8px"}),
                              dcc.Input(id="window", type="number", value=20, min=1, max=600, step=1,
                                        style={"width": "70px", "background": "#24303a", "color": TEXT, "border": "1px solid #33414d", "borderRadius": "4px", "padding": "3px 6px"})], style={"marginTop": "4px"}),
                    ),

            section("Sensores",
                    html.Div([html.Span("todos", id="s-all", className="mini"),
                              html.Span("ninguno", id="s-none", className="mini")]),
                    # Con tracks cargados se arranca sin sensores: con todos y en modo acumulado cada paso
                    # del Play enviaba hasta 4 MB al navegador. Se pueden activar a mano.
                    html.Div("Durante el Play (para que vaya fluido): todo lo de los últimos 30 s y una muestra de lo anterior, en el color de su clase. Al pausar se ven todas, con su intensidad por confianza.",
                             className="help", style={"marginBottom": "4px"})
                    if LAYER is not None and LAYER.runs else None,
                    html.Div(_sensors_block(), id="sensors-wrap")),

            section("Trayectorias de drones",
                    html.Div([html.Span("todos", id="d-all", className="mini"),
                              html.Span("ninguno", id="d-none", className="mini")]),
                    html.Div(_drones_checklist(), id="drones-wrap")),

            _tracker_section(),

            section("Excel de entrega",
                    dcc.Checklist(id="sub-show", value=[], options=[
                        {"label": "Pintar el Excel de entrega (líneas rosas)", "value": "on"}]),
                    html.Div(_sub_children(), id="sub-info", style={"marginTop": "4px"})),

            section("Codificación de la confianza",
                    dcc.RadioItems(id="color-mode", value="sensor", options=[
                        {"label": "Color por clase · intensidad = confianza", "value": "sensor"},
                        {"label": "Color por sensor · intensidad = confianza", "value": "bysensor"},
                        {"label": "Escala global (rojo→verde)", "value": "global"}]),
                    dcc.Checklist(id="opts", value=["rays", "sensor_pos", "size_conf", "agl"], options=[
                        {"label": "Tamaño del punto ∝ confianza", "value": "size_conf"},
                        {"label": "Rayos de marcación (cámara, acústico, RF)", "value": "rays"},
                        {"label": "Posición de los sensores", "value": "sensor_pos"},
                        {"label": "Altura sobre terreno (corregir datum vertical)", "value": "agl"}]),
                    ),

            section("Filtros",
                    html.Div("Confianza mínima", className="help"),
                    dcc.Slider(id="min-conf", allow_direct_input=False, min=0, max=1, step=0.05, value=0,
                               marks={0: "0", 0.25: ".25", 0.5: ".5", 0.75: ".75", 1: "1"}),
                    html.Div("Altura máxima mostrada (m)", className="help"),
                    dcc.Slider(id="z-max", allow_direct_input=False, min=100, max=1500, step=50, value=500,
                               marks={100: "100", 500: "500", 1000: "1000", 1500: "1500"}),
                    html.Div("Longitud de los rayos de marcación (m)", className="help"),
                    dcc.Slider(id="ray-len", allow_direct_input=False, min=100, max=3000, step=50, value=1000,
                               marks={100: "100", 1000: "1000", 2000: "2000", 3000: "3000"}),
                    ),

            html.Div(className="help", children=[
                "Los sensores de cámara, acústico y RF pasivo sólo dan azimut/elevación (sin distancia): "
                "se dibujan como rayos desde el sensor y un punto a la longitud indicada. ",
                "Pasa el ratón sobre la posición de cada sensor para ver qué campo de confianza se usa."]),
        ]),

        html.Div(style={"flex": "1", "display": "flex", "flexDirection": "column", "minWidth": 0}, children=[
            html.Div(style={"padding": "10px 18px 0 18px", "display": "flex", "alignItems": "center", "gap": "14px"},
                     children=[
                         html.Div(id="clock", style={"fontSize": "22px", "fontVariantNumeric": "tabular-nums",
                                                     "fontWeight": 600, "minWidth": "110px"}),
                         html.Div(id="counts", className="help"),
                         # Frames por segundo que dibuja el navegador (solo durante el Play).
                         html.Div(id="fps", className="help", style={"marginLeft": "auto", "fontVariantNumeric": "tabular-nums"}),
                     ]),
            html.Div(style={"padding": "4px 26px 0 18px"}, children=[
                dcc.Slider(id="time", min=0, max=DURATION, step=0.1, value=DURATION, marks=_get_marks(),
                           updatemode="drag", allow_direct_input=False)]),
            # El 3D lo pinta el navegador directamente (callback JS de abajo), no un dcc.Graph: Dash
            # repintaba la figura entera cada vez que se giraba la cámara o cambiaba cualquier prop.
            html.Div(id="graph3d", style={"flex": "1", "minHeight": 0, "position": "relative"}),
            # Panel de comparación solo si hay GT: en eval no hay trayectorias reales y quedaba vacío.
            html.Div(className="bottom", id="bottom", style=_bottom_style(),
                     children=[
                # Ocultar/mostrar el panel inferior: deja más sitio al 3D (lo resuelve el navegador).
                html.Button("▾ Ocultar panel de error y resumen", id="bottom-toggle", n_clicks=0,
                            className="bottom-toggle"),
                html.Div(id="bottom-body", style={"flex": "1", "minHeight": 0, "display": "flex",
                                                  "flexDirection": "column"}, children=[
                dcc.Tabs(id="cmp-tabs", value="plots", style={"height": "34px"}, children=[
                    dcc.Tab(label="Error y cobertura", value="plots",
                            style={"padding": "6px", "background": PANEL, "color": MUTED, "border": "none"},
                            selected_style={"padding": "6px", "background": BG, "color": TEXT, "border": "none"},
                            children=[dcc.Graph(id="cmp-graph", style={"height": "380px"},
                                                config={"displaylogo": False})]),
                    dcc.Tab(label="Resumen por dron" + (" · A vs B" if LAYER is not None and len(LAYER.runs) > 1 else ""),
                            value="table",
                            style={"padding": "6px", "background": PANEL, "color": MUTED, "border": "none"},
                            selected_style={"padding": "6px", "background": BG, "color": TEXT, "border": "none"},
                            children=[html.Div(_summary_children(), id="summary",
                                               style={"padding": "6px 18px", "overflow": "auto", "height": "380px"})]),
                ]),
                ]),
            ]),
        ]),

        dcc.Interval(id="tick", interval=PLAY_TICK_MS, disabled=True),
        dcc.Store(id="playing", data=False),
        dcc.Store(id="cmp-now"),
        dcc.Store(id="scene"),  # escena completa del 3D (todo el periodo); el navegador la recorta por tiempo
        dcc.Store(id="bottom-dummy"),
        dcc.Store(id="smap-dummy"),
        dcc.Store(id="smap-dummy2"),
        dcc.Store(id="graph3d-dummy"),
        # Se incrementa al cambiar de iteración: los callbacks que dependen de los datos esperan a la recarga.
        dcc.Store(id="iter-version", data=0),
    ])


app.layout = serve_layout


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
@app.callback(Output("sensors", "value"), Input("s-all", "n_clicks"), Input("s-none", "n_clicks"),
              prevent_initial_call=True)
def _sensors_all_none(_a, _b):
    return list(DS.sensors.keys()) if ctx.triggered_id == "s-all" else []


@app.callback(Output("sensors", "value", allow_duplicate=True), Input("sensor-map", "clickData"),
              State("sensors", "value"), prevent_initial_call=True)
def _sensor_map_click(click, current):
    """Clic en el mini-mapa: activa o desactiva el sensor del punto pulsado."""
    try:
        key = click["points"][0]["customdata"]
    except (TypeError, KeyError, IndexError):
        return no_update
    if key not in DS.sensors:
        return no_update
    current = list(current or [])
    return [k for k in current if k != key] if key in current else current + [key]


@app.callback(Output("drones", "value"), Input("d-all", "n_clicks"), Input("d-none", "n_clicks"),
              prevent_initial_call=True)
def _drones_all_none(_a, _b):
    return list(DS.drones.keys()) if ctx.triggered_id == "d-all" else []


# Reproductor en el navegador (JS): el tick ya no va al servidor. El tiempo avanza según el reloj real
# (velocidad × segundos transcurridos) y, si el 3D aún no ha terminado de dibujar el frame anterior,
# se salta el tick en vez de encolar otro. Así el Play no se queda atrás: salta frames si hace falta.
app.clientside_callback(
    """
    function(_p, _r, _e, _n, playing, t, speed, tmax) {
        const res = (function() {
        const nu = window.dash_clientside.no_update;
        const trig = ((window.dash_clientside.callback_context.triggered || [])[0] || {}).prop_id || "";
        const S = window._visorPlay || (window._visorPlay = {last: null, pending: false, sent: 0, frames: [], fps: ""});
        t = t || 0; speed = speed || 1;
        const gd = document.getElementById("graph3d");
        if (gd && gd.on && !gd._visorHooked) {
            gd.on("plotly_afterplot", () => { S.pending = false; S.frames.push(performance.now()); });
            gd._visorHooked = true;
        }
        if (trig.startsWith("btn-reset")) { S.last = null; S.tf = null; return [playing, !playing, playing ? "⏸ Pausa" : "▶ Play", 0]; }
        if (trig.startsWith("btn-end")) { S.last = null; S.tf = null; return [false, true, "▶ Play", tmax]; }
        if (trig.startsWith("btn-play")) {
            S.last = null; S.tf = null;
            if (playing) { return [false, true, "▶ Play", nu]; }
            return [true, false, "⏸ Pausa", t >= tmax ? 0 : t];
        }
        if (!trig.startsWith("tick") || !playing) { return [nu, nu, nu, nu]; }
        const now = performance.now();
        if (S.last === null) { S.last = now; return [nu, nu, nu, nu]; }
        // Ocupado si Plotly no ha terminado de dibujar el frame anterior (máx. 1 s por si no avisa).
        if (S.pending && now - S.sent < 1000) { return [nu, nu, nu, nu]; }
        const dt = Math.min(2.0, (now - S.last) / 1000);
        S.last = now;
        // Se acumula el tiempo exacto aquí y se emite redondeado a 0,1 s (paso del slider).
        if (S.tf == null || Math.abs(S.tf - t) > 1.5) { S.tf = t; }
        S.tf = Math.min(tmax, S.tf + speed * dt);
        const nt = Math.round(S.tf * 10) / 10;
        if (nt === t && nt < tmax) { return [nu, nu, nu, nu]; }
        S.pending = true; S.sent = now;
        if (nt >= tmax) { return [false, true, "▶ Play", tmax]; }
        return [true, false, "⏸ Pausa", nt];
        })();
        // FPS: frames dibujados (plotly_afterplot) en el último segundo; vacío en pausa.
        const S = window._visorPlay, now = performance.now();
        S.frames = S.frames.filter(x => now - x <= 1000);
        const isPlaying = res[0] === window.dash_clientside.no_update ? playing : res[0];
        const fps = isPlaying ? S.frames.length + " FPS" : "";
        const fpsOut = fps === S.fps ? window.dash_clientside.no_update : fps;
        S.fps = fps;
        return res.concat([fpsOut]);
    }
    """,
    Output("playing", "data"), Output("tick", "disabled"), Output("btn-play", "children"), Output("time", "value"),
    Output("fps", "children"),
    Input("btn-play", "n_clicks"), Input("btn-reset", "n_clicks"), Input("btn-end", "n_clicks"),
    Input("tick", "n_intervals"),
    State("playing", "data"), State("time", "value"), State("speed", "value"), State("time", "max"),
    prevent_initial_call=True,
)


@app.callback(Output("scene", "data"),
              Input("sensors", "value"), Input("drones", "value"),
              Input("opts", "value"), Input("color-mode", "value"), Input("min-conf", "value"),
              Input("ray-len", "value"), Input("z-max", "value"), Input("tr-opts", "value"), Input("run", "value"),
              Input("ell-scale", "value"), Input("min-dur", "value"), Input("sub-show", "value"),
              Input("iter-version", "data"))
def _update_scene(sensors_on, drones_on, opts, color_mode, min_conf, ray_len, z_max, tr_opts, run_name,
                  ell_scale, min_dur, sub_show, _version):
    """Escena completa (todo el periodo) para el navegador; solo se recalcula al cambiar opciones.

    El tiempo no es entrada: el Play, el slider y la ventana los resuelve el navegador (_FRAME_JS)
    recortando cada traza con el tiempo de sus puntos (`_t`), sin volver a pedir nada al servidor.
    """
    # Tras cambiar de iteración, los valores pueden ser de la anterior: quedarse con los que existen.
    sensors_on = [k for k in (sensors_on or []) if k in DS.sensors]
    drones_on = [k for k in (drones_on or []) if k in DS.drones]
    opts = opts or []
    fig = build_figure(TL.FAR, sensors_on, drones_on, opts, color_mode, min_conf or 0,
                       ray_len or 1000, z_max or 500, "cum", None, "agl" in opts,
                       tr_opts or [], run_name or "A", ell_scale or 1, min_dur or 0, bool(sub_show))
    for tr in fig.data:
        # Cuenta como "detección visible": puntos de sensores/etiquetas, no posiciones actuales ni sensores.
        tr["_c"] = bool(tr.get("mode") == "markers" and not tr.get("showlegend")
                        and tr.get("meta") not in ("tracker", "sensor_pos", "drone_pos"))
    tracks_txt = ""
    run = LAYER.runs.get(run_name or "A") if LAYER is not None else None
    if run is not None and len(run.durations):
        shown = int((run.durations >= float(min_dur or 0)).sum())
        tracks_txt = f" · {shown} de {len(run.durations)} tracks" + (f" (≥ {min_dur:g} s)" if min_dur else "")
    return {"data": fig.data, "layout": fig.layout, "t0ms": int(pd.Timestamp(T0).value // 1_000_000),
            "tracks_txt": tracks_txt}


# Dibuja el instante t a partir de la escena completa: oculta (null) los puntos fuera de tiempo.
# Corre en el navegador en cada paso del Play o del slider; no hay viaje al servidor.
app.clientside_callback(
    """
    function(t, scene, playMode, windowS, playing) {
        const nu = window.dash_clientside.no_update;
        if (!scene) { return [nu, nu, nu]; }
        t = t || 0;
        const lo = playMode === "win" ? t - (Number(windowS) || 20) : -Infinity;
        let count = 0;
        const data = scene.data.map(tr => {
            const out = Object.assign({}, tr);
            // Durante el Play, puntos opacos: con opacidad < 1 WebGL ordena y mezcla transparencias en cada frame.
            if (playing && out.marker && out.marker.opacity !== undefined && out.marker.opacity < 1) {
                out.marker = Object.assign({}, out.marker, {opacity: 1});
            }
            // Durante el Play, color fijo por clase (el más vivo de su escala) y tamaño fijo: calcular el color
            // de cada punto con la escala de confianza era lo más caro de cada frame. En pausa vuelve la escala.
            const solid = cs => Array.isArray(cs) && cs.length ? cs[cs.length - 1][1] : null;
            if (playing && out.marker && Array.isArray(out.marker.colorscale) && solid(out.marker.colorscale)) {
                out.marker = Object.assign({}, out.marker, {color: solid(out.marker.colorscale), size: 3.5, showscale: false});
            }
            if (playing && out.line && Array.isArray(out.line.colorscale) && out.name && out.name.endsWith("(rayos)")) {
                out.line = Object.assign({}, out.line, {color: solid(out.line.colorscale)});
            }
            delete out._t; delete out._m; delete out._g; delete out._d; delete out._c; delete out._s;
            const ts = tr._t;
            if (!ts || !tr.x) { return out; }
            if (tr._s) {
                // Ordenada por tiempo: se recorta el tramo [l, t] con búsqueda binaria y se mandan
                // solo esos puntos (Plotly no procesa los ocultos).
                const l = tr._m === "all" ? -Infinity : lo;
                const bs = (v, right) => {
                    let a = 0, b = ts.length;
                    while (a < b) { const m = (a + b) >> 1; if (right ? ts[m] <= v : ts[m] < v) { a = m + 1; } else { b = m; } }
                    return a;
                };
                const i0 = bs(l, false), i1 = bs(t, true);
                // Durante el Play, Plotly 3D recalcula todos los puntos de la escena en cada frame (aunque solo
                // cambie un dron): por encima de unos pocos miles de puntos baja de ~15 FPS. Por eso, solo en Play:
                //  - nubes de detecciones: todo lo de los últimos RECENT_S s y, de antes, como mucho OLD_MAX
                //    puntos por traza (1 de cada 2, 4, 8…, por índice absoluto para que no "bailen");
                //  - rayos de marcación: solo los de los últimos RECENT_S s.
                // En pausa se ve todo.
                const RECENT_S = 30, OLD_MAX = 500;
                let sel = null, j0 = i0;
                if (playing && tr.mode === "markers") {
                    const iR = Math.max(i0, bs(t - RECENT_S, false)), nOld = iR - i0;
                    if (nOld > OLD_MAX) {
                        let k = 2; while (nOld / k > OLD_MAX) { k *= 2; }
                        sel = [];
                        for (let i = i0 + ((k - i0 % k) % k); i < iR; i += k) { sel.push(i); }
                        for (let i = iR; i < i1; i++) { sel.push(i); }
                    }
                } else if (playing && tr._m === "win" && tr.mode === "lines") {
                    j0 = Math.max(i0, bs(t - RECENT_S, false));   // los tríos de un rayo comparten tiempo
                }
                const cut = sel ? (v => Array.isArray(v) ? sel.map(i => v[i]) : v)
                                : (v => Array.isArray(v) ? v.slice(j0, i1) : v);
                for (const k of ["x", "y", "z", "text", "hovertext", "customdata"]) { if (k in out) { out[k] = cut(out[k]); } }
                if (out.marker) { out.marker = Object.assign({}, out.marker, {color: cut(out.marker.color), size: cut(out.marker.size)}); }
                if (out.line) { out.line = Object.assign({}, out.line, {color: cut(out.line.color)}); }
                if (tr._c) { count += Math.max(0, i1 - i0); }
                return out;
            }
            const N = ts.length;
            let show;
            if (tr._m === "last") {
                // Por grupo, el instante más reciente dentro de (t - d, t].
                const d = tr._d, g = tr._g, best = new Map();
                for (let i = 0; i < N; i++) {
                    const ti = ts[i];
                    if (ti === null || ti > t || ti <= t - d) { continue; }
                    const k = g ? g[i] : 0, b = best.get(k);
                    if (b === undefined || ti > b) { best.set(k, ti); }
                }
                show = i => ts[i] !== null && best.get(g ? g[i] : 0) === ts[i];
            } else {
                const l = tr._m === "all" ? -Infinity : lo;
                show = i => ts[i] !== null && ts[i] >= l && ts[i] <= t;
            }
            // Solo se pasan a Plotly los puntos visibles (y los cortes NaN de las líneas, que tienen ts null).
            // Rellenar con null los ocultos obligaba a Plotly a procesarlos todos; con texto en los puntos
            // (nombre del dron) era carísimo: generaba el texto de miles de puntos en cada frame.
            const keep = [];
            for (let i = 0; i < N; i++) {
                if (show(i)) { keep.push(i); if (tr._c && tr.x[i] !== null) { count++; } }
                else if (ts[i] === null && keep.length && ts[keep[keep.length - 1]] !== null) { keep.push(i); }
            }
            const pick = v => Array.isArray(v) ? keep.map(i => v[i]) : v;
            for (const k of ["x", "y", "z", "text", "hovertext", "customdata"]) { if (k in out) { out[k] = pick(out[k]); } }
            if (out.marker) { out.marker = Object.assign({}, out.marker, {color: pick(out.marker.color), size: pick(out.marker.size)}); }
            if (out.line) { out.line = Object.assign({}, out.line, {color: pick(out.line.color)}); }
            return out;
        });
        // Conserva la cámara que haya puesto el usuario (misma iteración).
        let layout = scene.layout;
        const gd = document.getElementById("graph3d");
        if (gd && gd.layout && gd.layout.scene && gd.layout.scene.camera && gd.layout.uirevision === layout.uirevision) {
            layout = Object.assign({}, layout, {scene: Object.assign({}, layout.scene, {camera: gd.layout.scene.camera})});
        }
        // Durante el Play, sin hover: Plotly 3D hace una pasada extra de dibujo por frame para detectar el ratón.
        if (playing) {
            layout = Object.assign({}, layout, {hovermode: false,
                                                scene: Object.assign({}, layout.scene, {hovermode: false})});
        }
        const clock = new Date(scene.t0ms + t * 1000).toISOString().substr(11, 8);
        const counts = count.toLocaleString("es-ES") + " detecciones visibles" + scene.tracks_txt;

        // Dibujo. Entero (Plotly.react) al cambiar la escena o Play/Pausa; en cada paso de tiempo solo
        // se actualizan las trazas que dependen del tiempo (Plotly.restyle), que es bastante más barato.
        const F = window._visorFrame || (window._visorFrame = {});
        const draw = () => {
            const el = document.getElementById("graph3d");
            if (!el || !window.Plotly) { setTimeout(draw, 150); return; }   // Plotly lo carga dcc.Graph del panel inferior
            const full = !el.data || F.scene !== scene || F.playing !== !!playing || el.data.length !== data.length;
            if (full) {
                F.scene = scene; F.playing = !!playing;
                window.Plotly.react(el, data, Object.assign({}, layout, {autosize: true}),
                                    {displaylogo: false, scrollZoom: true, responsive: true});
                return;
            }
            const idx = [], upd = {};
            const keys = ["x", "y", "z", "text", "hovertext", "customdata", "marker.color", "marker.size", "line.color"];
            keys.forEach(k => { upd[k] = []; });
            scene.data.forEach((tr, i) => {
                if (!tr._t) { return; }
                idx.push(i);
                const d = data[i];
                keys.forEach(k => {
                    const [a, b] = k.split(".");
                    const v = b ? (d[a] ? d[a][b] : undefined) : d[a];
                    upd[k].push(Array.isArray(v) ? v : undefined);   // undefined = no tocar
                });
            });
            keys.forEach(k => { if (upd[k].every(v => v === undefined)) { delete upd[k]; } });
            if (idx.length) { window.Plotly.restyle(el, upd, idx); }
        };
        draw();
        return [window.dash_clientside.no_update, clock, counts];
    }
    """,
    Output("graph3d-dummy", "data"), Output("clock", "children"), Output("counts", "children"),
    Input("time", "value"), Input("scene", "data"), Input("play-mode", "value"), Input("window", "value"),
    Input("playing", "data"),
)


def _now_shape(t):
    x = (DS.t0 + pd.Timedelta(seconds=float(t or 0))).isoformat()
    return {"type": "line", "name": "now", "xref": "x", "yref": "paper", "x0": x, "x1": x, "y0": 0, "y1": 1,
            "line": {"color": TEXT, "width": 1}}


@app.callback(Output("cmp-graph", "figure"), Input("run", "value"), Input("iter-version", "data"),
              State("time", "value"))
def _update_cmp(run_name, _version, t):
    """Panel inferior. Solo se recalcula al cambiar de run o de iteración; la línea del instante
    actual la mueve el navegador (callback JS de abajo), sin ir al servidor en cada paso del Play."""
    if LAYER is None or not LAYER.runs or not LAYER.gt_has:
        return go.Figure(layout=dict(paper_bgcolor=BG, plot_bgcolor=BG))
    run_name = run_name if run_name in LAYER.runs else "A"
    if run_name not in _CMP_CACHE:
        _CMP_CACHE[run_name] = TL.comparison_figure(go, make_subplots, LAYER, run_name, DS, None, _drone_colors(),
                                                    BG, TEXT, MUTED)
    fig = go.Figure(_CMP_CACHE[run_name])
    # La línea del instante actual la dibuja el navegador encima (callback JS); aquí no va como shape.
    # Origen de tiempos (ms, UTC sin zona como el eje) para que el JS sitúe la línea.
    fig.layout.meta = {"t0ms": int(pd.Timestamp(DS.t0).value // 1_000_000)}
    return fig


app.clientside_callback(
    """
    function(active, _fig) {
        // Mini-mapa: color a los sensores activos, gris al resto, resaltado del que se señala en la lista.
        const S = window.__smap = window.__smap || {hover: null, active: []};
        S.active = active || [];
        S.apply = function() {
            const gd = document.querySelector("#sensor-map .js-plotly-plot");
            if (!gd || !gd.data) { return; }
            const on = new Set(S.active), hv = S.hover, OFF = "#4a525a";
            const col = [], op = [], sz = [], txt = [], idx = [];
            gd.data.forEach((tr, i) => {
                const m = tr.meta || {};
                if (!m.r) { return; }
                idx.push(i);
                if (m.r === "lbl") {
                    // Nombre corto en el color del sensor si está activo, gris si no; en negrita el señalado.
                    // En pequeño, solo la del señalado (si no, tapan el mapa); maximizado, todas.
                    txt.push(m.items.map(it => it.filter(([k]) => S.max || k === hv).map(([k, nm, c]) => {
                        const s = `<span style="color:${on.has(k) || k === hv ? c : "#7c8792"}">${nm}</span>`;
                        return k === hv ? `<b>${s}</b>` : s;
                    }).join("<br>")).map(t => t ? "   " + t : ""));
                    col.push(null); op.push(1); sz.push(null);
                    return;
                }
                const a = on.has(m.k), h = hv === m.k, dim = hv && !h;
                const c = a || h ? m.c : OFF;
                col.push(c); txt.push(null);
                if (m.r === "det") { op.push(h ? 0.95 : dim ? 0.06 : a ? 0.6 : 0.18); sz.push((h ? 5 : 3) + (S.max ? 2 : 0)); }
                else if (m.r === "fan") { op.push(h ? 0.8 : dim ? 0.03 : a ? 0.35 : 0.1); sz.push(null); }
                else { op.push(dim ? 0.35 : 1); sz.push(h ? 15 : a ? 10 : 7); }
            });
            if (!idx.length) { return; }
            const upd = {opacity: op};
            upd["marker.color"] = idx.map((i, j) => gd.data[i].meta.r === "fan" || gd.data[i].meta.r === "lbl" ? gd.data[i].marker && gd.data[i].marker.color : col[j]);
            upd["line.color"] = idx.map((i, j) => gd.data[i].meta.r === "fan" ? col[j] : (gd.data[i].line || {}).color);
            upd["marker.size"] = idx.map((i, j) => sz[j] === null ? (gd.data[i].marker || {}).size : sz[j]);
            upd["text"] = idx.map((i, j) => txt[j] === null ? gd.data[i].text : txt[j]);
            Plotly.restyle(gd, upd, idx);
        };
        if (!S.init) {
            S.init = true;
            // Pasar el ratón por un sensor de la lista resalta su zona (delegado: la lista se regenera).
            const keyOf = ev => {
                const lab = ev.target.closest && ev.target.closest("#sensors label");
                const inp = lab && lab.querySelector("input");
                return [lab, inp ? inp.value : null];
            };
            document.addEventListener("mouseover", ev => {
                const [lab, k] = keyOf(ev);
                if (k && k !== S.hover) {
                    document.querySelectorAll("#sensors label.smap-hl").forEach(e => e.classList.remove("smap-hl"));
                    lab.classList.add("smap-hl"); S.hover = k; S.apply();
                }
            });
            document.addEventListener("mouseout", ev => {
                const [lab, k] = keyOf(ev);
                if (k && !(ev.relatedTarget && lab.contains(ev.relatedTarget))) {
                    lab.classList.remove("smap-hl"); S.hover = null; S.apply();
                }
            });
            document.addEventListener("keydown", ev => {
                const box = document.getElementById("smap-box");
                if (ev.key === "Escape" && box && box.classList.contains("max")) {
                    document.getElementById("smap-max").click();
                }
            });
        }
        // El dcc.Graph puede no haber pintado aún la figura nueva.
        setTimeout(S.apply, 30);
        return window.dash_clientside.no_update;
    }
    """,
    Output("smap-dummy", "data"), Input("sensors", "value"), Input("sensor-map", "figure"),
)


app.clientside_callback(
    """
    function(n) {
        // Maximiza el mini-mapa (fijo sobre la pantalla) y permite zoom con recuadro; al cerrar, vista inicial.
        const box = document.getElementById("smap-box"), btn = document.getElementById("smap-max");
        const gd = document.querySelector("#sensor-map .js-plotly-plot");
        if (!box || !gd) { return window.dash_clientside.no_update; }
        const max = (n || 0) % 2 === 1;
        box.classList.toggle("max", max);
        if (window.__smap) { window.__smap.max = max; window.__smap.apply(); }
        btn.textContent = max ? "✕" : "⤢";
        const m = (gd.layout && gd.layout.meta) || {};
        setTimeout(() => {
            Plotly.Plots.resize(gd);
            Plotly.relayout(gd, max ? {dragmode: "zoom", "font.size": 13}
                                    : {dragmode: false, "font.size": 12, "xaxis.range": m.xr, "yaxis.range": m.yr});
        }, 30);
        return window.dash_clientside.no_update;
    }
    """,
    Output("smap-dummy2", "data"), Input("smap-max", "n_clicks"),
)


app.clientside_callback(
    """
    function(n) {
        // Pliega/despliega el panel inferior con una clase CSS (sin tocar el style que pone el servidor).
        const el = document.getElementById("bottom"), btn = document.getElementById("bottom-toggle");
        if (!el || !btn) { return window.dash_clientside.no_update; }
        const collapsed = (n || 0) % 2 === 1;
        el.classList.toggle("collapsed", collapsed);
        btn.textContent = collapsed ? "▸ Mostrar panel de error y resumen" : "▾ Ocultar panel de error y resumen";
        // Que el 3D y las gráficas de abajo se ajusten al nuevo tamaño.
        setTimeout(() => window.dispatchEvent(new Event("resize")), 50);
        return window.dash_clientside.no_update;
    }
    """,
    Output("bottom-dummy", "data"), Input("bottom-toggle", "n_clicks"),
)


app.clientside_callback(
    """
    function(t, _fig) {
        // Línea del instante actual sobre el panel inferior: un div HTML encima de la gráfica, colocado con
        // la escala del eje x. Moverla no redibuja nada de Plotly (antes costaba ~100 ms por frame).
        const nu = window.dash_clientside.no_update;
        const place = (tries) => {
            const gd = document.querySelector("#cmp-graph .js-plotly-plot");
            const fl = gd && gd._fullLayout, xa = fl && fl.xaxis;
            if (!xa || !xa.c2p || !fl._size || !gd.layout.meta) { if (tries > 0) { setTimeout(() => place(tries - 1), 200); } return; }
            let line = gd.querySelector(".visor-now");
            if (!line) {
                line = document.createElement("div");
                line.className = "visor-now";
                line.style.cssText = "position:absolute;width:1px;background:#d9e1e8;pointer-events:none;z-index:5;";
                gd.style.position = "relative";
                gd.appendChild(line);
            }
            const px = xa._offset + xa.c2p(gd.layout.meta.t0ms + (t || 0) * 1000);
            line.style.left = px + "px";
            line.style.top = fl._size.t + "px";
            line.style.height = fl._size.h + "px";
        };
        place(10);
        return nu;
    }
    """,
    Output("cmp-now", "data"), Input("time", "value"), Input("cmp-graph", "figure"),
)


def _apply_uploaded_tracks(contents, filename):
    """Carga un tracks.parquet subido y actualiza LAYER; devuelve el estado textual."""
    global LAYER
    if not contents:
        return "Sin fichero."
    interim = _interim_dir()
    if not interim:
        return "No hay data/interim/origins.json; lanza el visor con --interim."
    try:
        _, content_string = contents.split(",", 1)
        tracks = pd.read_parquet(io.BytesIO(base64.b64decode(content_string)))
    except Exception as exc:
        return f"Error leyendo {filename}: {exc}"
    group = LAYER.split_group if LAYER is not None else (
        TL.infer_split_group(ITERATION_DIR) if ITERATION_DIR else None)
    if group is None and "split_group" in tracks.columns:
        groups = [str(value) for value in tracks["split_group"].dropna().unique()]
        if len(groups) == 1:
            group = groups[0]
    if group is None:
        return "No se pudo deducir split_group; abre una iteración o sube un parquet con una sola."
    try:
        origins = TL.load_origins_for(interim)
        gt = TL.load_gt_for(interim, group)
        run = TL.load_run_frame("A", tracks, group, origins, gt, DS, T0, _cfg())
    except Exception as exc:
        return f"Error cargando tracks: {exc}"
    if run.tracks.empty:
        return f"El parquet no tiene filas para {group}."
    if LAYER is None:
        gt_view = {key: TL.viewer_drone_key(key) for key in gt.drone_key.unique()}
        LAYER = TL.TrackLayer(split_group=group, runs={"A": run}, gt_has=len(gt) > 0,
                              labelled=pd.DataFrame(), gt_view=gt_view)
    else:
        LAYER.runs["A"] = run
        LAYER.gt_has = LAYER.gt_has or len(gt) > 0
    TL.prepare_for_playback(LAYER)
    _CMP_CACHE.clear()
    return f"Cargado {filename}: {run.tracks.track_id.nunique()} tracks · {group}"


@app.callback(
    Output("iteration", "value", allow_duplicate=True),
    Output("sensors-wrap", "children"), Output("drones-wrap", "children"),
    Output("time", "max", allow_duplicate=True), Output("time", "marks", allow_duplicate=True),
    Output("time", "value", allow_duplicate=True), Output("date-range", "children", allow_duplicate=True),
    Output("tr-group", "children"), Output("tr-opts", "options"), Output("tr-opts", "value"),
    Output("run", "options"), Output("run", "value"), Output("run-wrap", "style"),
    Output("bottom", "style"), Output("summary", "children"), Output("sub-info", "children"),
    Output("iter-version", "data"), Output("iter-loading", "children"), Output("orphan-info", "children"),
    Output("tracks-upload-status", "children"),
    Input("iteration", "value"), Input("upload-tracks", "contents"),
    State("upload-tracks", "filename"), State("iter-version", "data"),
    prevent_initial_call=True,
)
def _on_iteration(iteration_dir, upload_contents, upload_filename, version):
    """Cambia de iteración o carga un tracks.parquet sin relanzar el visor."""
    if ctx.triggered_id == "upload-tracks":
        status = _apply_uploaded_tracks(upload_contents, upload_filename)
        st = _tracker_state()
        return (no_update, no_update, no_update, no_update, no_update, no_update, no_update,
                st["group"], st["opts"], st["value"], st["runs"], st["run"], st["run_style"],
                _bottom_style(), _summary_children(), _sub_children(), (version or 0) + 1,
                no_update, no_update, status)
    if not iteration_dir or iteration_dir == ITERATION_DIR:
        return (no_update,) * 20
    previous_dir = ITERATION_DIR
    try:
        _load_all(iteration_dir)
    except Exception as exc:  # una iteración rota no debe dejar el selector desincronizado
        try:
            _load_all(previous_dir)
        except Exception:
            pass
        return (previous_dir,) + (no_update,) * 18 + (f"No se pudo cargar la iteración: {exc}",)
    st = _tracker_state()
    date_txt = f"{T0:%d/%m/%Y} · {DS.t0:%H:%M:%S}–{DS.t1:%H:%M:%S} UTC"
    # Se devuelven las listas enteras (no solo sus opciones): Dash dejaba sin nombre las opciones
    # nuevas con etiquetas compuestas, y solo se veían las de sensores comunes a ambas iteraciones.
    return (iteration_dir, _sensors_block(), _drones_checklist(),
            DURATION, _get_marks(), DURATION, date_txt,
            st["group"], st["opts"], st["value"], st["runs"], st["run"], st["run_style"],
            _bottom_style(), _summary_children(), _sub_children(), (version or 0) + 1, "", _orphan_children(), "")

@app.callback(
    Output("sensors", "options"), Output("sensors", "value", allow_duplicate=True),
    Output("drones", "options"), Output("drones", "value", allow_duplicate=True),
    Output("time", "max"), Output("time", "marks"), Output("time", "value", allow_duplicate=True),
    Output("date-range", "children"), Output("upload-status", "children"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    State("sensors", "value"), State("drones", "value"),
    prevent_initial_call=True
)
def _upload_csv(contents_list, filenames, current_sensors, current_drones):
    global DS
    if not contents_list:
        return (no_update,) * 9

    sensors_dict = dict(DS.sensors)
    drones_dict = dict(DS.drones)
    new_sensors, new_drones, errors = [], [], []

    for content, fname in zip(contents_list, filenames):
        try:
            _, content_string = content.split(",", 1)
            decoded = base64.b64decode(content_string).decode("utf-8", errors="replace")
            buf = io.StringIO(decoded)
            if fname.startswith("DroneTag_") or "geo_altitude" in decoded[:500]:
                dr = _read_drone(buf, filename=fname)
                drones_dict[dr.key] = dr
                new_drones.append(dr.key)
            else:
                s = _read_sensor(buf, filename=fname)
                sensors_dict[s.key] = s
                new_sensors.append(s.key)
        except Exception as e:
            errors.append(f"{fname}: {e}")

    DS = build_dataset(list(sensors_dict.values()), list(drones_dict.values()))
    _refresh_globals()
    # El origen del visor puede cambiar con los CSV nuevos: reproyectar tracks y etiquetas.
    _load_layer()
    _CMP_CACHE.clear()

    s_val = list(dict.fromkeys((current_sensors or []) + new_sensors))
    d_val = list(dict.fromkeys((current_drones or []) + new_drones))
    date_txt = f"{T0:%d/%m/%Y} · {DS.t0:%H:%M:%S}–{DS.t1:%H:%M:%S} UTC"
    status = f"Cargados: {len(new_sensors)} sensores, {len(new_drones)} drones."
    if errors:
        status += " Error en: " + "; ".join(errors)

    return (_get_sensor_options(), s_val, _get_drone_options(), d_val,
            DURATION, _get_marks(), DURATION, date_txt, status)
if __name__ == "__main__":
    print(f"Abrir http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
