"""Tracks de sensores autorreportados (cyber / RF con posición) por serial.

Flujo: paso opcional al final del tracker, después del postfiltro y antes de
renumerar. Construye un track por serial con las posiciones que el propio dron
emite (DroneID / Remote ID vía cyber, receptores RF que decodifican posición),
lo lleva a la rejilla de 100 ms y lo fusiona con los tracks del EKF: los puntos
EKF dentro del tubo de un track autorreportado se absorben.

Hallazgos que fijan los defaults (auditoría en `reports/cyber_rf/`):
- Solo las filas `Rotary Wing UAS` con serial son el dron. `Non-drone` es el
  home point y `UAS Transmitter` el piloto/mando (~330 m del dron).
- Cyber llega ~1 s tarde respecto al GT; RF ILYS sin retraso.
- STUG reporta altura sobre el despegue (AGL), CEQX altitud absoluta y RF no
  trae altitud: `u` se reconstruye con la cota del terreno del sitio.
- STUG repite la última posición durante decenas de segundos (posición
  congelada): una repetición exacta solo vale `stale_s`.
- Un mismo dron aparece como `1581F45...` (Remote ID) y `F45...` (DroneID): se
  normaliza quitando el prefijo de fabricante de 4 dígitos.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.schema import TRACK_COLUMNS

_RID_PREFIX = re.compile(r"^\d{4}[0-9A-Z]")


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def normalize_serial(serial: Any) -> str | None:
    """Quita el prefijo de fabricante ANSI/CTA-2063 (4 dígitos) de Remote ID."""
    if serial is None or (isinstance(serial, float) and np.isnan(serial)):
        return None
    text = str(serial).strip().upper()
    if not text or text in ("NONE", "NAN", "UNKNOWN"):
        return None
    if len(text) >= 18 and _RID_PREFIX.match(text):
        text = text[4:]
    return text


def _origin_alt(group: pd.DataFrame) -> float:
    """Altitud del origen ENU de la iteración (`alt - u` de cualquier sensor)."""
    rows = group[np.isfinite(group["sensor_alt_m"]) & np.isfinite(group["sensor_u"])]
    if rows.empty:
        rows = group[np.isfinite(group["raw_alt_m"]) & np.isfinite(group["raw_u"])]
        if rows.empty:
            return float("nan")
        return float(np.median(rows["raw_alt_m"] - rows["raw_u"]))
    return float(np.median(rows["sensor_alt_m"] - rows["sensor_u"]))


def select_observations(detections: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Filas utilizables: tipo/clase/serial válidos, posición cruda y `u` reconstruida."""
    sr_cfg = _subcfg(cfg, "selfreport")
    types = set(sr_cfg.get("sensor_types", ["cyber", "rf"]))
    classes = set(sr_cfg.get("classes", ["Rotary Wing UAS"]))
    exclude = set(sr_cfg.get("exclude_sensor_ids", []) or [])
    require_serial = bool(sr_cfg.get("require_serial", True))
    alt_mode_by_code: Mapping[str, str] = sr_cfg.get("altitude_mode_by_sensor_code", {}) or {}
    ground_alt = float(sr_cfg.get("site_ground_alt_m", 73.0))
    default_agl = float(sr_cfg.get("default_agl_m", 30.0))
    offsets_by_type: Mapping[str, float] = sr_cfg.get("latency_ms_by_type", {}) or {}
    columns = ["split_group", "ts_ms", "sensor_id", "sensor_type", "sensor_code",
               "class_norm", "serial_norm", "raw_n", "raw_e", "raw_alt_m"]
    frame = detections[
        detections["sensor_type"].isin(types)
        & detections["class_norm"].isin(classes)
        & ~detections["sensor_id"].isin(exclude)
        & np.isfinite(detections["raw_n"])
        & np.isfinite(detections["raw_e"])
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns + ["serial_key", "u", "u_known", "t_ms"])
    out: list[pd.DataFrame] = []
    for split_group, group in frame.groupby("split_group", sort=False):
        origin_alt = _origin_alt(detections[detections["split_group"] == split_group])
        ground_u = ground_alt - origin_alt if np.isfinite(origin_alt) else 0.0
        group = group[columns].copy()
        group["serial_key"] = group["serial_norm"].map(normalize_serial)
        if require_serial:
            group = group[group["serial_key"].notna()]
        modes = group["sensor_code"].map(lambda code: alt_mode_by_code.get(str(code), "none"))
        alt = group["raw_alt_m"].astype(float)
        u = np.full(len(group), ground_u + default_agl)
        agl = (modes == "agl").to_numpy() & np.isfinite(alt.to_numpy())
        u[agl] = ground_u + alt.to_numpy()[agl]
        # Altitud absoluta; 0 se trata como ausente.
        msl = (modes == "msl").to_numpy() & np.isfinite(alt.to_numpy()) & (alt.to_numpy() != 0.0)
        u[msl] = alt.to_numpy()[msl] - origin_alt
        group["u"] = u
        group["u_known"] = agl | msl
        offsets = group["sensor_type"].map(lambda kind: float(offsets_by_type.get(str(kind), 0.0)))
        group["t_ms"] = group["ts_ms"].astype(np.int64) + offsets.astype(np.int64)
        out.append(group)
    if not out:
        return pd.DataFrame(columns=columns + ["serial_key", "u", "u_known", "t_ms"])
    return pd.concat(out, ignore_index=True)


def _clean_serial(obs: pd.DataFrame, sr_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Quita posiciones congeladas y saltos imposibles de un serial."""
    stale_ms = float(sr_cfg.get("stale_s", 3.0)) * 1000.0
    max_speed = float(sr_cfg.get("max_speed_mps", 45.0))
    obs = obs.sort_values("t_ms")
    # Posición congelada: la misma (n, e) repetida solo vale `stale_s`
    # desde su primera aparición por sensor.
    keep = np.ones(len(obs), dtype=bool)
    for _, rows in obs.groupby("sensor_id", sort=False):
        idx = rows.index
        n = rows["raw_n"].to_numpy()
        e = rows["raw_e"].to_numpy()
        t = rows["t_ms"].to_numpy()
        first_t = t[0]
        for i in range(1, len(rows)):
            if n[i] == n[i - 1] and e[i] == e[i - 1]:
                if t[i] - first_t > stale_ms:
                    keep[obs.index.get_loc(idx[i])] = False
            else:
                first_t = t[i]
    obs = obs[keep]
    # Saltos: descarta iterativamente el punto con peor velocidad implícita
    # respecto a ambos vecinos.
    for _ in range(len(obs)):
        if len(obs) < 3:
            break
        t = obs["t_ms"].to_numpy() / 1000.0
        p = obs[["raw_n", "raw_e"]].to_numpy()
        dt = np.maximum(np.diff(t), 0.2)
        speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
        prev_speed = np.r_[0.0, speed]
        next_speed = np.r_[speed, 0.0]
        # Un extremo solo tiene un vecino.
        prev_speed[0] = next_speed[0]
        next_speed[-1] = prev_speed[-1]
        bad = np.minimum(prev_speed, next_speed)
        worst = int(np.argmax(bad))
        if bad[worst] <= max_speed:
            break
        obs = obs.drop(obs.index[worst])
    return obs


def _segments(obs: pd.DataFrame, max_gap_ms: float) -> list[pd.DataFrame]:
    t = obs["t_ms"].to_numpy()
    if len(t) == 0:
        return []
    cuts = np.where(np.diff(t) > max_gap_ms)[0] + 1
    return [obs.iloc[a:b] for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)])]


def build_selfreport_tracks(
    detections: pd.DataFrame,
    cfg: Mapping[str, Any],
    grid_ms: int,
) -> pd.DataFrame:
    """Tracks por serial en la rejilla: interpolación entre reportes y coasting corto."""
    sr_cfg = _subcfg(cfg, "selfreport")
    obs = select_observations(detections, cfg)
    if obs.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    max_gap_ms = float(sr_cfg.get("max_gap_s", 5.0)) * 1000.0
    coast_ms = float(sr_cfg.get("coast_s", 1.0)) * 1000.0
    lead_ms = float(sr_cfg.get("lead_s", 0.0)) * 1000.0
    min_points = int(sr_cfg.get("min_points", 2))
    smooth = int(sr_cfg.get("smooth_points", 1))
    sigma = float(sr_cfg.get("sigma_m", 20.0))
    rows: list[pd.DataFrame] = []
    alt_fill_ms = float(sr_cfg.get("altitude_fill_s", 0.0)) * 1000.0
    for (split_group, serial), group in obs.groupby(["split_group", "serial_key"], sort=False):
        group = _clean_serial(group, sr_cfg)
        # Filas sin altitud (RF): toman la `u` de otro sensor del mismo serial
        # si hay una conocida a <= `altitude_fill_s`.
        if alt_fill_ms > 0 and group["u_known"].any() and not group["u_known"].all():
            known = group[group["u_known"]]
            tk = known["t_ms"].to_numpy(dtype=float)
            missing = ~group["u_known"].to_numpy()
            tm = group["t_ms"].to_numpy(dtype=float)[missing]
            nearest = np.abs(tm[:, None] - tk[None, :]).min(axis=1)
            filled = np.interp(tm, tk, known["u"].to_numpy(dtype=float))
            u = group["u"].to_numpy(dtype=float).copy()
            idx = np.where(missing)[0]
            ok = nearest <= alt_fill_ms
            u[idx[ok]] = filled[ok]
            group = group.assign(u=u)
        # Reportes casi simultáneos de varios sensores: media por instante.
        group = (
            group.assign(t_bin=(group["t_ms"] // 200) * 200)
            .groupby("t_bin", as_index=False)
            .agg(t_ms=("t_ms", "mean"), raw_n=("raw_n", "mean"), raw_e=("raw_e", "mean"),
                 u=("u", "mean"), class_norm=("class_norm", "first"),
                 sensor_id=("sensor_id", "first"))
        )
        for index, seg in enumerate(_segments(group, max_gap_ms)):
            if len(seg) < min_points:
                continue
            t = seg["t_ms"].to_numpy(dtype=float)
            pos = seg[["raw_n", "raw_e", "u"]].to_numpy(dtype=float)
            if smooth > 1 and len(seg) >= smooth:
                kernel = np.ones(smooth) / smooth
                padded = np.pad(pos, ((smooth // 2, smooth - 1 - smooth // 2), (0, 0)), mode="edge")
                pos = np.column_stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)])
            start = int(np.ceil((t[0] - lead_ms) / grid_ms) * grid_ms)
            stop = int(np.floor((t[-1] + coast_ms) / grid_ms) * grid_ms)
            if stop < start:
                continue
            grid = np.arange(start, stop + 1, grid_ms, dtype=np.int64)
            values = np.column_stack([np.interp(grid, t, pos[:, k]) for k in range(3)])
            # Coasting tras el último reporte: velocidad de los dos últimos puntos.
            after = grid > t[-1]
            if after.any() and len(t) >= 2 and t[-1] - t[-2] > 0:
                vel = (pos[-1] - pos[-2]) / ((t[-1] - t[-2]) / 1000.0)
                speed = float(np.linalg.norm(vel[:2]))
                cap = float(sr_cfg.get("max_speed_mps", 45.0))
                if speed > cap:
                    vel = vel * (cap / speed)
                vel[2] = 0.0
                values[after] = pos[-1] + np.outer((grid[after] - t[-1]) / 1000.0, vel)
            last_update = np.searchsorted(t, grid, side="right") - 1
            frame = pd.DataFrame({
                "split_group": split_group,
                "ts_ms": grid,
                "track_id": f"sr_{serial}_{index}",
                "n": values[:, 0],
                "e": values[:, 1],
                "u": values[:, 2],
                "C_nn": sigma**2, "C_ne": 0.0, "C_nu": 0.0,
                "C_ee": sigma**2, "C_eu": 0.0, "C_uu": sigma**2,
                "status": np.where(after, "coast", "confirmed"),
                "hits": np.maximum(last_update + 1, 1),
                "misses": 0,
                "age": np.arange(len(grid)) + 1,
                "last_update_ms": t[np.clip(last_update, 0, len(t) - 1)].astype(np.int64),
                "sensor_class_hint": seg["class_norm"].iloc[0],
                "sensor_serial_hint": serial,
                "classification": "Unknown",
                "classification_confidence": np.nan,
                "identity": "Unknown",
            })
            rows.append(frame)
    if not rows:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(rows, ignore_index=True)[TRACK_COLUMNS]


def merge_selfreport(
    ekf: pd.DataFrame,
    selfreport: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Absorbe puntos EKF dentro del tubo de un track autorreportado.

    Un punto EKF a distancia horizontal <= `absorb_radius_m` de un track
    autorreportado en el mismo timestamp se elimina. Si un track EKF pierde
    al menos `absorb_track_ratio` de sus puntos solapados, se elimina entero.
    """
    sr_cfg = _subcfg(cfg, "selfreport")
    if selfreport.empty:
        return ekf
    if ekf.empty:
        return selfreport
    radius = float(sr_cfg.get("absorb_radius_m", 50.0))
    track_ratio = float(sr_cfg.get("absorb_track_ratio", 0.5))
    sr = selfreport[["split_group", "ts_ms", "n", "e"]].rename(columns={"n": "sn", "e": "se"})
    joined = ekf.reset_index().merge(sr, on=["split_group", "ts_ms"], how="inner")
    if joined.empty:
        return pd.concat([ekf, selfreport], ignore_index=True)
    close = np.hypot(joined["n"] - joined["sn"], joined["e"] - joined["se"]) <= radius
    absorbed = set(joined.loc[close, "index"].tolist())
    drop = ekf.index.isin(absorbed)
    if track_ratio < 1.0:
        overlap = joined.groupby("track_id")["index"].nunique()
        hit = joined[close].groupby("track_id")["index"].nunique()
        ratio = (hit / overlap).fillna(0.0)
        whole = set(ratio[ratio >= track_ratio].index)
        drop |= ekf["track_id"].isin(whole).to_numpy()
    return pd.concat([ekf[~drop], selfreport], ignore_index=True)
