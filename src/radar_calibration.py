"""Calibración por sensor y mapa de clutter estático para detecciones radar.

Dos piezas independientes, ambas desactivadas por defecto
(`tracker.radar_calibration`):

1. **Corrección por sensor** (`corrections`): rotación de azimut y desplazamiento
   de rango respecto a la posición del sensor, y desplazamiento vertical. La
   altura se corrige en forma "altura sobre el sensor":
   `u' = u + u_offset_m + (sensor_alt_ref_m - sensor_alt_m)` si
   `sensor_alt_ref_m` está definido; así un sensor que declara mal su propia
   altitud (p. ej. NYTF con 2 m en vez de ~75 m) se corrige aunque esa altitud
   cambie entre iteraciones. `sigma_h_m`/`sigma_u_m` sustituyen la σ de la
   detección por la dispersión residual del sensor tras corregir (componente
   `sigma` de `apply`). Los parámetros se ajustan con GT de `test`
   (`fit_corrections`); `split_group_corrections` permite inyectar ajustes
   leave-one-iteration-out por iteración y tiene prioridad.
2. **Mapa de clutter** (`clutter_map`): sin GT. Por iteración y sensor divide el
   plano en celdas y cuenta en cuántos intervalos de tiempo distintos aparece
   cada celda. Las celdas ocupadas una fracción alta del tiempo activo del
   sensor son ecos fijos (suelo, edificios) y sus detecciones se descartan.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

CORRECTION_KEYS = (
    "az_deg", "range_m", "dn_m", "de_m", "u_offset_m", "sensor_alt_ref_m", "sigma_h_m", "sigma_u_m",
)


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


# --------------------------------------------------------------------------
# Mapa de clutter
# --------------------------------------------------------------------------


def clutter_mask(detections: pd.DataFrame, calib_cfg: Mapping[str, Any]) -> pd.Series:
    """True para detecciones en celdas de clutter estático (sin usar GT).

    Se calcula por (`split_group`, `sensor_id`) con todas las detecciones de
    posición de los tipos de sensor indicados, antes del prefiltro de clase.
    """
    cfg = _subcfg(calib_cfg, "clutter_map")
    mask = pd.Series(False, index=detections.index)
    if not bool(cfg.get("enabled", False)) or detections.empty:
        return mask
    cell = float(cfg.get("cell_m", 25.0))
    bin_ms = int(float(cfg.get("time_bin_s", 10.0)) * 1000)
    min_occ = float(cfg.get("min_occupancy", 0.2))
    min_bins = int(cfg.get("min_bins", 3))
    neighbours = bool(cfg.get("neighbours", False))
    types = {str(v) for v in cfg.get("sensor_types", ["radar"]) or []}
    sensor_ids = {str(v) for v in cfg.get("sensor_ids", []) or []}
    rows = detections["has_position"].fillna(False).astype(bool)
    rows &= detections["n"].notna() & detections["e"].notna()
    if types:
        rows &= detections["sensor_type"].astype(str).isin(types)
    if sensor_ids:
        rows &= detections["sensor_id"].astype(str).isin(sensor_ids)
    frame = detections.loc[rows, ["split_group", "sensor_id", "ts_ms", "n", "e"]]
    for _, group in frame.groupby(["split_group", "sensor_id"], sort=False):
        ci = np.floor(group["n"].to_numpy(float) / cell).astype(np.int64)
        cj = np.floor(group["e"].to_numpy(float) / cell).astype(np.int64)
        tb = group["ts_ms"].to_numpy(np.int64) // bin_ms
        n_bins = len(np.unique(tb))
        if n_bins == 0:
            continue
        key = ci * 1_000_003 + cj
        occ = pd.DataFrame({"key": key, "tb": tb}).drop_duplicates()
        counts = occ.groupby("key").size()
        if neighbours:
            # Ocupación de la celda o de cualquiera de sus 8 vecinas (máximo).
            cells = pd.DataFrame({"ci": counts.index // 1_000_003, "cj": counts.index % 1_000_003})
            best = counts.copy()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    shifted = (cells["ci"] + di) * 1_000_003 + (cells["cj"] + dj)
                    vals = counts.reindex(shifted.to_numpy()).to_numpy()
                    best = np.maximum(best, np.nan_to_num(vals, nan=0.0))
            counts = pd.Series(np.asarray(best), index=counts.index)
        bins = pd.Series(key).map(counts).to_numpy(float)
        clutter = (bins >= min_bins) & (bins / n_bins >= min_occ)
        mask.loc[group.index[clutter]] = True
    return mask


# --------------------------------------------------------------------------
# Corrección por sensor
# --------------------------------------------------------------------------


def _corrections_for(calib_cfg: Mapping[str, Any], split_group: str) -> Mapping[str, Mapping[str, float]]:
    by_group = _subcfg(calib_cfg, "split_group_corrections")
    if split_group in by_group:
        return by_group[split_group] or {}
    return _subcfg(calib_cfg, "corrections")


def apply_corrections(detections: pd.DataFrame, calib_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Aplica rotación/rango/traslación/altura por `sensor_id` a filas con posición."""
    if detections.empty:
        return detections
    components = {str(v) for v in calib_cfg.get("apply", ["horizontal", "vertical"]) or []}
    output = detections.copy()
    for split_group, group in output.groupby("split_group", sort=False):
        table = _corrections_for(calib_cfg, str(split_group))
        if not table:
            continue
        for sensor_id, params in table.items():
            rows = group.index[
                (group["sensor_id"].astype(str) == str(sensor_id)).to_numpy()
                & group["has_position"].fillna(False).astype(bool).to_numpy()
            ]
            if len(rows) == 0 or not params:
                continue
            sub = output.loc[rows]
            n = sub["n"].to_numpy(float)
            e = sub["e"].to_numpy(float)
            if "horizontal" in components:
                sn = np.nanmedian(sub["sensor_n"].to_numpy(float)) if sub["sensor_n"].notna().any() else 0.0
                se = np.nanmedian(sub["sensor_e"].to_numpy(float)) if sub["sensor_e"].notna().any() else 0.0
                rng = np.hypot(n - sn, e - se)
                az = np.arctan2(e - se, n - sn)
                az = az + np.radians(float(params.get("az_deg", 0.0) or 0.0))
                rng = np.maximum(rng + float(params.get("range_m", 0.0) or 0.0), 0.0)
                n = sn + rng * np.cos(az) + float(params.get("dn_m", 0.0) or 0.0)
                e = se + rng * np.sin(az) + float(params.get("de_m", 0.0) or 0.0)
                output.loc[rows, "n"] = n
                output.loc[rows, "e"] = e
            if "vertical" in components:
                du = float(params.get("u_offset_m", 0.0) or 0.0)
                ref = params.get("sensor_alt_ref_m")
                shift = np.full(len(rows), du)
                if ref is not None:
                    salt = sub["sensor_alt_m"].to_numpy(float)
                    shift = shift + np.where(np.isfinite(salt), float(ref) - salt, 0.0)
                output.loc[rows, "u"] = sub["u"].to_numpy(float) + shift
            if "sigma" in components:
                scale = float(calib_cfg.get("sigma_scale", 1.0))
                if params.get("sigma_h_m") is not None:
                    output.loc[rows, "sigma_n"] = scale * float(params["sigma_h_m"])
                    output.loc[rows, "sigma_e"] = scale * float(params["sigma_h_m"])
                if params.get("sigma_u_m") is not None:
                    output.loc[rows, "sigma_u"] = scale * float(params["sigma_u_m"])
    return output


def apply_radar_calibration_pre(detections: pd.DataFrame, tracker_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Paso previo al prefiltro: descarta clutter estático (necesita todas las clases)."""
    calib = _subcfg(tracker_cfg, "radar_calibration")
    if not bool(calib.get("enabled", False)):
        return detections
    mask = clutter_mask(detections, calib)
    return detections[~mask] if mask.any() else detections


def apply_radar_calibration_post(detections: pd.DataFrame, tracker_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Paso tras prefiltro y latencia: corrige posiciones por sensor."""
    calib = dict(_subcfg(tracker_cfg, "radar_calibration"))
    if not bool(calib.get("enabled", False)):
        return detections
    calib["_root"] = tracker_cfg.get("_root")
    return apply_corrections(detections, resolve_corrections(calib))


@lru_cache(maxsize=8)
def _load_corrections_file(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def resolve_corrections(calib_cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Fusiona `corrections_file` (YAML con `corrections`/`split_group_corrections`).

    Lo escrito directamente en la configuración tiene prioridad sobre el fichero.
    """
    path = calib_cfg.get("corrections_file")
    if not path:
        return calib_cfg
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(str(calib_cfg.get("_root") or ROOT)) / resolved
    loaded = _load_corrections_file(str(resolved))
    merged = dict(calib_cfg)
    for key in ("corrections", "split_group_corrections"):
        merged[key] = {**(loaded.get(key) or {}), **(calib_cfg.get(key) or {})}
    return merged


# --------------------------------------------------------------------------
# Ajuste con GT (solo `test`)
# --------------------------------------------------------------------------


def _gt_tracks(gt: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for (group, _key), frame in gt.groupby(["split_group", "drone_key"]):
        frame = frame.sort_values("ts_ms").drop_duplicates("ts_ms")
        out.setdefault(str(group), []).append(
            (frame["ts_ms"].to_numpy(np.int64), frame[["n", "e", "u"]].to_numpy(float))
        )
    return out


def _nearest_gt(tracks, ts: np.ndarray, ne: np.ndarray, max_gap_ms: int = 2000):
    best_d = np.full(len(ts), np.inf)
    best = np.full((len(ts), 3), np.nan)
    for t, xyz in tracks:
        idx = np.searchsorted(t, ts)
        lo = np.clip(idx - 1, 0, len(t) - 1)
        hi = np.clip(idx, 0, len(t) - 1)
        ok = (idx > 0) & (idx < len(t)) & ((t[hi] - t[lo]) <= max_gap_ms)
        ok |= t[hi] == ts
        pos = np.column_stack([np.interp(ts, t, xyz[:, k]) for k in range(3)])
        d = np.hypot(pos[:, 0] - ne[:, 0], pos[:, 1] - ne[:, 1])
        d = np.where(ok, d, np.inf)
        better = d < best_d
        best_d[better] = d[better]
        best[better] = pos[better]
    return best_d, best


def matched_pairs(detections: pd.DataFrame, gt: pd.DataFrame, gate_m: float) -> pd.DataFrame:
    """Pares detección–GT más cercano (horizontal) a <= `gate_m`, con residuos polares."""
    tracks = _gt_tracks(gt)
    parts = []
    for split_group, group in detections.groupby("split_group", sort=False):
        if str(split_group) not in tracks:
            continue
        ne = group[["n", "e"]].to_numpy(float)
        dist, pos = _nearest_gt(tracks[str(split_group)], group["ts_ms"].to_numpy(np.int64), ne)
        keep = dist <= gate_m
        if not keep.any():
            continue
        sub = group.loc[keep, ["split_group", "sensor_id", "n", "e", "u", "sensor_n", "sensor_e", "sensor_alt_m"]].copy()
        sub["gt_n"], sub["gt_e"], sub["gt_u"] = pos[keep, 0], pos[keep, 1], pos[keep, 2]
        sub["dist"] = dist[keep]
        parts.append(sub)
    if not parts:
        return pd.DataFrame()
    pairs = pd.concat(parts)
    pivot = pairs.groupby(["split_group", "sensor_id"])[["sensor_n", "sensor_e"]].transform("median")
    dn_det, de_det = pairs["n"] - pivot["sensor_n"], pairs["e"] - pivot["sensor_e"]
    dn_gt, de_gt = pairs["gt_n"] - pivot["sensor_n"], pairs["gt_e"] - pivot["sensor_e"]
    pairs["range_det"] = np.hypot(dn_det, de_det)
    pairs["range_gt"] = np.hypot(dn_gt, de_gt)
    daz = np.degrees(np.arctan2(de_gt, dn_gt) - np.arctan2(de_det, dn_det))
    pairs["daz_deg"] = (daz + 180.0) % 360.0 - 180.0  # corrección a sumar al azimut
    pairs["drange_m"] = pairs["range_gt"] - pairs["range_det"]  # corrección a sumar al rango
    pairs["du_m"] = pairs["gt_u"] - pairs["u"]  # corrección a sumar a u
    # Altitud del sensor implícita: GT u - altura de la detección sobre el sensor.
    pairs["sensor_alt_implied"] = pairs["gt_u"] - (pairs["u"] - pairs["sensor_alt_m"])
    return pairs


def fit_corrections(
    detections: pd.DataFrame,
    gt: pd.DataFrame,
    *,
    gate_m: float = 100.0,
    refine_gate_m: float = 60.0,
    min_pairs: int = 50,
    min_range_m: float = 150.0,
    components: tuple[str, ...] = ("az", "range", "vertical"),
    sigma_floor_m: float = 5.0,
) -> dict[str, dict[str, float]]:
    """Ajusta correcciones por `sensor_id` con medianas robustas (dos pasadas).

    `detections` ya debe tener la latencia corregida. Primera pasada con
    `gate_m`; se aplica y se vuelve a emparejar con `refine_gate_m` para no
    arrastrar emparejamientos casuales.
    """
    result: dict[str, dict[str, float]] = {}
    pairs = matched_pairs(detections, gt, gate_m)
    if pairs.empty:
        return result
    first: dict[str, dict[str, float]] = {}
    for sensor_id, sub in pairs.groupby("sensor_id"):
        far = sub[sub["range_gt"] >= min_range_m]
        if len(far) >= min_pairs:
            first[str(sensor_id)] = {
                "az_deg": float(np.median(far["daz_deg"])) if "az" in components else 0.0,
                "range_m": float(np.median(far["drange_m"])) if "range" in components else 0.0,
            }
    corrected = apply_corrections(detections, {"corrections": first, "apply": ["horizontal"]})
    pairs = matched_pairs(corrected, gt, refine_gate_m)
    if pairs.empty:
        return result
    for sensor_id, sub in pairs.groupby("sensor_id"):
        far = sub[sub["range_gt"] >= min_range_m]
        if len(sub) < min_pairs:
            continue
        base = first.get(str(sensor_id), {"az_deg": 0.0, "range_m": 0.0})
        params: dict[str, float] = {"n_pairs": int(len(sub))}
        if len(far) >= min_pairs:
            if "az" in components:
                params["az_deg"] = round(base["az_deg"] + float(np.median(far["daz_deg"])), 3)
            if "range" in components:
                params["range_m"] = round(base["range_m"] + float(np.median(far["drange_m"])), 2)
        if "vertical" in components:
            implied = sub["sensor_alt_implied"].dropna()
            if len(implied) >= min_pairs:
                params["sensor_alt_ref_m"] = round(float(np.median(implied)), 2)
            else:
                params["u_offset_m"] = round(float(np.median(sub["du_m"])), 2)
        result[str(sensor_id)] = params
    if "sigma" in components and result:
        corrected = apply_corrections(detections, {"corrections": result, "apply": ["horizontal", "vertical"]})
        pairs = matched_pairs(corrected, gt, refine_gate_m)
        for sensor_id, sub in pairs.groupby("sensor_id"):
            if str(sensor_id) not in result or len(sub) < min_pairs:
                continue
            dn = (sub["n"] - sub["gt_n"]).to_numpy(float)
            de = (sub["e"] - sub["gt_e"]).to_numpy(float)
            du = (sub["u"] - sub["gt_u"]).to_numpy(float)
            mad = lambda v: 1.4826 * float(np.median(np.abs(v - np.median(v))))  # noqa: E731
            sigma_h = float(np.sqrt(0.5 * (mad(dn) ** 2 + mad(de) ** 2)))
            du = du[np.isfinite(du)]
            result[str(sensor_id)]["sigma_h_m"] = round(max(sigma_h, sigma_floor_m), 2)
            if len(du) >= min_pairs:
                result[str(sensor_id)]["sigma_u_m"] = round(max(mad(du), sigma_floor_m), 2)
    return result
