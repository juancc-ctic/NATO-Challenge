"""Evaluación de tracks contra ground truth.

Flujo: evaluación, después del tracker. Calcula GOSPA, RMSE, recall, tracks
falsos e ID switches por iteración; no interviene en predicción, gating,
asociación, actualización ni ciclo de vida.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _subcfg(cfg: Any, key: str) -> Mapping[str, Any]:
    if hasattr(cfg, "data"):
        return cfg.data.get(key, {}) or {}
    if isinstance(cfg, Mapping):
        value = cfg.get(key, {})
        return value if isinstance(value, Mapping) else {}
    return {}


def _positions(frame: pd.DataFrame) -> np.ndarray:
    """[evaluación] Extrae posiciones `n,e,u` como matriz.

    Pertenece a evaluación: prepara datos para las métricas.
    """
    values = frame[["n", "e", "u"]].to_numpy(dtype=float)
    return np.nan_to_num(values, nan=0.0)


GRID_STEP_MS = 100


def _match_positions(
    track_positions: np.ndarray,
    gt_positions: np.ndarray,
    c: float,
    p: float = 2.0,
) -> list[tuple[int, int, float]]:
    """[evaluación] Empareja tracks y GT con el coste GOSPA `min(d, c)^p`.

    Pertenece a evaluación: es la asociación interna de GOSPA. Un par a
    distancia >= c cuesta lo mismo que dejar ambos sin emparejar, así que no
    cuenta como emparejado.
    """
    if len(track_positions) == 0 or len(gt_positions) == 0:
        return []
    distances = np.linalg.norm(
        track_positions[:, None, :] - gt_positions[None, :, :],
        axis=2,
    )
    rows, cols = linear_sum_assignment(np.minimum(distances, c) ** p)
    return [
        (int(row), int(col), float(distances[row, col]))
        for row, col in zip(rows, cols)
        if distances[row, col] < c
    ]


def gospa(
    track_positions: np.ndarray,
    gt_positions: np.ndarray,
    c: float = 100.0,
    p: float = 2.0,
) -> tuple[float, list[tuple[int, int, float]]]:
    """[evaluación] Calcula GOSPA (alpha=2) y los pares emparejados.

    Pertenece a evaluación: es una métrica posterior al tracker.
    """
    matched = _match_positions(track_positions, gt_positions, c, p)
    localization = sum(distance**p for _, _, distance in matched)
    missed = len(gt_positions) - len(matched)
    false = len(track_positions) - len(matched)
    cardinality = (c**p / 2.0) * (missed + false)
    value = (localization + cardinality) ** (1.0 / p)
    return float(value), matched


def _build_ground_truth(
    ground_truth: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """[evaluación] Prepara el GT por dron para interpolar.

    Pertenece a evaluación: organiza la referencia.
    """
    tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for drone_key, group in ground_truth.groupby("drone_key"):
        ordered = group.sort_values("ts_ms")
        times = ordered["ts_ms"].to_numpy(dtype=np.int64)
        positions = _positions(ordered)
        tracks[str(drone_key)] = (times, positions)
    return tracks


def _interpolate_ground_truth(
    tracks: Mapping[str, tuple[np.ndarray, np.ndarray]],
    timestamp: int,
) -> tuple[list[str], np.ndarray]:
    """[evaluación] Interpola el GT a un timestamp.

    Pertenece a evaluación: interpola la referencia.
    """
    keys: list[str] = []
    positions: list[np.ndarray] = []
    for drone_key, (times, values) in tracks.items():
        if timestamp < int(times[0]) or timestamp > int(times[-1]):
            continue
        keys.append(drone_key)
        positions.append(
            np.asarray(
                [np.interp(timestamp, times, values[:, axis]) for axis in range(3)],
                dtype=float,
            )
        )
    if not positions:
        return [], np.empty((0, 3), dtype=float)
    return keys, np.vstack(positions)


def evaluation_grid(ground_truth: pd.DataFrame) -> np.ndarray:
    """[evaluación] Rejilla oficial: cada 100 ms del primer al último GT.

    Pertenece a evaluación: reproduce los timestamps de la plantilla Excel,
    que es donde se puntúa, haya o no tracks.
    """
    first = int(ground_truth["ts_ms"].min())
    last = int(ground_truth["ts_ms"].max())
    return np.arange(first, last + 1, GRID_STEP_MS, dtype=np.int64)


def _interpolate_on_grid(
    ground_truth: pd.DataFrame,
    grid: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """[evaluación] GT por dron en la rejilla: `(n_ts, n_drones, 3)`, NaN fuera de vida."""
    rows: list[np.ndarray] = []
    keys: list[str] = []
    for drone_key, group in ground_truth.groupby("drone_key", sort=True):
        ordered = group.sort_values("ts_ms")
        times = ordered["ts_ms"].to_numpy(dtype=np.int64)
        mask = (grid >= times[0]) & (grid <= times[-1])
        values = np.full((len(grid), 3), np.nan, dtype=float)
        positions = _positions(ordered)
        for axis in range(3):
            values[mask, axis] = np.interp(grid[mask], times, positions[:, axis])
        rows.append(values)
        keys.append(str(drone_key))
    if not rows:
        return np.empty((len(grid), 0, 3), dtype=float), []
    return np.stack(rows, axis=1), keys


def evaluate_group(
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    c: float,
    p: float,
    match_distance: float = 50.0,
) -> dict[str, Any]:
    """[evaluación] Métricas de una iteración sobre la rejilla oficial completa.

    Pertenece a evaluación. Cuenta todos los timestamps de la plantilla: los
    que no tienen tracks pagan sus GT perdidos y los que no tienen GT pagan sus
    tracks falsos. `gospa_empty` es la referencia de entregar el Excel vacío.
    """
    grid = evaluation_grid(ground_truth)
    gt_matrix, gt_keys = _interpolate_on_grid(ground_truth, grid)
    tracks = tracks[tracks["ts_ms"].isin(grid)]
    by_time = {
        int(timestamp): (_positions(frame), frame["track_id"].astype(str).tolist())
        for timestamp, frame in tracks.groupby("ts_ms", sort=False)
    }
    empty = (np.empty((0, 3), dtype=float), [])
    gospa_values = np.zeros(len(grid), dtype=float)
    empty_values = np.zeros(len(grid), dtype=float)
    squared: list[float] = []
    horizontal: list[float] = []
    vertical: list[float] = []
    matched_total = gt_total = track_total = 0
    no_track_ts = 0
    id_switches = 0
    last_track: dict[str, str] = {}
    half = c**p / 2.0
    for index, timestamp in enumerate(grid):
        gt_row = gt_matrix[index]
        valid = ~np.isnan(gt_row).any(axis=1)
        gt_positions = gt_row[valid]
        track_positions, track_ids = by_time.get(int(timestamp), empty)
        value, matched = gospa(track_positions, gt_positions, c, p)
        gospa_values[index] = value
        empty_values[index] = (half * len(gt_positions)) ** (1.0 / p)
        matched_total += len(matched)
        gt_total += len(gt_positions)
        track_total += len(track_positions)
        if len(track_positions) == 0 and len(gt_positions) > 0:
            no_track_ts += 1
        for row, col, distance in matched:
            squared.append(distance**2)
            horizontal.append(float(np.sum((track_positions[row, :2] - gt_positions[col, :2]) ** 2)))
            vertical.append(float((track_positions[row, 2] - gt_positions[col, 2]) ** 2))
        if len(track_positions) == 0:
            continue
        # ID switches: track más cercano por dron y cambio de identidad.
        keys = [key for key, ok in zip(gt_keys, valid) if ok]
        for gt_index, gt_key in enumerate(keys):
            distances = np.linalg.norm(track_positions - gt_positions[gt_index][None, :], axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] > match_distance:
                continue
            previous = last_track.get(gt_key)
            if previous is not None and previous != track_ids[nearest]:
                id_switches += 1
            last_track[gt_key] = track_ids[nearest]
    n_ts = len(grid)
    false_total = track_total - matched_total
    return {
        "gospa": float(gospa_values.mean()) if n_ts else float("nan"),
        "gospa_empty": float(empty_values.mean()) if n_ts else float("nan"),
        "rmse": float(np.sqrt(np.mean(squared))) if squared else float("nan"),
        "h_rmse": float(np.sqrt(np.mean(horizontal))) if horizontal else float("nan"),
        "v_rmse": float(np.sqrt(np.mean(vertical))) if vertical else float("nan"),
        "recall": float(matched_total / gt_total) if gt_total else 0.0,
        "false_track_ratio": float(false_total / track_total) if track_total else 0.0,
        "gt_per_ts": float(gt_total / n_ts) if n_ts else float("nan"),
        "tracks_per_ts": float(track_total / n_ts) if n_ts else float("nan"),
        "missed_per_ts": float((gt_total - matched_total) / n_ts) if n_ts else float("nan"),
        "false_per_ts": float(false_total / n_ts) if n_ts else float("nan"),
        "no_track_ts_ratio": float(no_track_ts / n_ts) if n_ts else float("nan"),
        "id_switches": int(id_switches),
        "n_timestamps": int(n_ts),
    }


def evaluate(
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: Any = None,
) -> dict[str, Any]:
    """[evaluación] Calcula las métricas por iteración con GT.

    Pertenece a evaluación: compara tracks contra ground truth. Toda iteración
    con GT se evalúa, aunque no tenga tracks.
    """
    evaluation_cfg = _subcfg(cfg, "evaluation")
    c = float(evaluation_cfg.get("gospa_c_m", 100.0))
    p = float(evaluation_cfg.get("gospa_p", 2.0))
    match_distance = float(evaluation_cfg.get("match_distance_m", 50.0))
    groups: list[dict[str, Any]] = []
    for split_group, gt_group in ground_truth.groupby("split_group", sort=True):
        track_group = tracks[tracks["split_group"] == split_group]
        row = {"split_group": str(split_group)}
        row.update(evaluate_group(track_group, gt_group, c, p, match_distance))
        groups.append(row)
    if not groups:
        return {
            "gospa": float("nan"),
            "gospa_empty": float("nan"),
            "rmse": float("nan"),
            "recall": 0.0,
            "false_track_ratio": 0.0,
            "id_switches": 0,
            "n_groups": 0,
            "groups": [],
        }
    frame = pd.DataFrame(groups)
    return {
        "gospa": float(frame["gospa"].mean()),
        "gospa_empty": float(frame["gospa_empty"].mean()),
        "rmse": float(frame["rmse"].mean()),
        "recall": float(frame["recall"].mean()),
        "false_track_ratio": float(frame["false_track_ratio"].mean()),
        "false_per_ts": float(frame["false_per_ts"].mean()),
        "id_switches": int(frame["id_switches"].sum()),
        "n_groups": int(len(frame)),
        "groups": groups,
    }


def run_evaluation(
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: Any,
) -> dict[str, Any]:
    """[evaluación] Calcula y escribe `reports/tracking_metrics.csv`.

    Pertenece a evaluación: es el cierre del pipeline.
    """
    result = evaluate(tracks, ground_truth, cfg)
    reports = cfg.reports if hasattr(cfg, "reports") else None
    if reports is not None:
        pd.DataFrame(result["groups"]).to_csv(
            reports / "tracking_metrics.csv", index=False
        )
    return result
