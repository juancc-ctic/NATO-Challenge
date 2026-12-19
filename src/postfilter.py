"""Postfiltro de tracks.

Flujo: postfiltro, después del remuestreo. Ofrece relleno de huecos, suavizado,
descarte de tracks físicamente imposibles y unión de fragmentos secuenciales; no
es gating, asociación ni actualización, y delega en un método concreto
seleccionado por configuración.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from src.schema import TRACK_COLUMNS
from src.track_classifier import extract_track_features, load_model, predict_proba


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def postprocess_tracks(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any] | None,
    grid_ms: int,
) -> pd.DataFrame:
    """[postfiltro] Aplica los pasos de postfiltro en orden.

    `postfilter.methods` es una lista; se ejecutan en secuencia sobre el mismo
    DataFrame. Si no existe, se acepta el antiguo `postfilter.method` de un solo
    paso por compatibilidad.
    """
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    methods = postfilter_cfg.get("methods")
    if methods is None:
        legacy = str(postfilter_cfg.get("method", "none"))
        methods = [] if legacy in ("", "none", "None") else [legacy]
    if isinstance(methods, str):
        methods = [methods]
    output = tracks
    for method in methods:
        method = str(method)
        if method in ("", "none", "None"):
            continue
        if method == "fill_gaps":
            output = _fill_gaps(output, tracker_cfg, grid_ms)
        elif method == "moving_average":
            output = _moving_average(output, tracker_cfg)
        elif method == "plausibility":
            output = _plausibility(output, tracker_cfg, grid_ms)
        elif method == "tube_merge":
            output = _tube_merge(output, tracker_cfg)
        elif method == "shape_merge":
            output = _shape_merge(output, tracker_cfg)
        elif method == "small_track_prune":
            output = _small_track_prune(output, tracker_cfg)
        elif method == "stitch_fragments":
            output = _stitch_fragments(output, tracker_cfg)
        elif method == "altitude":
            output = _altitude_filter(output, tracker_cfg)
        elif method == "rescue_short":
            output = _rescue_short(output, tracker_cfg)
        elif method == "stitch_global":
            output = _stitch_global(output, tracker_cfg)
        elif method == "top_k":
            output = _top_k(output, tracker_cfg)
        elif method == "track_classifier":
            output = _track_classifier(output, tracker_cfg)
        else:
            raise ValueError(f"Método de postfiltro no soportado: {method}")
    return output


def _fill_gaps(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
    grid_ms: int,
) -> pd.DataFrame:
    """[postfiltro] Rellena huecos por interpolación lineal.

    Pertenece a postfiltro: interpola observaciones ausentes dentro de un
    track.
    """
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    max_gap_ms = int(postfilter_cfg.get("max_gap_ms", 1000))
    limit = max(1, max_gap_ms // max(grid_ms, 1))
    output: list[pd.DataFrame] = []
    for _, track in tracks.groupby(["split_group", "track_id"], sort=False):
        ordered = track.sort_values("ts_ms").drop_duplicates("ts_ms", keep="first")
        ordered = ordered.set_index("ts_ms")
        start = int(ordered.index.min())
        end = int(ordered.index.max())
        # Reindexa a la rejilla y rellena solo huecos internos.
        index = np.arange(start, end + 1, grid_ms, dtype=np.int64)
        filled = ordered.reindex(index)
        for column in ("n", "e", "u"):
            filled[column] = filled[column].interpolate(
                method="linear", limit=limit, limit_area="inside"
            )
        # Covarianza y metadatos se arrastran; no se inventan.
        for column in ("C_nn", "C_ne", "C_nu", "C_ee", "C_eu", "C_uu"):
            filled[column] = filled[column].ffill()
        for column in (
            "split_group",
            "track_id",
            "status",
            "hits",
            "misses",
            "age",
            "last_update_ms",
            "sensor_class_hint",
            "sensor_serial_hint",
            "classification",
            "classification_confidence",
            "identity",
        ):
            filled[column] = filled[column].ffill()
        filled = filled.dropna(subset=["n", "e"])
        filled = filled.reset_index().rename(columns={"index": "ts_ms"})
        output.append(filled)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _moving_average(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Suaviza posiciones con media móvil centrada.

    Pertenece a postfiltro: es una mejora opcional del track final.
    """
    window = int(_subcfg(tracker_cfg, "postfilter").get("smooth_window", 5))
    if window <= 1:
        return tracks
    if window % 2 == 0:
        window += 1
    # Media móvil centrada por track, sin mezclar tracks distintos.
    output = tracks.copy()
    for column in ("n", "e", "u"):
        output[column] = (
            output.groupby(["split_group", "track_id"], sort=False)[column]
            .transform(
                lambda values: values.rolling(
                    window=window, center=True, min_periods=1
                ).mean()
            )
        )
    return output[TRACK_COLUMNS]


def _plausibility(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
    grid_ms: int,
) -> pd.DataFrame:
    """[postfiltro] Descarta tracks con velocidad imposible.

    Pertenece a postfiltro: es una comprobación opcional de plausibilidad
    física.
    """
    max_speed_mps = float(
        _subcfg(tracker_cfg, "postfilter").get("max_speed_mps", 90.0)
    )
    step_s = max(grid_ms, 1) / 1000.0
    keep: list[pd.DataFrame] = []
    for _, track in tracks.groupby(["split_group", "track_id"], sort=False):
        ordered = track.sort_values("ts_ms")
        positions = ordered[["n", "e", "u"]].to_numpy(dtype=float)
        if len(positions) < 2:
            keep.append(ordered)
            continue
        # Velocidad entre muestras consecutivas de la rejilla.
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        speeds = steps / step_s
        finite = np.isfinite(speeds)
        # Si algún salto válido supera v_max, se descarta el track completo.
        if not finite.any() or float(np.max(speeds[finite])) <= max_speed_mps:
            keep.append(ordered)
    if not keep:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(keep, ignore_index=True)[TRACK_COLUMNS]


def _tube_merge(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Fusiona tracks que caen dentro del tubo de otro track.

    Aproxima el tubo por la unión de esferas de radio `radius_m` centradas en
    los puntos de la rejilla. Dos tracks se consideran el mismo si, en su
    intervalo temporal común, una fracción `min_overlap_ratio` del track corto
    queda dentro del tubo del otro. Se conserva un único representante por
    grupo de duplicados.
    """
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    merge_cfg = postfilter_cfg.get("tube_merge", {}) or {}
    radius_m = float(merge_cfg.get("radius_m", 25.0))
    min_ratio = float(merge_cfg.get("min_overlap_ratio", 0.8))
    min_overlap_s = float(merge_cfg.get("min_time_overlap_s", 2.0))
    min_points = int(merge_cfg.get("min_points", 5))
    keep_priority = str(merge_cfg.get("keep", "longest"))
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        ids = sorted(group["track_id"].astype(str).unique())
        stats: dict[str, dict[str, Any]] = {}
        for track_id in ids:
            track = group[group["track_id"].astype(str) == track_id].sort_values("ts_ms")
            times = track["ts_ms"].to_numpy(dtype=np.int64)
            positions = track[["n", "e", "u"]].to_numpy(dtype=float)
            finite = np.isfinite(positions).all(axis=1)
            times = times[finite]
            positions = positions[finite]
            if len(times) == 0:
                continue
            sigma = np.sqrt(
                np.clip(
                    track["C_nn"].to_numpy(dtype=float)
                    + track["C_ee"].to_numpy(dtype=float),
                    0.0,
                    None,
                )
            )
            sigma = sigma[finite]
            sigma = sigma[np.isfinite(sigma)]
            stats[track_id] = {
                "times": times,
                "positions": positions,
                "t0": int(times.min()),
                "t1": int(times.max()),
                "duration": (int(times.max()) - int(times.min())) / 1000.0,
                "hits": int(track["hits"].max()) if "hits" in track else len(track),
                "sigma": float(np.median(sigma)) if len(sigma) else float("inf"),
            }
        ids = [track_id for track_id in ids if track_id in stats and len(stats[track_id]["times"]) >= min_points]
        parent = {track_id: track_id for track_id in ids}

        def find(track_id: str) -> str:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        for index, left in enumerate(ids):
            left_stats = stats[left]
            for right in ids[index + 1:]:
                right_stats = stats[right]
                start = max(left_stats["t0"], right_stats["t0"])
                end = min(left_stats["t1"], right_stats["t1"])
                if (end - start) < min_overlap_s * 1000.0:
                    continue
                left_mask = (left_stats["times"] >= start) & (left_stats["times"] <= end)
                right_mask = (right_stats["times"] >= start) & (right_stats["times"] <= end)
                left_points = left_stats["positions"][left_mask]
                right_points = right_stats["positions"][right_mask]
                if len(left_points) < min_points or len(right_points) < min_points:
                    continue
                if len(left_points) <= len(right_points):
                    distances, _ = cKDTree(right_points).query(left_points)
                else:
                    distances, _ = cKDTree(left_points).query(right_points)
                if float(np.mean(distances <= radius_m)) >= min_ratio:
                    union(left, right)

        clusters: dict[str, list[str]] = {}
        for track_id in ids:
            clusters.setdefault(find(track_id), []).append(track_id)
        keep_ids: set[str] = {track_id for track_id in ids if track_id not in stats}
        for members in clusters.values():
            if len(members) == 1:
                keep_ids.add(members[0])
                continue
            if keep_priority == "hits":
                best = max(members, key=lambda t: (stats[t]["hits"], stats[t]["duration"]))
            elif keep_priority == "lower_sigma":
                best = min(members, key=lambda t: (stats[t]["sigma"], -stats[t]["duration"]))
            else:
                best = max(members, key=lambda t: (stats[t]["duration"], stats[t]["hits"]))
            keep_ids.add(best)
        output.append(group[group["track_id"].astype(str).isin(keep_ids)])
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _resample_positions(
    times: np.ndarray,
    positions: np.ndarray,
    n_points: int,
) -> np.ndarray:
    """[postfiltro] Remuestrea un tramo a `n_points` posiciones equiespaciadas."""
    order = np.argsort(times)
    times = times[order]
    positions = positions[order]
    grid = np.linspace(float(times[0]), float(times[-1]), n_points)
    return np.stack(
        [np.interp(grid, times, positions[:, axis]) for axis in range(3)],
        axis=1,
    )


def _procrustes_rms(left: np.ndarray, right: np.ndarray) -> float:
    """[postfiltro] RMS tras alinear traslación, rotación y escala (Procrustes)."""
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    covariance = left_centered.T @ right_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        vt[-1, :] *= -1.0
        rotation = u @ vt
    denominator = float(np.sum(left_centered**2))
    scale = (
        float(np.sum(right_centered * (left_centered @ rotation.T))) / denominator
        if denominator > 0.0
        else 1.0
    )
    aligned = scale * (left_centered @ rotation.T)
    residual = aligned - right_centered
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def _dtw_cost(left: np.ndarray, right: np.ndarray, band: int) -> float:
    """[postfiltro] DTW con banda de Sakoe-Chiba, coste medio por paso."""
    n_left, n_right = len(left), len(right)
    infinity = 1.0e18
    cost = np.full((n_left + 1, n_right + 1), infinity)
    cost[0, 0] = 0.0
    band = max(1, int(band))
    for i in range(1, n_left + 1):
        start = max(1, i - band)
        end = min(n_right, i + band)
        for j in range(start, end + 1):
            distance = float(np.linalg.norm(left[i - 1] - right[j - 1]))
            cost[i, j] = distance + min(
                cost[i - 1, j],
                cost[i, j - 1],
                cost[i - 1, j - 1],
            )
    return float(cost[n_left, n_right] / max(n_left, n_right))


def _gft_descriptor(positions: np.ndarray, neighbors: int = 6) -> np.ndarray | None:
    """[postfiltro] Firma espectral del grafo kNN de un tramo 3D."""
    n_points = len(positions)
    if n_points < 4:
        return None
    centered = positions - positions.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if scale <= 0.0:
        return None
    centered = centered / scale
    distances = np.linalg.norm(centered[:, None, :] - centered[None, :, :], axis=2)
    weights = np.zeros((n_points, n_points))
    k = min(max(1, int(neighbors)), n_points - 1)
    for index in range(n_points):
        nearest = np.argsort(distances[index])[1 : k + 1]
        sigma = float(np.median(distances[index, nearest])) + 1.0e-9
        for other in nearest:
            weight = float(np.exp(-(distances[index, other] ** 2) / (2.0 * sigma**2)))
            weights[index, other] = max(weights[index, other], weight)
            weights[other, index] = weights[index, other]
    degree = weights.sum(axis=1)
    inverse = 1.0 / np.sqrt(np.maximum(degree, 1.0e-12))
    laplacian = np.eye(n_points) - np.diag(inverse) @ weights @ np.diag(inverse)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    features = list(eigenvalues[: min(8, n_points)])
    for axis in range(3):
        coefficients = eigenvectors.T @ centered[:, axis]
        features.extend(np.abs(coefficients[: min(8, n_points)]))
    descriptor = np.asarray(features, dtype=float)
    norm = float(np.linalg.norm(descriptor))
    return descriptor / norm if norm > 0.0 else None


def _shape_merge(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Fusiona tracks solapados con la misma firma de forma.

    Para cada par con solape temporal suficiente, remuestrea el tramo común,
    lo alinea con Procrustes (traslación, rotación y escala), calcula DTW con
    banda y compara la firma GFT del grafo kNN. Solo fusiona si las tres
    distancias quedan por debajo de sus umbrales. Es conservador: nunca sustituye
    a `tube_merge`, lo complementa para duplicados no co-locados.
    """
    shape_cfg = _subcfg(tracker_cfg, "postfilter").get("shape_merge", {}) or {}
    min_overlap_s = float(shape_cfg.get("min_time_overlap_s", 2.0))
    min_points = int(shape_cfg.get("min_points", 8))
    n_points = int(shape_cfg.get("resample_points", 24))
    max_distance_m = float(shape_cfg.get("max_distance_m", 200.0))
    max_rms_m = float(shape_cfg.get("procrustes_max_rms_m", 25.0))
    max_dtw_m = float(shape_cfg.get("dtw_max_cost_m", 30.0))
    max_gft = float(shape_cfg.get("gft_max_distance", 0.35))
    dtw_band = int(shape_cfg.get("dtw_band", 6))
    neighbors = int(shape_cfg.get("gft_neighbors", 6))
    keep_priority = str(shape_cfg.get("keep", "longest"))
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        ids = sorted(group["track_id"].astype(str).unique())
        stats: dict[str, dict[str, Any]] = {}
        for track_id in ids:
            track = group[group["track_id"].astype(str) == track_id].sort_values("ts_ms")
            times = track["ts_ms"].to_numpy(dtype=np.int64)
            positions = track[["n", "e", "u"]].to_numpy(dtype=float)
            finite = np.isfinite(positions).all(axis=1)
            times = times[finite]
            positions = positions[finite]
            if len(times) < min_points:
                continue
            stats[track_id] = {
                "times": times,
                "positions": positions,
                "t0": int(times.min()),
                "t1": int(times.max()),
                "duration": (int(times.max()) - int(times.min())) / 1000.0,
                "hits": int(track["hits"].max()) if "hits" in track else len(track),
            }
        valid_ids = [track_id for track_id in ids if track_id in stats]
        parent = {track_id: track_id for track_id in valid_ids}

        def find(track_id: str) -> str:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        for index, left in enumerate(valid_ids):
            left_stats = stats[left]
            for right in valid_ids[index + 1 :]:
                right_stats = stats[right]
                start = max(left_stats["t0"], right_stats["t0"])
                end = min(left_stats["t1"], right_stats["t1"])
                if (end - start) < min_overlap_s * 1000.0:
                    continue
                left_mask = (left_stats["times"] >= start) & (left_stats["times"] <= end)
                right_mask = (right_stats["times"] >= start) & (right_stats["times"] <= end)
                left_points = left_stats["positions"][left_mask]
                right_points = right_stats["positions"][right_mask]
                if len(left_points) < min_points or len(right_points) < min_points:
                    continue
                left_resampled = _resample_positions(
                    left_stats["times"][left_mask], left_points, n_points
                )
                right_resampled = _resample_positions(
                    right_stats["times"][right_mask], right_points, n_points
                )
                mean_distance = float(
                    np.mean(np.linalg.norm(left_resampled - right_resampled, axis=1))
                )
                if mean_distance > max_distance_m:
                    continue
                procrustes = _procrustes_rms(left_resampled, right_resampled)
                if procrustes > max_rms_m:
                    continue
                left_centered = left_resampled - left_resampled.mean(axis=0)
                right_centered = right_resampled - right_resampled.mean(axis=0)
                covariance = left_centered.T @ right_centered
                u, _, vt = np.linalg.svd(covariance)
                rotation = u @ vt
                if np.linalg.det(rotation) < 0.0:
                    vt[-1, :] *= -1.0
                    rotation = u @ vt
                aligned = left_centered @ rotation.T
                dtw = _dtw_cost(aligned, right_centered, dtw_band)
                if dtw > max_dtw_m:
                    continue
                left_gft = _gft_descriptor(left_resampled, neighbors)
                right_gft = _gft_descriptor(right_resampled, neighbors)
                if left_gft is None or right_gft is None:
                    continue
                gft_distance = float(np.linalg.norm(left_gft - right_gft))
                if gft_distance > max_gft:
                    continue
                union(left, right)
        clusters: dict[str, list[str]] = {}
        for track_id in valid_ids:
            clusters.setdefault(find(track_id), []).append(track_id)
        keep_ids: set[str] = {track_id for track_id in ids if track_id not in stats}
        for members in clusters.values():
            if len(members) == 1:
                keep_ids.add(members[0])
                continue
            if keep_priority == "hits":
                best = max(members, key=lambda t: (stats[t]["hits"], stats[t]["duration"]))
            else:
                best = max(members, key=lambda t: (stats[t]["duration"], stats[t]["hits"]))
            keep_ids.add(best)
        output.append(group[group["track_id"].astype(str).isin(keep_ids)])
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _small_track_prune(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Descarta tracks cortos y aislados.

    Un track es corto si la longitud total de su contorno 3D es menor que
    `min_contour_m`. Solo se descarta si no hay ningún track grande
    (`contour >= neighbor_min_contour_m`) del mismo `split_group` con algún punto
    dentro de `neighbor_radius_m`. Así se limpian fragmentos sueltos sin borrar
    fragmentos cortos que acompañan a un track real.
    """
    prune_cfg = _subcfg(tracker_cfg, "postfilter").get("small_track_prune", {}) or {}
    min_contour = prune_cfg.get("min_contour_m")
    if min_contour is None:
        return tracks
    min_contour = float(min_contour)
    neighbor_min = float(prune_cfg.get("neighbor_min_contour_m", 0.0))
    radius = float(prune_cfg.get("neighbor_radius_m", 0.0))
    min_points = int(prune_cfg.get("min_points", 2))
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        stats: dict[str, dict[str, Any]] = {}
        for track_id, track in group.groupby("track_id", sort=False):
            ordered = track.sort_values("ts_ms")
            positions = ordered[["n", "e", "u"]].to_numpy(dtype=float)
            positions = positions[np.isfinite(positions).all(axis=1)]
            if len(positions) < min_points:
                stats[str(track_id)] = {"positions": positions, "contour": 0.0}
                continue
            steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            contour = float(np.sum(steps))
            stats[str(track_id)] = {"positions": positions, "contour": contour}
        big_ids = [
            track_id
            for track_id, item in stats.items()
            if item["contour"] >= neighbor_min and len(item["positions"]) > 0
        ]
        big_trees = {
            track_id: cKDTree(stats[track_id]["positions"])
            for track_id in big_ids
        }
        keep_ids: set[str] = set()
        for track_id, item in stats.items():
            if item["contour"] >= min_contour:
                keep_ids.add(track_id)
                continue
            if not big_ids or radius <= 0.0 or len(item["positions"]) == 0:
                continue
            near = False
            for big_id in big_ids:
                if big_id == track_id:
                    continue
                distances, _ = big_trees[big_id].query(item["positions"])
                if float(np.min(distances)) <= radius:
                    near = True
                    break
            if near:
                keep_ids.add(track_id)
        output.append(group[group["track_id"].astype(str).isin(keep_ids)])
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _last_hint(track: pd.DataFrame, column: str) -> str | None:
    """[postfiltro] Última pista no vacía de un track, si existe."""
    if column not in track:
        return None
    values = track[column].dropna().astype(str)
    values = values[values.str.strip().ne("")]
    values = values[~values.str.lower().isin({"none", "nan", "unknown"})]
    return values.iloc[-1] if len(values) else None


def _stitch_fragments(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Reetiqueta fragmentos secuenciales del mismo objeto.

    Si un track termina y otro empieza después, con un hueco y un salto
    compatibles y la misma clase/serial, se consideran fragmentos del mismo
    objeto. Se conserva el `track_id` del fragmento más antiguo y se reetiquetan
    los demás; no se inventan posiciones ni se interpolan huecos.
    """
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    stitch_cfg = postfilter_cfg.get("stitch_fragments", {}) or {}
    max_gap_s = float(stitch_cfg.get("max_gap_s", 60.0))
    max_jump_m = float(stitch_cfg.get("max_jump_m", 500.0))
    max_mean_speed_mps = float(stitch_cfg.get("max_mean_speed_mps", 30.0))
    min_points = int(stitch_cfg.get("min_points", 2))
    use_velocity = bool(stitch_cfg.get("use_velocity_prediction", True))
    require_class = bool(stitch_cfg.get("require_same_class", True))
    require_serial = bool(stitch_cfg.get("require_same_serial", False))
    keep_priority = str(stitch_cfg.get("keep", "earliest"))
    one_to_one = bool(stitch_cfg.get("one_to_one", True))
    ambiguity_ratio = float(stitch_cfg.get("ambiguity_ratio", 0.7))
    max_heading_diff_deg = float(stitch_cfg.get("max_heading_diff_deg", 60.0))
    max_speed_diff_mps = float(stitch_cfg.get("max_speed_diff_mps", 10.0))
    min_velocity_speed_mps = float(stitch_cfg.get("min_velocity_speed_mps", 1.0))
    max_predicted_jump_m = float(stitch_cfg.get("max_predicted_jump_m", 0.0))

    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        ids = sorted(group["track_id"].astype(str).unique())
        stats: dict[str, dict[str, Any]] = {}
        for track_id in ids:
            track = group[group["track_id"].astype(str) == track_id].sort_values("ts_ms")
            times = track["ts_ms"].to_numpy(dtype=np.int64)
            positions = track[["n", "e", "u"]].to_numpy(dtype=float)
            finite = np.isfinite(positions).all(axis=1)
            times = times[finite]
            positions = positions[finite]
            if len(times) < min_points:
                continue
            stats[track_id] = {
                "times": times,
                "positions": positions,
                "t0": int(times.min()),
                "t1": int(times.max()),
                "duration": (int(times.max()) - int(times.min())) / 1000.0,
                "hits": int(track["hits"].max()) if "hits" in track else len(track),
                "class_hint": _last_hint(track, "sensor_class_hint"),
                "serial_hint": _last_hint(track, "sensor_serial_hint"),
            }

        valid_ids = [track_id for track_id in ids if track_id in stats]
        parent = {track_id: track_id for track_id in valid_ids}

        def find(track_id: str) -> str:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        def velocity(track_stats: dict[str, Any], at_start: bool) -> np.ndarray | None:
            times = track_stats["times"]
            positions = track_stats["positions"]
            if len(times) < 2:
                return None
            if at_start:
                dt = (times[1] - times[0]) / 1000.0
                if dt <= 0:
                    return None
                return (positions[1] - positions[0]) / dt
            dt = (times[-1] - times[-2]) / 1000.0
            if dt <= 0:
                return None
            return (positions[-1] - positions[-2]) / dt

        # Solo se comparan pares secuenciales: A termina antes de que B empiece.
        candidates: dict[str, list[tuple[float, str]]] = {
            track_id: [] for track_id in valid_ids
        }
        for left in valid_ids:
            left_stats = stats[left]
            for right in valid_ids:
                if left == right:
                    continue
                right_stats = stats[right]
                gap_ms = right_stats["t0"] - left_stats["t1"]
                if gap_ms <= 0:
                    continue
                gap_s = gap_ms / 1000.0
                if gap_s > max_gap_s:
                    continue
                if require_class:
                    left_class = left_stats["class_hint"]
                    right_class = right_stats["class_hint"]
                    if (
                        left_class
                        and right_class
                        and left_class.lower() != right_class.lower()
                    ):
                        continue
                if require_serial:
                    left_serial = left_stats["serial_hint"]
                    right_serial = right_stats["serial_hint"]
                    if left_serial and right_serial and left_serial != right_serial:
                        continue
                jump = float(
                    np.linalg.norm(
                        right_stats["positions"][0] - left_stats["positions"][-1]
                    )
                )
                left_velocity = velocity(left_stats, at_start=False)
                right_velocity = velocity(right_stats, at_start=True)
                predicted_distance = None
                if use_velocity and left_velocity is not None:
                    predicted = left_stats["positions"][-1] + left_velocity * gap_s
                    predicted_distance = float(
                        np.linalg.norm(right_stats["positions"][0] - predicted)
                    )
                # El salto bruto se relaja solo si la predicción es muy buena y
                # las dos velocidades son fiables. Así no se une un fragmento
                # lejano aunque su predicción caiga cerca por casualidad.
                prediction_reliable = (
                    predicted_distance is not None
                    and left_velocity is not None
                    and right_velocity is not None
                    and max_predicted_jump_m > 0.0
                    and predicted_distance <= max_predicted_jump_m
                )
                if not prediction_reliable and jump > max_jump_m:
                    continue
                if max_mean_speed_mps > 0 and jump / gap_s > max_mean_speed_mps:
                    continue
                if left_velocity is not None and right_velocity is not None:
                    left_speed = float(np.linalg.norm(left_velocity))
                    right_speed = float(np.linalg.norm(right_velocity))
                    if abs(left_speed - right_speed) > max_speed_diff_mps:
                        continue
                    if (
                        left_speed >= min_velocity_speed_mps
                        and right_speed >= min_velocity_speed_mps
                    ):
                        cosine = float(
                            np.dot(left_velocity, right_velocity)
                            / (left_speed * right_speed)
                        )
                        cosine = float(np.clip(cosine, -1.0, 1.0))
                        if (
                            float(np.degrees(np.arccos(cosine)))
                            > max_heading_diff_deg
                        ):
                            continue
                distance = predicted_distance if predicted_distance is not None else jump
                if distance > max_jump_m:
                    continue
                candidates[right].append((distance / max(gap_s, 1.0), left))

        # Cada fragmento nuevo elige un único predecesor; si hay empate, no se une.
        edges: list[tuple[float, str, str]] = []
        for right, options in candidates.items():
            if not options:
                continue
            options.sort(key=lambda item: item[0])
            best_cost, best_left = options[0]
            if (
                0.0 < ambiguity_ratio < 1.0
                and len(options) > 1
                and best_cost > ambiguity_ratio * options[1][0]
            ):
                continue
            edges.append((best_cost, best_left, right))
        if one_to_one:
            edges.sort(key=lambda item: item[0])
            has_successor: set[str] = set()
            has_predecessor: set[str] = set()
            for _, left, right in edges:
                if left in has_successor or right in has_predecessor:
                    continue
                has_successor.add(left)
                has_predecessor.add(right)
                union(left, right)
        else:
            for _, left, right in edges:
                union(left, right)

        clusters: dict[str, list[str]] = {}
        for track_id in valid_ids:
            clusters.setdefault(find(track_id), []).append(track_id)
        mapping: dict[str, str] = {track_id: track_id for track_id in ids}
        for members in clusters.values():
            if len(members) == 1:
                continue
            if keep_priority == "longest":
                best = max(members, key=lambda t: (stats[t]["duration"], stats[t]["hits"]))
            elif keep_priority == "hits":
                best = max(members, key=lambda t: (stats[t]["hits"], stats[t]["duration"]))
            else:
                best = min(members, key=lambda t: stats[t]["t0"])
            for member in members:
                mapping[member] = best
        relabeled = group.copy()
        relabeled["track_id"] = relabeled["track_id"].astype(str).map(
            lambda track_id: mapping.get(track_id, track_id)
        )
        output.append(relabeled)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _altitude_filter(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Descarta tracks con altitud mediana o máxima imposible.

    Los tracks falsos de radar suelen acumular saltos de `u`; el GT está en
    3-123 m. Se filtra por track completo, no por detección.
    """
    altitude_cfg = _subcfg(tracker_cfg, "postfilter").get("altitude", {}) or {}
    max_median_alt = altitude_cfg.get("max_median_alt_m")
    max_abs_alt = altitude_cfg.get("max_abs_alt_m")
    min_median_alt = altitude_cfg.get("min_median_alt_m")
    if max_median_alt is None and max_abs_alt is None and min_median_alt is None:
        return tracks
    keep: list[pd.DataFrame] = []
    for _, track in tracks.groupby(["split_group", "track_id"], sort=False):
        values = track["u"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            keep.append(track)
            continue
        median_abs = float(np.median(np.abs(values)))
        if max_median_alt is not None and median_abs > float(max_median_alt):
            continue
        if max_abs_alt is not None and float(np.max(np.abs(values))) > float(max_abs_alt):
            continue
        if min_median_alt is not None and median_abs < float(min_median_alt):
            continue
        keep.append(track)
    if not keep:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(keep, ignore_index=True)[TRACK_COLUMNS]


def _rescue_short(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Absorbe tracks cortos dentro del tubo de un track largo.

    `tube_merge` ignora los tracks con menos de `min_points`; este paso los
    rescata si una fracción de sus puntos cae dentro del tubo de un track largo,
    aunque no haya solape temporal. Conserva el `track_id` del track largo.
    """
    rescue_cfg = _subcfg(tracker_cfg, "postfilter").get("rescue_short", {}) or {}
    radius = float(rescue_cfg.get("radius_m", 50.0))
    min_ratio = float(rescue_cfg.get("min_overlap_ratio", 0.5))
    long_min_points = int(rescue_cfg.get("long_min_points", 10))
    short_max_points = int(rescue_cfg.get("short_max_points", long_min_points))
    min_points = int(rescue_cfg.get("min_points", 1))
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        stats: dict[str, dict[str, Any]] = {}
        for track_id, track in group.groupby("track_id", sort=False):
            ordered = track.sort_values("ts_ms")
            positions = ordered[["n", "e", "u"]].to_numpy(dtype=float)
            positions = positions[np.isfinite(positions).all(axis=1)]
            if len(positions) < min_points:
                continue
            stats[str(track_id)] = {
                "positions": positions,
                "n": len(positions),
                "duration": (
                    int(ordered["ts_ms"].max()) - int(ordered["ts_ms"].min())
                )
                / 1000.0,
            }
        long_ids = [
            track_id
            for track_id, item in stats.items()
            if item["n"] >= long_min_points
        ]
        long_trees = {
            track_id: cKDTree(stats[track_id]["positions"])
            for track_id in long_ids
        }
        mapping: dict[str, str] = {
            track_id: track_id for track_id in group["track_id"].astype(str).unique()
        }
        for track_id, item in stats.items():
            if item["n"] >= short_max_points or item["n"] >= long_min_points:
                continue
            best: tuple[float, str] | None = None
            for long_id in long_ids:
                if long_id == track_id:
                    continue
                distances, _ = long_trees[long_id].query(item["positions"])
                ratio = float(np.mean(distances <= radius))
                if ratio >= min_ratio and (best is None or ratio > best[0]):
                    best = (ratio, long_id)
            if best is not None:
                mapping[track_id] = best[1]
        relabeled = group.copy()
        relabeled["track_id"] = relabeled["track_id"].astype(str).map(
            lambda track_id: mapping.get(track_id, track_id)
        )
        output.append(relabeled)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _stitch_global(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Une fragmentos con asignación global (Húngaro).

    Igual que `stitch_fragments`, pero en vez de elegir el mejor predecesor de
    forma voraz resuelve una asignación global sobre todos los pares secuenciales.
    """
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    stitch_cfg = postfilter_cfg.get("stitch_global", {}) or {}
    max_gap_s = float(stitch_cfg.get("max_gap_s", 60.0))
    max_jump_m = float(stitch_cfg.get("max_jump_m", 500.0))
    max_mean_speed_mps = float(stitch_cfg.get("max_mean_speed_mps", 30.0))
    min_points = int(stitch_cfg.get("min_points", 2))
    use_velocity = bool(stitch_cfg.get("use_velocity_prediction", True))
    require_class = bool(stitch_cfg.get("require_same_class", True))
    max_heading_diff_deg = float(stitch_cfg.get("max_heading_diff_deg", 60.0))
    max_speed_diff_mps = float(stitch_cfg.get("max_speed_diff_mps", 10.0))
    min_velocity_speed_mps = float(stitch_cfg.get("min_velocity_speed_mps", 1.0))
    max_predicted_jump_m = float(stitch_cfg.get("max_predicted_jump_m", 0.0))
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        ids = sorted(group["track_id"].astype(str).unique())
        stats: dict[str, dict[str, Any]] = {}
        for track_id in ids:
            track = group[group["track_id"].astype(str) == track_id].sort_values("ts_ms")
            times = track["ts_ms"].to_numpy(dtype=np.int64)
            positions = track[["n", "e", "u"]].to_numpy(dtype=float)
            finite = np.isfinite(positions).all(axis=1)
            times = times[finite]
            positions = positions[finite]
            if len(times) < min_points:
                continue
            stats[track_id] = {
                "times": times,
                "positions": positions,
                "t0": int(times.min()),
                "t1": int(times.max()),
                "class_hint": _last_hint(track, "sensor_class_hint"),
            }
        valid_ids = [track_id for track_id in ids if track_id in stats]
        parent = {track_id: track_id for track_id in valid_ids}

        def find(track_id: str) -> str:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        def velocity(track_stats: dict[str, Any], at_start: bool) -> np.ndarray | None:
            times = track_stats["times"]
            positions = track_stats["positions"]
            if len(times) < 2:
                return None
            if at_start:
                dt = (times[1] - times[0]) / 1000.0
                if dt <= 0:
                    return None
                return (positions[1] - positions[0]) / dt
            dt = (times[-1] - times[-2]) / 1000.0
            if dt <= 0:
                return None
            return (positions[-1] - positions[-2]) / dt

        n = len(valid_ids)
        invalid = 1.0e9
        cost = np.full((n, n), invalid, dtype=float)
        for i, left in enumerate(valid_ids):
            left_stats = stats[left]
            for j, right in enumerate(valid_ids):
                if left == right:
                    continue
                right_stats = stats[right]
                gap_ms = right_stats["t0"] - left_stats["t1"]
                if gap_ms <= 0:
                    continue
                gap_s = gap_ms / 1000.0
                if gap_s > max_gap_s:
                    continue
                if require_class:
                    left_class = left_stats["class_hint"]
                    right_class = right_stats["class_hint"]
                    if left_class and right_class and left_class.lower() != right_class.lower():
                        continue
                jump = float(
                    np.linalg.norm(right_stats["positions"][0] - left_stats["positions"][-1])
                )
                left_velocity = velocity(left_stats, at_start=False)
                right_velocity = velocity(right_stats, at_start=True)
                predicted_distance = None
                if use_velocity and left_velocity is not None:
                    predicted = left_stats["positions"][-1] + left_velocity * gap_s
                    predicted_distance = float(
                        np.linalg.norm(right_stats["positions"][0] - predicted)
                    )
                prediction_reliable = (
                    predicted_distance is not None
                    and left_velocity is not None
                    and right_velocity is not None
                    and max_predicted_jump_m > 0.0
                    and predicted_distance <= max_predicted_jump_m
                )
                if not prediction_reliable and jump > max_jump_m:
                    continue
                if max_mean_speed_mps > 0 and jump / gap_s > max_mean_speed_mps:
                    continue
                if left_velocity is not None and right_velocity is not None:
                    left_speed = float(np.linalg.norm(left_velocity))
                    right_speed = float(np.linalg.norm(right_velocity))
                    if abs(left_speed - right_speed) > max_speed_diff_mps:
                        continue
                    if left_speed >= min_velocity_speed_mps and right_speed >= min_velocity_speed_mps:
                        cosine = float(
                            np.dot(left_velocity, right_velocity)
                            / (left_speed * right_speed)
                        )
                        cosine = float(np.clip(cosine, -1.0, 1.0))
                        if float(np.degrees(np.arccos(cosine))) > max_heading_diff_deg:
                            continue
                distance = predicted_distance if predicted_distance is not None else jump
                if distance > max_jump_m:
                    continue
                cost[i, j] = distance / max(gap_s, 1.0)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            if cost[row, col] < invalid:
                union(valid_ids[row], valid_ids[col])
        clusters: dict[str, list[str]] = {}
        for track_id in valid_ids:
            clusters.setdefault(find(track_id), []).append(track_id)
        mapping: dict[str, str] = {track_id: track_id for track_id in ids}
        for members in clusters.values():
            if len(members) == 1:
                continue
            best = max(
                members,
                key=lambda t: (
                    (stats[t]["t1"] - stats[t]["t0"]),
                    len(stats[t]["positions"]),
                ),
            )
            for member in members:
                mapping[member] = best
        relabeled = group.copy()
        relabeled["track_id"] = relabeled["track_id"].astype(str).map(
            lambda track_id: mapping.get(track_id, track_id)
        )
        output.append(relabeled)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _top_k(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Deja solo los K tracks más fiables por instante."""
    postfilter_cfg = _subcfg(tracker_cfg, "postfilter")
    top_cfg = postfilter_cfg.get("top_k", {}) or {}
    if not bool(top_cfg.get("enabled", True)) or tracks.empty:
        return tracks
    k = max(1, int(top_cfg.get("k", 1)))
    min_prob = float(top_cfg.get("min_prob", 0.0))
    classifier_cfg = postfilter_cfg.get("track_classifier", {}) or {}
    by_group = classifier_cfg.get("model_path_by_split_group", {}) or {}
    default_path = str(classifier_cfg.get("model_path", "models/track_classifier.json"))
    root = Path(str(tracker_cfg.get("_root") or Path(__file__).resolve().parents[1]))
    output: list[pd.DataFrame] = []
    for split_group, part in tracks.groupby("split_group", sort=False):
        path = str(by_group.get(str(split_group), default_path))
        model_file = Path(path)
        if not model_file.is_absolute():
            model_file = root / model_file
        if not model_file.exists():
            output.append(part)
            continue
        model = load_model(model_file)
        features = extract_track_features(part)
        probabilities = predict_proba(features, model)
        probability_map = {
            (str(split_group), str(track_id)): float(probability)
            for split_group, track_id, probability in zip(
                features["split_group"], features["track_id"], probabilities
            )
        }
        part = part.copy()
        part["track_prob"] = [
            probability_map.get((str(group), str(track_id)), 0.0)
            for group, track_id in zip(part["split_group"], part["track_id"])
        ]
        for _, timestamp in part.groupby("ts_ms", sort=False):
            timestamp = timestamp.sort_values("track_prob", ascending=False)
            timestamp = timestamp[timestamp["track_prob"] >= min_prob].head(k)
            output.append(timestamp)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def _track_classifier(
    tracks: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[postfiltro] Elimina tracks con baja probabilidad de ser reales.

    El modelo se entrena en `test`; aquí solo se aplica. Mantiene los `track_id`
    anónimos y no asigna clase ni identidad.
    """
    classifier_cfg = _subcfg(tracker_cfg, "postfilter").get("track_classifier", {}) or {}
    if not bool(classifier_cfg.get("enabled", True)) or tracks.empty:
        return tracks
    # Modelo por iteración (validación leave-one-out); si no, el común.
    by_group = classifier_cfg.get("model_path_by_split_group", {}) or {}
    groups = tracks["split_group"].astype(str).unique()
    model_path = classifier_cfg.get("model_path", "models/track_classifier.json")
    if len(groups) == 1 and str(groups[0]) in by_group:
        model_path = by_group[str(groups[0])]
    model_file = Path(model_path)
    if not model_file.is_absolute():
        root = Path(str(tracker_cfg.get("_root") or Path(__file__).resolve().parents[1]))
        model_file = root / model_file
    if not model_file.exists():
        return tracks
    model = load_model(model_file)
    features = extract_track_features(tracks)
    probabilities = predict_proba(features, model)
    threshold = float(classifier_cfg.get("threshold", model.get("threshold", 0.3)))
    keep = probabilities >= threshold
    keys = set(
        zip(
            features.loc[keep, "split_group"].astype(str),
            features.loc[keep, "track_id"].astype(str),
        )
    )
    mask = [
        (str(split_group), str(track_id)) in keys
        for split_group, track_id in zip(tracks["split_group"], tracks["track_id"])
    ]
    return tracks[mask]
