"""Tracker EKF multi-sensor con ciclo de vida.

Flujo: predicción → gating → asociación → actualización → ciclo de vida →
remuestreo → postfiltro. Predicción y actualización son el filtro; gating y
asociación se delegan en `src/associate.py`; ciclo de vida, remuestreo y
postfiltro son capas de gestión posteriores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.associate import assignment, build_cost_matrix, gating
from src.geometry import Measurement, measurement_model, measurement_residual, sigma_az_deg
from src.motion import motion_model
from src import imm as imm_filter
from src import jpda as jpda_filter
from src import mht as mht_filter
from src.postfilter import postprocess_tracks
from src.prefilter import preprocess_detections
from src.radar_calibration import apply_radar_calibration_post, apply_radar_calibration_pre
from src.resample import resample_tracks
from src.schema import TRACK_COLUMNS
from src.selfreport import build_selfreport_tracks, merge_selfreport


@dataclass
class Track:
    """[ciclo de vida] Estado interno de un track.

    Pertenece al ciclo de vida: guarda estado, covarianza, contadores y
    etiquetas que se usan para confirmar, coast o eliminar.
    """

    track_id: str
    split_group: str
    state: np.ndarray
    covariance: np.ndarray
    status: str = "tentative"
    hits: int = 1
    misses: int = 0
    age: int = 1
    last_update_ms: int = 0
    class_norm: str | None = None
    serial_norm: str | None = None
    initiated_by_drone: bool = False
    bearing_only: bool = False
    # Instrumentación (Paso 0): no se usa todavía para decidir nada.
    score: float = 0.0
    sensor_types: set[str] = field(default_factory=set)
    nis_ema: float = 1.0
    imm_states: np.ndarray | None = None
    imm_covariances: np.ndarray | None = None
    imm_probs: np.ndarray | None = None
    hypotheses: list | None = None


def _tracker_config(cfg: Any) -> Mapping[str, Any]:
    """[orquestación] Extrae la configuración del tracker.

    Pertenece a orquestación: solo resuelve parámetros.
    """
    if hasattr(cfg, "data"):
        tracker_cfg = dict(cfg.data.get("tracker", {}) or {})
        for key in ("prefilter", "postfilter", "selfreport"):
            if key in cfg.data:
                tracker_cfg[key] = cfg.data[key]
        if hasattr(cfg, "root"):
            tracker_cfg["_root"] = str(cfg.root)
        return tracker_cfg
    return cfg if isinstance(cfg, Mapping) else {}


def _grid_ms(cfg: Any) -> int:
    """[remuestreo] Lee la rejilla temporal de entrega.

    Pertenece a remuestreo: solo fija los timestamps de salida.
    """
    if hasattr(cfg, "data"):
        return int(cfg.data.get("submission", {}).get("grid_ms", 100))
    if isinstance(cfg, Mapping):
        return int(cfg.get("output_grid_ms", 100))
    return 100


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _finite(value: Any) -> bool:
    try:
        return value is not None and bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _as_float(value: Any, default: float) -> float:
    return float(value) if _finite(value) else float(default)


def _is_true(value: Any) -> bool:
    if value is None:
        return False
    try:
        if bool(pd.isna(value)):
            return False
    except (TypeError, ValueError):
        pass
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def predict(track: Track, dt: float, tracker_cfg: Mapping[str, Any]) -> None:
    """[predicción] Predice estado y covarianza del track.

    Pertenece a predicción del EKF: aplica `F` y `Q` antes de gating y
    asociación.
    """
    method = str(_subcfg(tracker_cfg, "motion").get("model", "constant_velocity"))
    if method == "mht" and track.hypotheses is not None:
        track.hypotheses = mht_filter.predict(track.hypotheses, dt, tracker_cfg)
        best = mht_filter.best(track.hypotheses)
        track.state = best.state
        track.covariance = best.covariance
        return
    if method == "imm" and track.imm_states is not None:
        states, covariances, probabilities = imm_filter.predict(
            track.imm_states,
            track.imm_covariances,
            track.imm_probs,
            dt,
            tracker_cfg,
        )
        track.imm_states = states
        track.imm_covariances = covariances
        track.imm_probs = probabilities
        track.state = np.einsum("i,ij->j", probabilities, states)
        combined = np.zeros_like(covariances[0])
        for index, probability in enumerate(probabilities):
            delta = states[index] - track.state
            combined += probability * (
                covariances[index] + np.outer(delta, delta)
            )
        track.covariance = combined
        return
    F, Q = motion_model(dt, method=method, cfg=tracker_cfg)
    track.state = F @ track.state
    track.covariance = F @ track.covariance @ F.T + Q


def update(
    track: Track,
    measurement: Any,
    now_ms: int,
    tracker_cfg: Mapping[str, Any],
) -> None:
    """[actualización] Corrige el track con una medida linealizada.

    Pertenece a actualización del EKF: calcula innovación, ganancia de Kalman y
    covarianza con la forma de Joseph.
    """
    method = str(_subcfg(tracker_cfg, "motion").get("model", "constant_velocity"))
    if method == "imm" and track.imm_states is not None:
        states, covariances, probabilities, combined_state, combined_covariance = imm_filter.update(
            track.imm_states,
            track.imm_covariances,
            track.imm_probs,
            measurement,
            tracker_cfg,
        )
        track.imm_states = states
        track.imm_covariances = covariances
        track.imm_probs = probabilities
        track.state = combined_state
        track.covariance = combined_covariance
        if measurement.kind == "position" or track.bearing_only:
            track.last_update_ms = int(now_ms)
        if getattr(measurement, "kind", "position") == "position":
            track.bearing_only = False
        if measurement.class_norm is not None and _known(measurement.class_norm):
            track.class_norm = measurement.class_norm
        if measurement.serial_norm is not None:
            track.serial_norm = measurement.serial_norm
        return
    if measurement.kind == "bearing":
        residual = measurement_residual(measurement)
    else:
        residual = measurement.z - measurement.H @ track.state
    innovation = measurement.H @ track.covariance @ measurement.H.T + measurement.R
    try:
        gain = np.linalg.solve(innovation, measurement.H @ track.covariance).T
    except np.linalg.LinAlgError:
        gain = track.covariance @ measurement.H.T @ np.linalg.pinv(innovation)
    # Instrumentación (Paso 0): NIS y diversidad de sensores, sin usarlos aún.
    try:
        nis = float(residual.T @ np.linalg.solve(innovation, residual))
        track.nis_ema = 0.8 * track.nis_ema + 0.2 * nis
    except np.linalg.LinAlgError:
        pass
    sensor_type = str(measurement.sensor_type)
    if sensor_type not in track.sensor_types:
        track.sensor_types.add(sensor_type)
        track.score += 0.5
    track.state = track.state + gain @ residual
    identity = np.eye(track.state.size)
    correction = identity - gain @ measurement.H
    track.covariance = (
        correction @ track.covariance @ correction.T
        + gain @ measurement.R @ gain.T
    )
    if measurement.kind == "position" or track.bearing_only:
        track.last_update_ms = int(now_ms)
    if getattr(measurement, "kind", "position") == "position":
        track.bearing_only = False
    if measurement.class_norm is not None and _known(measurement.class_norm):
        track.class_norm = measurement.class_norm
    if measurement.serial_norm is not None:
        track.serial_norm = measurement.serial_norm


def initialize_track(
    detection: Mapping[str, Any],
    track_id: str,
    split_group: str,
    now_ms: int,
    tracker_cfg: Mapping[str, Any],
) -> Track:
    """[ciclo de vida] Crea un track tentative desde una detección.

    Pertenece al ciclo de vida: es el nacimiento de un track y fija estado y
    covarianza iniciales.
    """
    state_dim = int(tracker_cfg.get("state_dim", 3))
    if state_dim not in (2, 3):
        raise ValueError("state_dim debe ser 2 o 3")
    measurement_cfg = _subcfg(tracker_cfg, "measurement")
    altitude_sigma = float(measurement_cfg.get("initial_altitude_sigma_m", 1000.0))
    velocity_sigma = float(measurement_cfg.get("initial_velocity_sigma_mps", 50.0))
    state = np.zeros(2 * state_dim, dtype=float)
    covariance = np.zeros((2 * state_dim, 2 * state_dim), dtype=float)
    has_position = (
        _is_true(detection.get("has_position"))
        and _finite(detection.get("n"))
        and _finite(detection.get("e"))
    )
    if has_position:
        state[0] = float(detection["n"])
        state[1] = float(detection["e"])
        covariance[0, 0] = _as_float(detection.get("sigma_n"), 50.0) ** 2
        covariance[1, 1] = _as_float(detection.get("sigma_e"), 50.0) ** 2
        if state_dim == 3:
            state[2] = _as_float(detection.get("u"), 0.0)
            covariance[2, 2] = _as_float(detection.get("sigma_u"), altitude_sigma) ** 2
    else:
        _initialize_bearing_state(
            state, covariance, detection, state_dim, tracker_cfg
        )
    covariance[state_dim:, state_dim:] = (velocity_sigma**2) * np.eye(state_dim)
    if (
        has_position
        and bool(measurement_cfg.get("initial_velocity_from_report", False))
        and _is_true(detection.get("has_velocity"))
    ):
        _initialize_reported_velocity(
            state, covariance, detection, state_dim, measurement_cfg
        )
    track = Track(
        track_id=track_id,
        split_group=split_group,
        state=state,
        covariance=covariance,
        status="tentative",
        hits=1,
        misses=0,
        age=1,
        last_update_ms=int(now_ms),
        class_norm=detection.get("class_norm"),
        serial_norm=detection.get("serial_norm"),
        score=1.0,
        sensor_types={str(detection.get("sensor_type", "other"))},
        initiated_by_drone=_is_true(detection.get("class_is_drone")),
        bearing_only=not has_position,
    )
    method = str(_subcfg(tracker_cfg, "motion").get("model", "constant_velocity"))
    if method == "imm":
        q_values, _ = imm_filter.model_parameters(tracker_cfg)
        track.imm_states = np.tile(state, (len(q_values), 1))
        track.imm_covariances = np.tile(covariance, (len(q_values), 1, 1))
        track.imm_probs = np.full(len(q_values), 1.0 / len(q_values))
    if method == "mht":
        track.hypotheses = mht_filter.initialize(state, covariance, int(now_ms))
    return track


def _initialize_bearing_state(
    state: np.ndarray,
    covariance: np.ndarray,
    detection: Mapping[str, Any],
    state_dim: int,
    tracker_cfg: Mapping[str, Any],
) -> None:
    """[ciclo de vida] Inicia un estado 3D desde solo azimut.

    Usa un prior de rango y de altitud para romper la ambigüedad de escala;
    la covarianza es ancha en radial y estrecha en tangencial.
    """
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    measurement_cfg = _subcfg(tracker_cfg, "measurement")
    prior_range = float(lifecycle_cfg.get("bearing_init_range_m", 1000.0))
    range_sigma = float(
        lifecycle_cfg.get("bearing_init_range_sigma_m", 1000.0)
    )
    prior_altitude = float(lifecycle_cfg.get("bearing_init_altitude_m", 50.0))
    altitude_sigma = float(
        measurement_cfg.get("initial_altitude_sigma_m", 1000.0)
    )
    az = math.radians(float(detection["az_deg"]))
    sensor_n = float(detection["sensor_n"])
    sensor_e = float(detection["sensor_e"])
    state[0] = sensor_n + prior_range * math.cos(az)
    state[1] = sensor_e + prior_range * math.sin(az)
    if state_dim >= 3:
        state[2] = prior_altitude
    sigma_az = math.radians(
        sigma_az_deg(
            detection,
            str(detection.get("sensor_type", "other")),
            tracker_cfg,
        )
    )
    sigma_tangent = prior_range * sigma_az
    radial = np.array([math.cos(az), math.sin(az)], dtype=float)
    tangent = np.array([-math.sin(az), math.cos(az)], dtype=float)
    covariance[:2, :2] = (
        range_sigma**2 * np.outer(radial, radial)
        + sigma_tangent**2 * np.outer(tangent, tangent)
    )
    if state_dim >= 3:
        covariance[2, 2] = altitude_sigma**2


def _initialize_reported_velocity(
    state: np.ndarray,
    covariance: np.ndarray,
    detection: Mapping[str, Any],
    state_dim: int,
    measurement_cfg: Mapping[str, Any],
) -> None:
    """[ciclo de vida] Inicia la velocidad con la reportada por el sensor.

    Solo se usa si `vn` y `ve` son finitos y la velocidad es plausible. El
    sigma reportado suele ser 0; se aplica un suelo para no sobreconfiar.
    """
    vn = detection.get("vn")
    ve = detection.get("ve")
    if not (_finite(vn) and _finite(ve)):
        return
    velocity = np.zeros(3, dtype=float)
    velocity[0] = float(vn)
    velocity[1] = float(ve)
    if state_dim >= 3:
        velocity[2] = _as_float(detection.get("vu"), 0.0)
    max_speed = float(measurement_cfg.get("initial_velocity_max_mps", 40.0))
    if float(np.linalg.norm(velocity[:state_dim])) > max_speed:
        return
    floor = float(measurement_cfg.get("initial_velocity_sigma_floor_mps", 10.0))
    keys = ("sigma_vn", "sigma_ve", "sigma_vu")
    for axis in range(state_dim):
        state[state_dim + axis] = velocity[axis]
        sigma = _as_float(detection.get(keys[axis]), floor)
        covariance[state_dim + axis, state_dim + axis] = max(sigma, floor) ** 2


def _is_bearing_only(detection: Mapping[str, Any]) -> bool:
    """[ciclo de vida] Indica si una detección solo aporta azimut.

    Pertenece al ciclo de vida: exige azimut y posición del sensor, no del
    objeto.
    """
    return (
        not _is_true(detection.get("has_position"))
        and _is_true(detection.get("has_bearing"))
        and _finite(detection.get("az_deg"))
        and _finite(detection.get("sensor_n"))
        and _finite(detection.get("sensor_e"))
    )


def _can_initiate(
    detection: Mapping[str, Any],
    tracker_cfg: Mapping[str, Any] | None = None,
) -> bool:
    """[ciclo de vida] Decide si una detección puede iniciar un track.

    Pertenece al ciclo de vida: decide nacimiento de un track.
    """
    if _is_true(detection.get("class_is_non_drone")):
        return False
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    blocked_sensors = {
        str(sensor_id)
        for sensor_id in (lifecycle_cfg.get("initiation_blocked_sensor_ids", []) or [])
    }
    if str(detection.get("sensor_id", "")) in blocked_sensors:
        return False
    has_position = (
        _is_true(detection.get("has_position"))
        and _finite(detection.get("n"))
        and _finite(detection.get("e"))
    )
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    if has_position:
        if bool(lifecycle_cfg.get("initiate_from_drone_only", False)):
            return _is_true(detection.get("class_is_drone"))
        return True
    if not bool(lifecycle_cfg.get("initiate_from_bearing", False)):
        return False
    return _is_bearing_only(detection)


def _track_priority(track: Track) -> tuple[int, int]:
    """[ciclo de vida] Ordena tracks para fusionar duplicados.

    Pertenece al ciclo de vida: es una regla de gestión de tracks.
    """
    status_rank = {"confirmed": 2, "tentative": 1, "coast": 0, "deleted": -1}
    return (status_rank.get(track.status, -1), track.hits)


def _filter_initiations(
    detections: Sequence[Mapping[str, Any]],
    buffer: Sequence[Mapping[str, Any]],
    tracker_cfg: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """[ciclo de vida] Filtra detecciones para iniciar tracks.

    Pertenece al ciclo de vida: exige coincidencia multisensor dentro de una
    ventana temporal y un radio, no en el mismo timestamp exacto.
    """
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    min_sensors = int(lifecycle_cfg.get("initiation_min_sensors", 1))
    initiate_from_bearing = bool(
        lifecycle_cfg.get("initiate_from_bearing", False)
    )
    if min_sensors <= 1 and not initiate_from_bearing:
        return list(detections)
    distance_m = float(lifecycle_cfg.get("initiation_distance_m", 100.0))
    window_ms = int(float(lifecycle_cfg.get("initiation_window_s", 1.0)) * 1000)
    filtered: list[Mapping[str, Any]] = []
    for detection in detections:
        has_position = (
            _is_true(detection.get("has_position"))
            and _finite(detection.get("n"))
            and _finite(detection.get("e"))
        )
        if has_position:
            # Un track con clase de dron puede iniciarse con un solo sensor.
            if _is_true(detection.get("class_is_drone")):
                filtered.append(detection)
                continue
            if not _finite(detection.get("ts_ms")):
                continue
            # Un track desconocido necesita varios sensores dentro de la ventana.
            sensors = {str(detection.get("sensor_id", ""))}
            for other in buffer:
                if str(other.get("sensor_id", "")) == str(
                    detection.get("sensor_id", "")
                ):
                    continue
                if not _finite(other.get("n")) or not _finite(
                    other.get("e")
                ):
                    continue
                if not _finite(other.get("ts_ms")):
                    continue
                if (
                    abs(int(detection["ts_ms"]) - int(other["ts_ms"]))
                    > window_ms
                ):
                    continue
                distance = math.hypot(
                    float(detection["n"]) - float(other["n"]),
                    float(detection["e"]) - float(other["e"]),
                )
                if distance <= distance_m:
                    sensors.add(str(other.get("sensor_id", "")))
            if len(sensors) >= min_sensors:
                filtered.append(detection)
        elif initiate_from_bearing and _is_bearing_only(detection):
            if _bearing_supported(detection, buffer, lifecycle_cfg):
                filtered.append(detection)
    return filtered


def _bearing_supported(
    detection: Mapping[str, Any],
    buffer: Sequence[Mapping[str, Any]],
    lifecycle_cfg: Mapping[str, Any],
) -> bool:
    """[ciclo de vida] Exige varios bearings coherentes en el tiempo.

    Pertenece al ciclo de vida: corrobora un inicio solo-azimut con el mismo
    sensor, evitando depender de una única detección.
    """
    min_bearings = int(lifecycle_cfg.get("bearing_init_min_bearings", 3))
    if min_bearings <= 1:
        return True
    window_ms = int(
        float(lifecycle_cfg.get("bearing_init_window_s", 2.0)) * 1000
    )
    tolerance = math.radians(
        float(lifecycle_cfg.get("bearing_init_angle_deg", 10.0))
    )
    if not _finite(detection.get("ts_ms")):
        return False
    az0 = math.radians(float(detection["az_deg"]))
    ts0 = int(detection["ts_ms"])
    sensor_id = str(detection.get("sensor_id", ""))
    times: set[int] = set()
    for other in buffer:
        if not _is_bearing_only(other):
            continue
        if str(other.get("sensor_id", "")) != sensor_id:
            continue
        ts = int(other["ts_ms"])
        if abs(ts - ts0) > window_ms:
            continue
        az = math.radians(float(other["az_deg"]))
        delta = abs((az - az0 + math.pi) % (2.0 * math.pi) - math.pi)
        if delta <= tolerance:
            times.add(ts)
    return len(times) >= min_bearings


def _update_initiation_buffer(
    buffer: list[Mapping[str, Any]],
    detections: Sequence[Mapping[str, Any]],
    now_ms: int,
    tracker_cfg: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """[ciclo de vida] Mantiene detecciones recientes para corroborar inicios."""
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    window_ms = int(float(lifecycle_cfg.get("initiation_window_s", 1.0)) * 1000)
    if bool(lifecycle_cfg.get("initiate_from_bearing", False)):
        window_ms = max(
            window_ms,
            int(
                float(lifecycle_cfg.get("bearing_init_window_s", 2.0))
                * 1000
            ),
        )
    for detection in detections:
        if _can_initiate(detection, tracker_cfg):
            buffer.append(detection)
    return [
        detection
        for detection in buffer
        if _finite(detection.get("ts_ms"))
        and now_ms - int(detection["ts_ms"]) <= window_ms
    ]


def _merge_tracks(tracks: list[Track], merge_distance_m: float) -> list[Track]:
    """[ciclo de vida] Fusiona tracks duplicados cercanos.

    Pertenece al ciclo de vida: es gestión y fusión de tracks.
    """
    if merge_distance_m <= 0.0 or len(tracks) < 2:
        return tracks
    # Prioriza confirmed > tentative > coast y conserva el track con más hits.
    ordered = sorted(tracks, key=_track_priority, reverse=True)
    for i, track in enumerate(ordered):
        if track.status == "deleted":
            continue
        for other in ordered[i + 1 :]:
            if other.status == "deleted":
                continue
            if bool(track.bearing_only) != bool(other.bearing_only):
                continue
            distance = float(np.linalg.norm(track.state[:2] - other.state[:2]))
            if distance > merge_distance_m:
                continue
            if (
                _known(track.serial_norm)
                and _known(other.serial_norm)
                and track.serial_norm != other.serial_norm
            ):
                continue
            if (
                _known(track.class_norm)
                and _known(other.class_norm)
                and track.class_norm != other.class_norm
            ):
                continue
            other.status = "deleted"
    return [track for track in tracks if track.status != "deleted"]


def _known(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() not in {
        "unknown",
        "nan",
        "none",
        "null",
        "not applicable",
        "n/a",
    }


def _renumber_track_ids(tracks: pd.DataFrame) -> pd.DataFrame:
    """[salida] Renumera los tracks a `id_0`, `id_1`, … por iteración."""
    if tracks.empty:
        return tracks
    output: list[pd.DataFrame] = []
    for _, group in tracks.groupby("split_group", sort=False):
        order = group.sort_values("ts_ms")["track_id"].drop_duplicates().tolist()
        mapping = {track_id: f"id_{index}" for index, track_id in enumerate(order)}
        group = group.copy()
        group["track_id"] = group["track_id"].map(mapping)
        output.append(group)
    return pd.concat(output, ignore_index=True)[TRACK_COLUMNS]


def manage_tracks(
    tracks: list[Track],
    updated_ids: set[str],
    unassigned_detections: Sequence[Mapping[str, Any]],
    initiation_buffer: Sequence[Mapping[str, Any]],
    now_ms: int,
    tracker_cfg: Mapping[str, Any],
    next_id: int,
    split_group: str,
) -> tuple[list[Track], int]:
    """[ciclo de vida] Confirma, coast, elimina y crea tracks.

    Pertenece al ciclo de vida: es el paso de gestión de tracks.
    """
    lifecycle_cfg = _subcfg(tracker_cfg, "lifecycle")
    hits_to_confirm = int(lifecycle_cfg.get("hits_to_confirm", 3))
    hits_to_confirm_unknown = int(
        lifecycle_cfg.get("hits_to_confirm_unknown", hits_to_confirm)
    )
    max_coast_ms = int(float(lifecycle_cfg.get("max_coast_s", 5.0)) * 1000)
    max_tentative_misses = int(lifecycle_cfg.get("max_tentative_misses", 2))
    merge_distance_m = float(lifecycle_cfg.get("merge_distance_m", 50.0))
    for track in tracks:
        if track.hypotheses is not None:
            best_hypothesis = mht_filter.best(track.hypotheses)
            track.state = best_hypothesis.state
            track.covariance = best_hypothesis.covariance
            track.hits = best_hypothesis.hits
            track.misses = best_hypothesis.misses
            track.last_update_ms = best_hypothesis.last_update_ms
            updated = best_hypothesis.misses == 0
            track.age += 1
        else:
            updated = track.track_id in updated_ids
            if updated:
                track.hits += 1
                track.misses = 0
            else:
                track.misses += 1
            track.age += 1
            track.score += 1.0 if updated else -1.0
        if updated:
            threshold = (
                hits_to_confirm
                if track.initiated_by_drone
                else hits_to_confirm_unknown
            )
            existence_cfg = _subcfg(tracker_cfg, "existence")
            if (
                bool(existence_cfg.get("confirm_radar_only", False))
                and track.sensor_types == {"radar"}
            ):
                threshold = max(
                    threshold,
                    int(existence_cfg.get("radar_only_hits_to_confirm", 8)),
                )
            if track.status in {"tentative", "coast"} and track.hits >= threshold:
                track.status = "confirmed"
        else:
            if track.status == "confirmed":
                track.status = "coast"
            if now_ms - track.last_update_ms > max_coast_ms:
                track.status = "deleted"
            elif track.status == "tentative" and track.misses >= max_tentative_misses:
                track.status = "deleted"
    existence_cfg = _subcfg(tracker_cfg, "existence")
    if bool(existence_cfg.get("enabled", False)):
        delete_hit_rate = float(existence_cfg.get("delete_hit_rate", 0.6))
        delete_min_age = int(existence_cfg.get("delete_min_age", 10))
        delete_statuses = set(existence_cfg.get("delete_statuses", ["tentative", "coast"]))
        for track in tracks:
            if track.status not in delete_statuses or track.age < delete_min_age:
                continue
            hit_rate = track.hits / max(track.hits + track.misses, 1)
            if hit_rate < delete_hit_rate:
                track.status = "deleted"
    tracks = [track for track in tracks if track.status != "deleted"]
    for detection in _filter_initiations(
        unassigned_detections, initiation_buffer, tracker_cfg
    ):
        if not _can_initiate(detection, tracker_cfg):
            continue
        track_id = f"id_{next_id}"
        next_id += 1
        tracks.append(
            initialize_track(
                detection,
                track_id,
                split_group,
                now_ms,
                tracker_cfg,
            )
        )
    return _merge_tracks(tracks, merge_distance_m), next_id


def _snapshot(track: Track, now_ms: int) -> dict[str, Any]:
    """[ciclo de vida] Guarda una instantánea del track.

    Pertenece al ciclo de vida: guarda la instantánea que luego usa el
    remuestreo.
    """
    state_dim = int(track.state.size // 2)
    return {
        "split_group": track.split_group,
        "ts_ms": int(now_ms),
        "track_id": track.track_id,
        "state": track.state.copy(),
        "covariance": track.covariance.copy(),
        "status": track.status,
        "hits": track.hits,
        "misses": track.misses,
        "age": track.age,
        "last_update_ms": track.last_update_ms,
        "sensor_class_hint": track.class_norm,
        "sensor_serial_hint": track.serial_norm,
        "u": float(track.state[2]) if state_dim >= 3 else float("nan"),
        "score": float(track.score),
        "nis_ema": float(track.nis_ema),
        "sensor_count": int(len(track.sensor_types)),
    }


def _apply_latency_offsets(
    detections: pd.DataFrame,
    tracker_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """[pre-asociación] Corrige el reloj de sensores con latencia conocida.

    Suma un offset en ms a `ts_ms` por `sensor_id`; las excepciones por
    `split_group:sensor_id` tienen prioridad. No toca posiciones ni etiquetas.
    """
    latency_cfg = _subcfg(tracker_cfg, "latency")
    if not bool(latency_cfg.get("enabled", False)) or detections.empty:
        return detections
    offsets = latency_cfg.get("sensor_offsets_ms", {}) or {}
    group_offsets = latency_cfg.get("split_group_sensor_offsets_ms", {}) or {}
    if not offsets and not group_offsets:
        return detections
    output = detections.copy()
    sensors = output["sensor_id"].astype(str)
    groups = output["split_group"].astype(str)
    offset_values = np.zeros(len(output), dtype=np.int64)
    for sensor_id, offset in offsets.items():
        mask = (sensors == str(sensor_id)).to_numpy()
        offset_values[mask] = int(round(float(offset)))
    for key, offset in group_offsets.items():
        text = str(key)
        if ":" not in text:
            continue
        split_group, sensor_id = text.rsplit(":", 1)
        mask = ((groups == split_group) & (sensors == sensor_id)).to_numpy()
        offset_values[mask] = int(round(float(offset)))
    output["ts_ms"] = output["ts_ms"].to_numpy(dtype=np.int64) + offset_values
    return output


def run_tracker(detections: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """[orquestación] Ejecuta el flujo completo del tracker.

    Flujo: prefiltro → predicción → gating → asociación → actualización →
    ciclo de vida → remuestreo → postfiltro. Devuelve tracks en la rejilla.
    """
    tracker_cfg = _tracker_config(cfg)
    grid_ms = _grid_ms(cfg)
    output_tentative = bool(tracker_cfg.get("output_tentative", True))
    gating_method = str(_subcfg(tracker_cfg, "gating").get("method", "chi2"))
    assignment_method = str(
        _subcfg(tracker_cfg, "association").get("method", "hungarian")
    )
    # Mapa de clutter estático por sensor (sin GT); antes del filtro de clase.
    detections = apply_radar_calibration_pre(detections, tracker_cfg)
    selfreport_enabled = bool(_subcfg(tracker_cfg, "selfreport").get("enabled", False))
    # Prefiltro: limpia y descarta detecciones no plausibles.
    frame = preprocess_detections(detections, tracker_cfg)
    output: list[pd.DataFrame] = []
    # Iteraciones sin detecciones para el EKF: solo tracks cyber/RF propios.
    ekf_groups = set(frame["split_group"].unique()) if not frame.empty else set()
    if selfreport_enabled:
        for split_group in detections["split_group"].unique():
            if split_group in ekf_groups:
                continue
            raw_group = detections[detections["split_group"] == split_group]
            own = build_selfreport_tracks(raw_group, tracker_cfg, grid_ms)
            if own is not None and not own.empty:
                own = merge_selfreport(pd.DataFrame(columns=TRACK_COLUMNS), own, tracker_cfg)
                output.append(_renumber_track_ids(own))
    if frame.empty:
        return pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=TRACK_COLUMNS)
    # Latencia: adelanta/retrasa el reloj de sensores conocidos antes de asociar.
    frame = _apply_latency_offsets(frame, tracker_cfg)
    # Calibración por sensor: azimut, rango y altura.
    frame = apply_radar_calibration_post(frame, tracker_cfg)
    frame = frame.sort_values(["split_group", "ts_ms", "sensor_id"])
    # Cada split_group es una iteración independiente.
    for split_group, group in frame.groupby("split_group", sort=False):
        timestamps = np.sort(group["ts_ms"].unique())
        tracks: list[Track] = []
        history: list[dict[str, Any]] = []
        initiation_buffer: list[Mapping[str, Any]] = []
        next_id = 0
        last_timestamp: int | None = None
        for timestamp in timestamps:
            current = group[group["ts_ms"] == timestamp]
            if tracks and last_timestamp is not None:
                # Predice todos los tracks al nuevo instante.
                dt = (int(timestamp) - int(last_timestamp)) / 1000.0
                if dt > 0.0:
                    for track in tracks:
                        predict(track, dt, tracker_cfg)
                updated_ids: set[str] = set()
                unassigned: list[Mapping[str, Any]] = []
                # Asocia por sensor para permitir fusión multisensor.
                for _, sensor_detections in current.groupby("sensor_id", sort=False):
                    records = sensor_detections.to_dict("records")
                    track_states = [track.state for track in tracks]
                    track_covariances = [track.covariance for track in tracks]
                    measurement_fn = _make_measurement_fn(tracker_cfg)
                    # Gating χ²: descarta pares track-detección improbables.
                    valid, distances = gating(
                        track_states,
                        track_covariances,
                        records,
                        measurement_fn,
                        method=gating_method,
                        cfg=tracker_cfg,
                        track_bearing_only=[
                            track.bearing_only for track in tracks
                        ],
                    )
                    # Coste = Mahalanobis + penalización de clase/serial.
                    cost = build_cost_matrix(
                        distances,
                        valid,
                        [track.class_norm for track in tracks],
                        [track.serial_norm for track in tracks],
                        records,
                        cfg=tracker_cfg,
                    )
                    # JPDA: actualización combinada; Húngaro solo para iniciar.
                    result = assignment(
                        cost,
                        valid,
                        method="hungarian",
                        cfg=tracker_cfg,
                    )
                    if assignment_method == "jpda":
                        for track_index, track in enumerate(tracks):
                            if track.bearing_only:
                                continue
                            indices = np.where(valid[track_index])[0]
                            combined = jpda_filter.combine(
                                track.state,
                                track.covariance,
                                records,
                                indices,
                                measurement_fn,
                                tracker_cfg,
                            )
                            if combined is None:
                                continue
                            update(
                                track,
                                combined,
                                int(timestamp),
                                tracker_cfg,
                            )
                            updated_ids.add(track.track_id)
                    elif assignment_method == "mht":
                        for track_index, track in enumerate(tracks):
                            if track.hypotheses is None:
                                continue
                            indices = np.where(valid[track_index])[0]
                            track.hypotheses = mht_filter.update(
                                track.hypotheses,
                                records,
                                indices,
                                measurement_fn,
                                tracker_cfg,
                                int(timestamp),
                            )
                            best = mht_filter.best(track.hypotheses)
                            track.state = best.state
                            track.covariance = best.covariance
                            track.hits = best.hits
                            track.misses = best.misses
                            track.last_update_ms = best.last_update_ms
                            updated_ids.add(track.track_id)
                    else:
                        # Actualiza los tracks que han recibido detección.
                        for track_index, detection_index in result.pairs:
                            measurement = measurement_fn(
                                records[detection_index],
                                tracks[track_index].state,
                            )
                            if measurement is None:
                                continue
                            update(
                                tracks[track_index],
                                measurement,
                                int(timestamp),
                                tracker_cfg,
                            )
                            if measurement.kind == "position" or tracks[track_index].bearing_only:
                                updated_ids.add(tracks[track_index].track_id)
                    # Las detecciones libres pasan al ciclo de vida.
                    for detection_index in result.unassigned_detections:
                        unassigned.append(records[detection_index])
                # Ciclo de vida: confirma, coast, elimina y crea tracks.
                initiation_buffer = _update_initiation_buffer(
                    initiation_buffer,
                    unassigned,
                    int(timestamp),
                    tracker_cfg,
                )
                tracks, next_id = manage_tracks(
                    tracks,
                    updated_ids,
                    unassigned,
                    initiation_buffer,
                    int(timestamp),
                    tracker_cfg,
                    next_id,
                    str(split_group),
                )
            else:
                # Primer instante: crea tracks desde detecciones válidas.
                records = current.to_dict("records")
                unassigned = [
                    record
                    for record in records
                    if _can_initiate(record, tracker_cfg)
                ]
                initiation_buffer = _update_initiation_buffer(
                    initiation_buffer,
                    unassigned,
                    int(timestamp),
                    tracker_cfg,
                )
                tracks, next_id = manage_tracks(
                    [],
                    set(),
                    unassigned,
                    initiation_buffer,
                    int(timestamp),
                    tracker_cfg,
                    next_id,
                    str(split_group),
                )
            # Guarda el estado interno para el remuestreo final.
            for track in tracks:
                history.append(_snapshot(track, int(timestamp)))
            last_timestamp = int(timestamp)
        # Remuestreo a la rejilla de entrega y postfiltro.
        resampled = resample_tracks(history, grid_ms, tracker_cfg)
        # El postfiltro trabaja sobre los tracks que se emiten: primero se
        # descartan los tentative y después se unen duplicados/fragmentos.
        if not output_tentative and not resampled.empty:
            resampled = resampled[resampled["status"] != "tentative"]
        resampled = postprocess_tracks(resampled, tracker_cfg, grid_ms)
        # Tracks autorreportados por serial (cyber/RF), sin prefiltro.
        if selfreport_enabled:
            raw_group = detections[detections["split_group"] == split_group]
            own = build_selfreport_tracks(raw_group, tracker_cfg, grid_ms)
            resampled = merge_selfreport(resampled, own, tracker_cfg)
        resampled = _renumber_track_ids(resampled)
        output.append(resampled)
    if not output:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(output, ignore_index=True)


def _make_measurement_fn(tracker_cfg: Mapping[str, Any]) -> Any:
    """[orquestación] Crea la función de medida para gating/actualización.

    Pertenece a orquestación: delega el modelo en `measurement_model`.
    """
    def build(detection: Mapping[str, Any], state: np.ndarray) -> Any:
        return measurement_model(detection, state, tracker_cfg)

    return build
