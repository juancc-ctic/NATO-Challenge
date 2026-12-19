"""Actualización JPDA barata (moment matching) para medidas de posición.

Flujo: asociación/actualización. Calcula probabilidades marginales de asociación
y combina las innovaciones; no toca gating ni ciclo de vida.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.geometry import Measurement


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def combine(
    state: np.ndarray,
    covariance: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    valid_indices: Sequence[int],
    measurement_fn: Any,
    cfg: Mapping[str, Any] | None,
) -> Measurement | None:
    """Devuelve una medida combinada para actualizar el track con JPDA.

    Usa la aproximación de momento: `z_bar = sum_j beta_j z_j` y
    `R_eff = R + sum_j beta_j (z_j - z_bar)(z_j - z_bar)^T`.
    """
    clutter = float(_subcfg(cfg, "association").get("jpda_clutter", 1.0))
    candidates: list[tuple[Measurement, float]] = []
    for index in valid_indices:
        measurement = measurement_fn(records[index], state)
        if measurement is None or measurement.kind != "position":
            continue
        residual = measurement.z - measurement.H @ state
        innovation = measurement.H @ covariance @ measurement.H.T + measurement.R
        try:
            inv = np.linalg.inv(innovation)
            determinant = float(np.linalg.det(innovation))
            if determinant <= 0.0:
                continue
            exponent = float(residual.T @ inv @ residual)
            likelihood = float(
                np.exp(-0.5 * exponent)
                / np.sqrt((2.0 * np.pi) ** measurement.z.size * determinant)
            )
        except np.linalg.LinAlgError:
            continue
        candidates.append((measurement, likelihood))
    if not candidates:
        return None
    total = clutter + sum(likelihood for _, likelihood in candidates)
    if total <= 0.0 or not np.isfinite(total):
        return None
    betas = [likelihood / total for _, likelihood in candidates]
    combined_z = np.zeros_like(candidates[0][0].z)
    for beta, (measurement, _) in zip(betas, candidates):
        combined_z += beta * measurement.z
    spread = np.zeros_like(candidates[0][0].R)
    for beta, (measurement, _) in zip(betas, candidates):
        delta = measurement.z - combined_z
        spread += beta * np.outer(delta, delta)
    first = candidates[0][0]
    return Measurement(
        z=combined_z,
        H=first.H,
        R=first.R + spread,
        sensor_id=first.sensor_id,
        sensor_type=first.sensor_type,
        class_norm=first.class_norm,
        serial_norm=first.serial_norm,
        kind="position",
        prediction=first.prediction,
    )
