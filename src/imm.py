"""Filtro IMM con dos modelos de velocidad constante.

Flujo: predicción y actualización. Mezcla las estimaciones de dos modelos CV con
distinto ruido de proceso; no toca gating, asociación ni ciclo de vida.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.geometry import Measurement
from src.motion import motion_model


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _with_q(cfg: Mapping[str, Any], q: float) -> dict[str, Any]:
    output = dict(cfg)
    motion = dict(_subcfg(cfg, "motion"))
    motion["process_noise_mps2"] = float(q)
    output["motion"] = motion
    return output


def model_parameters(cfg: Mapping[str, Any]) -> tuple[list[float], np.ndarray]:
    """Devuelve ruidos de proceso y matriz de transición de los modelos."""
    imm = _subcfg(_subcfg(cfg, "motion"), "imm")
    q_values = [float(value) for value in imm.get("process_noise_mps2", [1.0, 8.0])]
    transition = np.asarray(
        imm.get("transition", [[0.95, 0.05], [0.05, 0.95]]),
        dtype=float,
    )
    if transition.shape != (len(q_values), len(q_values)):
        raise ValueError("La matriz de transición IMM no coincide con los modelos")
    return q_values, transition


def predict(
    states: np.ndarray,
    covariances: np.ndarray,
    probabilities: np.ndarray,
    dt: float,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predice y mezcla los modelos IMM (paso estándar de IMM)."""
    q_values, transition = model_parameters(cfg)
    n_models = len(q_values)
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / max(float(probabilities.sum()), 1e-12)
    # cbar[i] = sum_j Pi[j, i] * mu[j]
    cbar = transition.T @ probabilities
    states = np.asarray(states, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    mixed_states = np.zeros_like(states)
    mixed_covariances = np.zeros_like(covariances)
    for i in range(n_models):
        for j in range(n_models):
            weight = transition[j, i] * probabilities[j]
            if weight <= 0.0:
                continue
            mixed_states[i] += weight * states[j]
        mixed_states[i] /= max(float(cbar[i]), 1e-12)
    for i in range(n_models):
        for j in range(n_models):
            weight = transition[j, i] * probabilities[j]
            if weight <= 0.0:
                continue
            delta = states[j] - mixed_states[i]
            mixed_covariances[i] += weight * (
                covariances[j] + np.outer(delta, delta)
            )
        mixed_covariances[i] /= max(float(cbar[i]), 1e-12)
    out_states = np.zeros_like(mixed_states)
    out_covariances = np.zeros_like(mixed_covariances)
    for i, q in enumerate(q_values):
        F, Q = motion_model(dt, "constant_velocity", _with_q(cfg, q))
        out_states[i] = F @ mixed_states[i]
        out_covariances[i] = F @ mixed_covariances[i] @ F.T + Q
    return out_states, out_covariances, cbar


def update(
    states: np.ndarray,
    covariances: np.ndarray,
    probabilities: np.ndarray,
    measurement: Measurement,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Actualiza cada modelo y combina con las probabilidades IMM."""
    states = np.asarray(states, dtype=float).copy()
    covariances = np.asarray(covariances, dtype=float).copy()
    probabilities = np.asarray(probabilities, dtype=float).copy()
    n_models = len(probabilities)
    likelihoods = np.zeros(n_models, dtype=float)
    H = measurement.H
    R = measurement.R
    z = measurement.z
    for i in range(n_models):
        nu = z - H @ states[i]
        S = H @ covariances[i] @ H.T + R
        try:
            invS = np.linalg.inv(S)
            detS = float(np.linalg.det(S))
            if detS <= 0.0:
                continue
            exponent = float(nu.T @ invS @ nu)
            likelihoods[i] = float(
                np.exp(-0.5 * exponent)
                / np.sqrt((2.0 * np.pi) ** z.size * detS)
            )
        except np.linalg.LinAlgError:
            continue
        K = covariances[i] @ H.T @ invS
        states[i] = states[i] + K @ nu
        identity = np.eye(states[i].size)
        correction = identity - K @ H
        covariances[i] = (
            correction @ covariances[i] @ correction.T + K @ R @ K.T
        )
    posterior = likelihoods * probabilities
    total = float(posterior.sum())
    if total <= 0.0 or not np.isfinite(total):
        posterior = probabilities / max(float(probabilities.sum()), 1e-12)
    else:
        posterior /= total
    combined_state = np.einsum("i,ij->j", posterior, states)
    combined_covariance = np.zeros_like(covariances[0])
    for i in range(n_models):
        delta = states[i] - combined_state
        combined_covariance += posterior[i] * (
            covariances[i] + np.outer(delta, delta)
        )
    return states, covariances, posterior, combined_state, combined_covariance
