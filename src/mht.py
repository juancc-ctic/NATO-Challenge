"""MHT con haz de hipótesis por track (beam search).

Flujo: predicción y actualización. Cada track mantiene K hipótesis
(estado, covarianza, peso logarítmico, hits/misses). La actualización crea
hijos de fallo y de detección y poda por peso. No toca gating ni ciclo de vida.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.motion import motion_model


@dataclass
class Hypothesis:
    state: np.ndarray
    covariance: np.ndarray
    log_weight: float
    hits: int
    misses: int
    last_update_ms: int


def _subcfg(cfg: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if not cfg:
        return {}
    value = cfg.get(key, {})
    return value if isinstance(value, Mapping) else {}


def initialize(
    state: np.ndarray,
    covariance: np.ndarray,
    now_ms: int,
) -> list[Hypothesis]:
    return [Hypothesis(state.copy(), covariance.copy(), 0.0, 1, 0, int(now_ms))]


def predict(
    hypotheses: Sequence[Hypothesis],
    dt: float,
    cfg: Mapping[str, Any],
) -> list[Hypothesis]:
    method = str(_subcfg(cfg, "motion").get("model", "constant_velocity"))
    if method in {"mht", "imm"}:
        method = "constant_velocity"
    F, Q = motion_model(dt, method=method, cfg=cfg)
    return [
        Hypothesis(
            F @ hypothesis.state,
            F @ hypothesis.covariance @ F.T + Q,
            hypothesis.log_weight,
            hypothesis.hits,
            hypothesis.misses,
            hypothesis.last_update_ms,
        )
        for hypothesis in hypotheses
    ]


def update(
    hypotheses: Sequence[Hypothesis],
    records: Sequence[Mapping[str, Any]],
    valid_indices: Sequence[int],
    measurement_fn: Any,
    cfg: Mapping[str, Any],
    now_ms: int,
) -> list[Hypothesis]:
    mht_cfg = _subcfg(_subcfg(cfg, "motion"), "mht")
    pd = float(mht_cfg.get("pd", 0.9))
    clutter = float(mht_cfg.get("clutter", 1.0))
    keep = int(mht_cfg.get("max_hypotheses", 10))
    children: list[Hypothesis] = []
    log_miss = float(np.log(max(1.0 - pd, 1e-12)))
    log_detect = float(np.log(max(pd, 1e-12)))
    for hypothesis in hypotheses:
        children.append(
            Hypothesis(
                hypothesis.state.copy(),
                hypothesis.covariance.copy(),
                hypothesis.log_weight + log_miss,
                hypothesis.hits,
                hypothesis.misses + 1,
                hypothesis.last_update_ms,
            )
        )
        for index in valid_indices:
            measurement = measurement_fn(records[index], hypothesis.state)
            if measurement is None or measurement.kind != "position":
                continue
            residual = measurement.z - measurement.H @ hypothesis.state
            innovation = (
                measurement.H @ hypothesis.covariance @ measurement.H.T
                + measurement.R
            )
            try:
                inv = np.linalg.inv(innovation)
                determinant = float(np.linalg.det(innovation))
                if determinant <= 0.0:
                    continue
                exponent = float(residual.T @ inv @ residual)
                log_likelihood = (
                    -0.5 * exponent
                    - 0.5 * np.log(determinant)
                    - 0.5 * measurement.z.size * np.log(2.0 * np.pi)
                    - np.log(max(clutter, 1e-12))
                )
            except np.linalg.LinAlgError:
                continue
            gain = hypothesis.covariance @ measurement.H.T @ inv
            state = hypothesis.state + gain @ residual
            identity = np.eye(state.size)
            correction = identity - gain @ measurement.H
            covariance = (
                correction @ hypothesis.covariance @ correction.T
                + gain @ measurement.R @ gain.T
            )
            children.append(
                Hypothesis(
                    state,
                    covariance,
                    hypothesis.log_weight + log_detect + log_likelihood,
                    hypothesis.hits + 1,
                    0,
                    int(now_ms),
                )
            )
    if not children:
        return list(hypotheses)
    children.sort(key=lambda hypothesis: hypothesis.log_weight, reverse=True)
    pruned = children[:keep]
    normalizer = pruned[0].log_weight + float(
        np.log(sum(np.exp(hypothesis.log_weight - pruned[0].log_weight) for hypothesis in pruned))
    )
    for hypothesis in pruned:
        hypothesis.log_weight -= normalizer
    return pruned


def best(hypotheses: Sequence[Hypothesis]) -> Hypothesis:
    return max(hypotheses, key=lambda hypothesis: hypothesis.log_weight)
