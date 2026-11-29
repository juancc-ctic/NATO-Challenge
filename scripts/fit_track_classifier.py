"""Entrena el clasificador de tracks real/falso con todo `test`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import load_config
from src.evaluate import _build_ground_truth, _interpolate_ground_truth
from src.track_classifier import FEATURE_NAMES, extract_track_features

ROOT = Path(__file__).resolve().parents[1]


def near_fraction(track: pd.DataFrame, gt: pd.DataFrame) -> float:
    if gt.empty:
        return 0.0
    ground_truth = _build_ground_truth(gt)
    near: list[bool] = []
    for _, row in track.iterrows():
        keys, positions = _interpolate_ground_truth(ground_truth, int(row["ts_ms"]))
        if not keys:
            continue
        distances = np.linalg.norm(
            positions[:, :2] - np.array([row["n"], row["e"]])[None, :], axis=1
        )
        near.append(float(distances.min()) <= 50.0)
    return float(np.mean(near)) if near else 0.0


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    n = len(y)
    xb = np.column_stack([np.ones(n), x])
    positives = max(int(y.sum()), 1)
    negatives = max(n - positives, 1)
    weights = np.where(y > 0, n / (2.0 * positives), n / (2.0 * negatives))

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        probabilities = sigmoid(xb @ w)
        loss = -np.sum(
            weights
            * (y * np.log(probabilities + 1e-9) + (1.0 - y) * np.log(1.0 - probabilities + 1e-9))
        )
        loss += l2 * np.sum(w[1:] ** 2)
        gradient = xb.T @ (weights * (probabilities - y))
        gradient[1:] += 2.0 * l2 * w[1:]
        return float(loss), gradient

    result = minimize(
        objective,
        np.zeros(xb.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000},
    )
    return result.x


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    tracks = pd.read_parquet(cfg.reports / "tracks.parquet")
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    features = extract_track_features(tracks)
    labels: list[float] = []
    for _, row in features.iterrows():
        track = tracks[
            (tracks["split_group"] == row["split_group"])
            & (tracks["track_id"] == row["track_id"])
        ]
        group_gt = gt[gt["split_group"] == row["split_group"]]
        labels.append(float(near_fraction(track, group_gt) >= 0.2))
    features["label"] = labels
    values = features[FEATURE_NAMES].to_numpy(dtype=float)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0.0] = 1.0
    scaled = (values - mean) / scale
    weights = fit_logistic(scaled, features["label"].to_numpy(dtype=float))
    model = {
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": weights[1:].tolist(),
        "intercept": float(weights[0]),
        "threshold": 0.3,
        "train_tracks": int(len(features)),
        "train_real": int(features["label"].sum()),
    }
    output = ROOT / "models" / "track_classifier.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(json.dumps(model, indent=2))
    print("saved", output)


if __name__ == "__main__":
    main()
