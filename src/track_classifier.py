"""Clasificador de tracks real/falso para el postfiltro.

Extrae features por track, aplica una regresión logística entrenada en `test` y
devuelve la probabilidad de que el track sea real. No asigna clase ni identidad:
solo decide si el track se conserva o se elimina.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURE_NAMES = [
    "n_rows",
    "duration_s",
    "hits",
    "misses",
    "age",
    "confirmed_frac",
    "coast_frac",
    "tentative_frac",
    "class_fixed",
    "class_rotary",
    "alt_med_abs",
    "alt_max_abs",
    "alt_std",
    "speed_med",
    "speed_p90",
    "speed_max",
    "cov_trace_med",
    "n_gaps",
]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def extract_track_features(tracks: pd.DataFrame) -> pd.DataFrame:
    """[postfiltro] Features agregadas por `split_group` y `track_id`."""
    rows: list[dict[str, Any]] = []
    for (split_group, track_id), group in tracks.groupby(
        ["split_group", "track_id"], sort=False
    ):
        group = group.sort_values("ts_ms")
        ts = group["ts_ms"].to_numpy(dtype=np.int64)
        pos = group[["n", "e", "u"]].to_numpy(dtype=float)
        dt = np.diff(ts) / 1000.0
        vel = np.diff(pos, axis=0) / np.clip(dt[:, None], 1e-3, None)
        speed = np.linalg.norm(vel, axis=1) if len(vel) else np.array([0.0])
        cov = group[["C_nn", "C_ee", "C_uu"]].to_numpy(dtype=float).sum(axis=1)
        status = group["status"].astype(str)
        class_values = group["sensor_class_hint"].dropna().astype(str)
        class_hint = class_values.iloc[-1] if len(class_values) else "Unknown"
        rows.append(
            {
                "split_group": split_group,
                "track_id": track_id,
                "n_rows": float(len(group)),
                "duration_s": float((ts[-1] - ts[0]) / 1000.0) if len(ts) > 1 else 0.0,
                "hits": float(group["hits"].max()),
                "misses": float(group["misses"].max()),
                "age": float(group["age"].max()),
                "confirmed_frac": float((status == "confirmed").mean()),
                "coast_frac": float((status == "coast").mean()),
                "tentative_frac": float((status == "tentative").mean()),
                "class_fixed": float(class_hint == "Fixed Wing UAS"),
                "class_rotary": float(class_hint == "Rotary Wing UAS"),
                "alt_med_abs": float(np.median(np.abs(pos[:, 2]))),
                "alt_max_abs": float(np.max(np.abs(pos[:, 2]))),
                "alt_std": float(np.std(pos[:, 2])),
                "speed_med": float(np.median(speed)),
                "speed_p90": float(np.quantile(speed, 0.9)),
                "speed_max": float(np.max(speed)),
                "cov_trace_med": float(np.median(cov)),
                "n_gaps": float(np.sum(dt > 0.2)),
            }
        )
    return pd.DataFrame(rows)


def load_model(path: str | Path) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    with open(model_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def predict_proba(features: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    columns = list(model["feature_names"])
    values = features[columns].to_numpy(dtype=float)
    mean = np.asarray(model["mean"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    coef = np.asarray(model["coef"], dtype=float)
    scaled = (values - mean) / np.where(scale == 0.0, 1.0, scale)
    return _sigmoid(scaled @ coef + float(model["intercept"]))
