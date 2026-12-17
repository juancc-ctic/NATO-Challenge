"""Clasificador de ala por pistas del tracker y features físicas del track.

Sustituye como método primario al `wing_classifier` cinemático. Combina la media
por track de las features de ventana que ya calcula `wing_classifier` con las pistas
`sensor_class_hint`/`sensor_serial_hint` que exporta el tracker. El modelo es una
LogisticRegression tabular; el `wing_classifier` queda como legado y solo se usa en
un fallback conservador cuando el hint es inseguro.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.identify import normalize_serial
from src.wing_classifier import (
    ALTITUDE_FEATURES,
    FIXED_WING_LABEL,
    KINEMATIC_FEATURES,
    ROTARY_WING_LABEL,
    UNKNOWN_LABEL,
    classifier_config_from_options,
    extract_track_windows,
    load_model,
    load_model_types,
    map_flight_to_wing_class,
    predict_track_classes,
    wing_options,
)

HINT_CLASSES = (
    FIXED_WING_LABEL,
    ROTARY_WING_LABEL,
    UNKNOWN_LABEL,
    "UAS Transmitter",
    "Non-drone",
)
SERIAL_PREFIXES = ("F45T", "163D", "F5FH", "1ZNB", "1748", "1581", "PKYI", "8VDN", "KXW5", "PMXI")
SUMMARY_FEATURES = (
    "duration_s",
    "n_rows",
    "speed_mean",
    "speed_p95",
    "speed_max",
    "alt_mean",
    "alt_std",
    "alt_min",
    "alt_max",
    "vz_mean",
)
WING_FEATURES = tuple(KINEMATIC_FEATURES) + tuple(ALTITUDE_FEATURES)


def _hints_config(cfg: Any) -> dict[str, Any]:
    section = (cfg.data.get("classification") or {}).get("hints") or {}
    return {
        "model": str(section.get("model", "logreg")),
        "use_altitude": bool(section.get("use_altitude", True)),
        "fallback": section.get("fallback") or {},
    }


def _feature_columns(use_altitude: bool) -> tuple[list[str], list[str], list[str]]:
    summary = [
        name for name in SUMMARY_FEATURES
        if use_altitude or not name.startswith("alt_")
    ]
    wing = [
        name for name in WING_FEATURES
        if use_altitude or name not in ALTITUDE_FEATURES
    ]
    wing_mean = [f"wing_{name}_mean" for name in wing]
    hints = [f"hint_{name}" for name in HINT_CLASSES]
    serial = [f"serial_{prefix}" for prefix in SERIAL_PREFIXES] + ["has_serial"]
    return summary, wing_mean, hints + serial


def _summary_row(group: pd.DataFrame) -> dict[str, float]:
    group = group.sort_values("ts_ms")
    dt = np.diff(group.ts_ms.to_numpy(dtype=float)) / 1000.0
    dn = np.diff(group.n.to_numpy(dtype=float))
    de = np.diff(group.e.to_numpy(dtype=float))
    du = np.diff(group.u.to_numpy(dtype=float))
    ok = dt > 0
    vh = np.hypot(dn[ok], de[ok]) / dt[ok] if ok.any() else np.array([0.0])
    vz = du[ok] / dt[ok] if ok.any() else np.array([0.0])
    u = group.u.to_numpy(dtype=float)
    return {
        "duration_s": float((group.ts_ms.max() - group.ts_ms.min()) / 1000.0),
        "n_rows": float(len(group)),
        "speed_mean": float(np.mean(vh)),
        "speed_p95": float(np.percentile(vh, 95)),
        "speed_max": float(np.max(vh)),
        "alt_mean": float(np.mean(u)),
        "alt_std": float(np.std(u)),
        "alt_min": float(np.min(u)),
        "alt_max": float(np.max(u)),
        "vz_mean": float(np.mean(vz)),
    }


def _hint_row(group: pd.DataFrame) -> dict[str, float]:
    counts = group.sensor_class_hint.dropna().astype(str).value_counts()
    total = max(float(counts.sum()), 1.0)
    serials = {
        serial
        for serial in (normalize_serial(value) for value in group.sensor_serial_hint.dropna())
        if serial is not None
    }
    row = {
        f"hint_{name}": float(counts.get(name, 0)) / total
        for name in HINT_CLASSES
    }
    row["has_serial"] = float(bool(serials))
    for prefix in SERIAL_PREFIXES:
        row[f"serial_{prefix}"] = float(
            any(serial.startswith(prefix) for serial in serials)
        )
    return row


def build_track_features(
    tracks: pd.DataFrame,
    cfg: Any,
) -> pd.DataFrame:
    """Features por track: resumen, media de ventanas del wing y pistas."""
    options = _hints_config(cfg)
    use_altitude = bool(options["use_altitude"])
    summary_features, wing_mean_features, hint_features = _feature_columns(use_altitude)

    rows: list[dict[str, Any]] = []
    for (split_group, track_id), group in tracks.groupby(
        ["split_group", "track_id"], sort=False
    ):
        row: dict[str, Any] = {
            "split_group": str(split_group),
            "track_id": str(track_id),
            **_summary_row(group),
            **_hint_row(group),
        }
        rows.append(row)
    frame = pd.DataFrame(rows)

    wing_cfg = classifier_config_from_options(
        cfg.interim / "ground_truth.parquet", cfg.path, wing_options(cfg)
    )
    windows = extract_track_windows(tracks, wing_cfg)
    if not windows.empty:
        wing_columns = [
            name for name in WING_FEATURES
            if use_altitude or name not in ALTITUDE_FEATURES
        ]
        grouped = (
            windows.groupby(["split_group", "track_id"], sort=False)[wing_columns]
            .mean()
            .rename(columns=lambda name: f"wing_{name}_mean")
            .reset_index()
        )
        grouped["n_windows"] = (
            windows.groupby(["split_group", "track_id"], sort=False)
            .size()
            .rename("n_windows")
            .reset_index(drop=True)
        )
        frame = frame.merge(grouped, on=["split_group", "track_id"], how="left")
    if "n_windows" not in frame:
        frame["n_windows"] = 0
    frame["n_windows"] = frame["n_windows"].fillna(0).astype(int)

    expected = summary_features + wing_mean_features + hint_features
    for column in expected:
        if column not in frame:
            frame[column] = np.nan
    return frame[
        ["split_group", "track_id", "n_windows", *expected]
    ]


def _labeled_tracks(
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: Any,
) -> pd.DataFrame:
    """Tracks de test con GT asignado (≥5 puntos a ≤50 m) y clase de ala."""
    gt = ground_truth.copy()
    if "split" in gt.columns:
        gt = gt[gt.split == "test"]
    track_rows = tracks[["split_group", "track_id", "ts_ms", "n", "e"]]
    gt_rows = gt[["split_group", "drone_key", "model_norm", "model_raw", "ts_ms", "n", "e"]]
    matched = gt_rows.merge(track_rows, on=["split_group", "ts_ms"], suffixes=("_g", "_t"))
    matched["dist"] = np.hypot(matched.n_g - matched.n_t, matched.e_g - matched.e_t)
    matched = matched[matched.dist <= 50.0]
    counts = (
        matched.groupby(["split_group", "track_id", "drone_key"])
        .size()
        .rename("n_match")
        .reset_index()
    )
    best = (
        counts.sort_values(["split_group", "track_id", "n_match"], ascending=False)
        .drop_duplicates(["split_group", "track_id"])
    )
    best = best[best.n_match >= 5]
    meta = gt[["split_group", "drone_key", "model_norm", "model_raw"]].drop_duplicates()
    best = best.merge(meta, on=["split_group", "drone_key"], how="left")
    model_types = load_model_types(cfg.path)
    best["gt_wing"] = best.apply(
        lambda row: map_flight_to_wing_class(row, model_types), axis=1
    )
    best = best[best.gt_wing.isin((FIXED_WING_LABEL, ROTARY_WING_LABEL))]

    features = build_track_features(tracks, cfg)
    return best.merge(
        features, on=["split_group", "track_id"], how="inner"
    )


def _make_pipeline(model_name: str) -> Pipeline:
    if model_name == "logreg":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )
    if model_name == "extratrees":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        random_state=0,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
    if model_name == "randomforest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        random_state=0,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
    raise ValueError(
        f"Modelo de hints no soportado: {model_name}. Usa logreg, extratrees o randomforest."
    )


def _oof_accuracy(
    frame: pd.DataFrame,
    feature_columns: list[str],
    model_name: str,
) -> float:
    X = frame[feature_columns].to_numpy(dtype=float)
    y = (frame.gt_wing == FIXED_WING_LABEL).astype(int).to_numpy()
    groups = frame.split_group.to_numpy()
    proba = cross_val_predict(
        _make_pipeline(model_name),
        X,
        y,
        groups=groups,
        cv=LeaveOneGroupOut(),
        method="predict_proba",
    )[:, 1]
    prediction = np.where(proba >= 0.5, FIXED_WING_LABEL, ROTARY_WING_LABEL)
    return float(np.mean(prediction == frame.gt_wing))


def train_hint_model(frame: pd.DataFrame, cfg: Any) -> dict[str, Any]:
    """Valida LOIO y ajusta el modelo final de clasificación por pistas."""
    options = _hints_config(cfg)
    model_name = str(options["model"])
    use_altitude = bool(options["use_altitude"])
    summary, wing_mean, hint = _feature_columns(use_altitude)
    feature_columns = summary + wing_mean + hint
    accuracy = _oof_accuracy(frame, feature_columns, model_name)
    pipeline = _make_pipeline(model_name)
    pipeline.fit(
        frame[feature_columns].to_numpy(dtype=float),
        (frame.gt_wing == FIXED_WING_LABEL).astype(int),
    )
    return {
        "model_name": model_name,
        "feature_names": feature_columns,
        "pipeline": pipeline,
        "validation": {
            "accuracy": accuracy,
            "n_tracks": int(len(frame)),
            "n_groups": int(frame.split_group.nunique()),
        },
    }


def _fallback_config(cfg: Any) -> dict[str, Any]:
    section = _hints_config(cfg)["fallback"]
    return {
        "enabled": bool(section.get("enabled", True)),
        "min_hint_confidence": float(section.get("min_hint_confidence", 0.7)),
        "min_wing_confidence": float(section.get("min_wing_confidence", 0.7)),
    }


def _wing_predictions(tracks: pd.DataFrame, cfg: Any) -> pd.DataFrame | None:
    fallback = _fallback_config(cfg)
    if not fallback["enabled"]:
        return None
    options = wing_options(cfg)
    model_path = Path(str(options["model_path"]))
    if not model_path.is_absolute():
        model_path = cfg.root / model_path
    if not model_path.exists():
        return None
    payload = load_model(model_path)
    wing_cfg = classifier_config_from_options(
        cfg.interim / "ground_truth.parquet", cfg.path, options
    )
    return predict_track_classes(
        tracks,
        payload,
        wing_cfg,
        threshold=float(options["threshold"]),
        aggregate=str(options["aggregate"]),
    )


def predict_hint_classes(
    tracks: pd.DataFrame,
    payload: dict[str, Any],
    cfg: Any,
    wing_predictions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predice la clase de ala y aplica el fallback conservador al wing."""
    features = build_track_features(tracks, cfg)
    feature_columns = list(payload["feature_names"])
    proba = payload["pipeline"].predict_proba(
        features[feature_columns].to_numpy(dtype=float)
    )[:, 1]
    prediction = np.where(proba >= 0.5, FIXED_WING_LABEL, ROTARY_WING_LABEL)
    confidence = np.maximum(proba, 1.0 - proba)
    output = features[["split_group", "track_id", "n_windows"]].copy()
    output["classification"] = prediction
    output["classification_confidence"] = confidence
    output["p_fw"] = proba
    output["classification_source"] = "hints"

    fallback = _fallback_config(cfg)
    if fallback["enabled"] and wing_predictions is not None:
        output = output.merge(
            wing_predictions[
                ["split_group", "track_id", "classification", "classification_confidence"]
            ].rename(
                columns={
                    "classification": "wing_classification",
                    "classification_confidence": "wing_confidence",
                }
            ),
            on=["split_group", "track_id"],
            how="left",
        )
        use_wing = (
            (output.classification_confidence < fallback["min_hint_confidence"])
            & (output.wing_confidence >= fallback["min_wing_confidence"])
            & (output.wing_classification != UNKNOWN_LABEL)
        )
        output.loc[use_wing, "classification"] = output.loc[use_wing, "wing_classification"]
        output.loc[use_wing, "classification_confidence"] = output.loc[use_wing, "wing_confidence"]
        output.loc[use_wing, "classification_source"] = "wing_fallback"
        output = output.drop(columns=["wing_classification", "wing_confidence"])
    return output[
        [
            "split_group",
            "track_id",
            "classification",
            "classification_confidence",
            "n_windows",
            "p_fw",
            "classification_source",
        ]
    ]


def run_hint_classification(cfg: Any) -> dict[str, Any]:
    """Entrena el modelo de pistas y escribe `reports/classification.parquet`."""
    tracks = pd.read_parquet(cfg.reports / "tracks.parquet")
    ground_truth = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    labeled = _labeled_tracks(tracks, ground_truth, cfg)
    if labeled.empty or labeled.gt_wing.nunique() < 2:
        raise RuntimeError("No hay tracks de test suficientes para el clasificador de pistas.")
    payload = train_hint_model(labeled, cfg)
    wing_predictions = _wing_predictions(tracks, cfg)
    sidecar = predict_hint_classes(tracks, payload, cfg, wing_predictions)
    output = cfg.reports / "classification.parquet"
    sidecar.to_parquet(output, index=False)

    counts = sidecar.classification.value_counts().to_dict()
    sources = sidecar.classification_source.value_counts().to_dict()
    return {
        "output": str(output),
        "method": "hints",
        "model": payload["model_name"],
        "features": len(payload["feature_names"]),
        "validation": payload["validation"],
        "tracks": int(len(sidecar)),
        "classification": {str(key): int(value) for key, value in counts.items()},
        "sources": {str(key): int(value) for key, value in sources.items()},
    }
