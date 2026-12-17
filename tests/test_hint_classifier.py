import types
from pathlib import Path

import numpy as np
import pandas as pd

from src.hint_classifier import (
    FIXED_WING_LABEL,
    ROTARY_WING_LABEL,
    build_track_features,
    predict_hint_classes,
    train_hint_model,
)


def _cfg():
    return types.SimpleNamespace(
        data={
            "classification": {
                "hints": {
                    "model": "logreg",
                    "use_altitude": True,
                    "fallback": {"enabled": False},
                }
            }
        },
        interim=Path("unused"),
        path=Path("unused"),
        root=Path("."),
    )


def _tracks():
    rows = []
    for group_index in range(6):
        for track_index, hint in enumerate((FIXED_WING_LABEL, ROTARY_WING_LABEL)):
            split_group = f"test:S{group_index}"
            track_id = f"id_{track_index}"
            for step in range(120):
                rows.append(
                    {
                        "split_group": split_group,
                        "track_id": track_id,
                        "ts_ms": step * 1000,
                        "n": float(step) * (10.0 if hint == FIXED_WING_LABEL else 1.0),
                        "e": float(step) * 0.5,
                        "u": 100.0 + 20.0 * np.sin(step / 10.0),
                        "sensor_class_hint": hint,
                        "sensor_serial_hint": (
                            "F45TB21BR1AE03FP" if hint == FIXED_WING_LABEL else None
                        ),
                    }
                )
    return pd.DataFrame(rows)


def test_build_track_features_has_hint_fractions_and_serial_flags():
    tracks = _tracks()
    features = build_track_features(tracks, _cfg())
    assert len(features) == 12
    assert "hint_Fixed Wing UAS" in features.columns
    assert "hint_Rotary Wing UAS" in features.columns
    assert "serial_F45T" in features.columns
    assert "wing_vh_p50_mean" in features.columns
    fixed = features[features.track_id == "id_0"].iloc[0]
    assert fixed["hint_Fixed Wing UAS"] == 1.0
    assert fixed["serial_F45T"] == 1.0
    assert fixed["has_serial"] == 1.0


def test_train_and_predict_hint_model():
    tracks = _tracks()
    features = build_track_features(tracks, _cfg())
    labels = []
    for _, row in features.iterrows():
        labels.append(
            FIXED_WING_LABEL if row.track_id == "id_0" else ROTARY_WING_LABEL
        )
    features["gt_wing"] = labels
    payload = train_hint_model(features, _cfg())
    sidecar = predict_hint_classes(tracks, payload, _cfg())
    assert len(sidecar) == 12
    assert set(sidecar["classification"]) <= {FIXED_WING_LABEL, ROTARY_WING_LABEL}
    assert (sidecar["classification_source"] == "hints").all()
    assert sidecar.loc[sidecar.track_id == "id_0", "classification"].eq(FIXED_WING_LABEL).all()
    assert sidecar.loc[sidecar.track_id == "id_1", "classification"].eq(ROTARY_WING_LABEL).all()
