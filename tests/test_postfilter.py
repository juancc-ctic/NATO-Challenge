import pandas as pd

from src.postfilter import postprocess_tracks


def _tracks() -> pd.DataFrame:
    rows = []
    for index in range(11):
        rows.append(
            {
                "split_group": "test:S1:I1",
                "ts_ms": 1000 + index * 100,
                "track_id": "id_0",
                "n": float(index) + float(index % 3),
                "e": float(index % 2),
                "u": 50.0,
                "C_nn": 1.0,
                "C_ne": 0.0,
                "C_nu": 0.0,
                "C_ee": 1.0,
                "C_eu": 0.0,
                "C_uu": 1.0,
                "status": "confirmed",
                "hits": index,
                "misses": 0,
                "age": index,
                "last_update_ms": 1000 + index * 100,
                "sensor_class_hint": "Rotary Wing UAS",
                "sensor_serial_hint": None,
                "classification": "Unknown",
                "classification_confidence": 0.0,
                "identity": "Unknown",
            }
        )
    return pd.DataFrame(rows)


def test_top_k_keeps_one_track_per_timestamp():
    tracks = _tracks()
    output = postprocess_tracks(
        tracks,
        {
            "postfilter": {
                "methods": ["top_k"],
                "top_k": {"enabled": True, "k": 1, "min_prob": 0.0},
                "track_classifier": {
                    "model_path": "models/track_classifier_integration.json"
                },
            }
        },
        100,
    )
    assert len(output) == len(tracks)
    assert output["track_id"].nunique() == 1
    assert "track_prob" not in output.columns
