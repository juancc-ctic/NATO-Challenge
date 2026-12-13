import pandas as pd
import pytest

from src.evaluate import evaluate


class _Cfg:
    def __init__(self, data):
        self.data = data


def _frames():
    ground_truth = pd.DataFrame(
        {
            "split_group": ["test:S1:I1"] * 2,
            "drone_key": ["d0"] * 2,
            "ts_ms": [0, 100],
            "n": [0.0, 0.0],
            "e": [0.0, 0.0],
            "u": [0.0, 0.0],
        }
    )
    tracks = pd.DataFrame(
        {
            "split_group": ["test:S1:I1"] * 2,
            "track_id": ["id_0"] * 2,
            "ts_ms": [0, 100],
            "n": [60.0, 60.0],
            "e": [0.0, 0.0],
            "u": [0.0, 0.0],
        }
    )
    return tracks, ground_truth


def test_evaluate_defaults_to_c50():
    tracks, ground_truth = _frames()
    result = evaluate(tracks, ground_truth, _Cfg({}))
    assert result["gospa"] == pytest.approx(50.0)


def test_evaluate_reads_c_from_config():
    tracks, ground_truth = _frames()
    result = evaluate(tracks, ground_truth, _Cfg({"evaluation": {"gospa_c_m": 100.0}}))
    assert result["gospa"] == pytest.approx(60.0)
