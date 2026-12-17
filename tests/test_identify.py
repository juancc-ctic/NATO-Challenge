from pathlib import Path

import pandas as pd

from src.identify import (
    FRIENDLY_LABEL,
    HOSTILE_LABEL,
    UNKNOWN_LABEL,
    IdentifyConfig,
    _canonicalize_serial,
    _same_physical_serial,
    identify_tracks,
)


def _cfg(min_votes: int = 1) -> IdentifyConfig:
    return IdentifyConfig(
        classification_path=Path("unused"),
        tracks_path=Path("unused"),
        friendly_path=Path("unused"),
        output_path=Path("unused"),
        min_votes=min_votes,
    )


def _frames(serial_hints, classes):
    tracks = pd.DataFrame(
        {
            "split_group": ["eval:S1:I1"] * len(serial_hints),
            "track_id": [f"id_{index}" for index in range(len(serial_hints))],
            "ts_ms": [index * 1000 for index in range(len(serial_hints))],
            "sensor_serial_hint": serial_hints,
        }
    )
    classification = pd.DataFrame(
        {
            "split_group": ["eval:S1:I1"] * len(classes),
            "track_id": [f"id_{index}" for index in range(len(classes))],
            "classification": classes,
        }
    )
    return tracks, classification


def test_same_physical_serial_matches_wrapped_remote_id():
    assert _same_physical_serial("F1ZNBJAB00C00MQ0", "1ZNBJAB00C00MQ")
    assert _same_physical_serial("1581F1ZNBJAB00C00MQ0", "1ZNBJAB00C00MQ")


def test_canonicalize_wrapped_serial_uses_friendly_key():
    friendly = {"1ZNBJAB00C00MQ"}
    assert _canonicalize_serial("F1ZNBJAB00C00MQ0", friendly, friendly) == "1ZNBJAB00C00MQ"
    assert _canonicalize_serial("1581F1ZNBJAB00C00MQ0", friendly, friendly) == "1ZNBJAB00C00MQ"


def test_identify_wrapped_friendly_and_unlisted_drone():
    tracks, classification = _frames(
        ["F1ZNBJAB00C00MQ0", "F5FHD233M00DEYG6", None],
        ["Rotary Wing UAS", "Rotary Wing UAS", "Rotary Wing UAS"],
    )
    result, _ = identify_tracks(
        classification,
        tracks,
        {"eval:S1:I1": {"1ZNBJAB00C00MQ"}},
        _cfg(),
    )
    identity = dict(zip(result["track_id"], result["identity"]))
    assert identity == {
        "id_0": FRIENDLY_LABEL,
        "id_1": HOSTILE_LABEL,
        "id_2": UNKNOWN_LABEL,
    }


def test_identify_never_hostile_for_unknown_class():
    tracks, classification = _frames(
        ["F5FHD233M00DEYG6"],
        ["Unknown"],
    )
    result, _ = identify_tracks(
        classification,
        tracks,
        {"eval:S1:I1": {"1ZNBJAB00C00MQ"}},
        _cfg(),
    )
    assert result.loc[0, "identity"] == UNKNOWN_LABEL
    assert result.loc[0, "identity_reason"] == "not_drone_class"


def test_identify_without_friendly_list_is_unknown():
    tracks, classification = _frames(
        ["F5FHD233M00DEYG6"],
        ["Rotary Wing UAS"],
    )
    result, _ = identify_tracks(classification, tracks, {}, _cfg())
    assert result.loc[0, "identity"] == UNKNOWN_LABEL
    assert result.loc[0, "identity_reason"] == "no_friendly_list_for_group"
