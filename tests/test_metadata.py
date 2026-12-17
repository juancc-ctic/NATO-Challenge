import numpy as np
import pandas as pd

from src.metadata import (
    _vote,
    build_metadata_tracks,
    canonical_band,
    canonical_model,
    canonical_protocol,
    canonical_serial,
)


def test_canonical_model_aliases():
    assert canonical_model("Mavic 3 E") == "DJI Mavic 3 Enterprise"
    assert canonical_model("Mavic 3") == "DJI Mavic 3"
    assert canonical_model(None, "Parrot") == "Parrot Anafi"
    assert canonical_model("Remote ID") is None


def test_canonical_protocol_aliases():
    assert canonical_protocol("DJI OcuSyncCCF") == "DJI Ocusyinc"
    assert canonical_protocol("sv-ocusync") == "DJI Ocusyinc"
    assert canonical_protocol("wifi") == "Wifi"
    assert canonical_protocol("Digital Video Link Type 2") == "Digital video link type 2"


def test_canonical_serial_wrapped():
    assert canonical_serial("1581F1ZNBJAB00C00MQ0") == "1ZNBJAB00C00MQ"
    assert canonical_serial("F1ZNBJAB00C00MQ0") == "1ZNBJAB00C00MQ"
    assert canonical_serial("LS9SRGNPYMQIAYS") is None


def test_canonical_band_from_frequency():
    assert canonical_band(5745.0, None) == "5725 – 5850"
    assert canonical_band(2431.5, None) == "2400 – 2483.5"
    assert canonical_band(5218.0, None) == "5150 – 5250"
    assert canonical_band(np.nan, "5.8 GHz") == "5725 – 5850"


def test_vote_ties_and_empty():
    assert _vote(["A", "A", "B"]) == "A"
    assert _vote(["A", "B"]) is None
    assert _vote([]) is None


def test_build_metadata_tracks_votes_by_time_and_position():
    tracks = pd.DataFrame(
        {
            "split_group": ["g", "g", "g"],
            "track_id": ["id_0", "id_1", "id_2"],
            "ts_ms": [0, 100, 3000],
            "n": [0.0, 0.0, 0.0],
            "e": [0.0, 0.0, 0.0],
        }
    )
    detections = pd.DataFrame(
        {
            "split_group": ["g", "g", "g", "g"],
            "ts_ms": [0, 0, 3000, 3000],
            "sensor_type": ["cyber", "cyber", "rf", "rf"],
            "class_norm": [
                "Rotary Wing UAS",
                "Rotary Wing UAS",
                "Unknown",
                "Unknown",
            ],
            "raw_n": [10.0, 10.0, np.nan, np.nan],
            "raw_e": [0.0, 0.0, np.nan, np.nan],
            "n": [np.nan, np.nan, np.nan, np.nan],
            "e": [np.nan, np.nan, np.nan, np.nan],
            "model": ["Mavic 3", "Mavic 3", None, None],
            "manufacturer": ["DJI", "DJI", None, None],
            "protocol": ["ocusync", "ocusync", "wifi", "wifi"],
            "serial_norm": [
                "1581F45TB21BR1AE03FP",
                "1581F45TB21BR1AE03FP",
                None,
                None,
            ],
            "freq_mhz": [np.nan, np.nan, 5745.0, 5745.0],
            "freq_band": [None, None, "5.8 GHz", "5.8 GHz"],
        }
    )

    sidecar = build_metadata_tracks(tracks, detections)
    values = sidecar.set_index("track_id").loc["id_0"]

    assert values["uav_model/manufacturer"] == "DJI Mavic 3"
    assert values["protocol"] == "DJI Ocusyinc"
    assert values["serial_number"] == "F45TB21BR1AE03FP"
    assert values["signal_frequency_band"] == "Unknown"
    other = sidecar.set_index("track_id").loc["id_2"]
    assert other["signal_frequency_band"] == "5725 – 5850"
    assert set(sidecar["signal_frequency_band"]) == {"5725 – 5850", "Unknown"}


def test_build_metadata_tracks_without_readings_is_unknown():
    tracks = pd.DataFrame(
        {
            "split_group": ["g"],
            "track_id": ["id_0"],
            "ts_ms": [0],
            "n": [0.0],
            "e": [0.0],
        }
    )
    detections = pd.DataFrame(
        {
            "split_group": ["g"],
            "ts_ms": [10_000],
            "sensor_type": ["cyber"],
            "class_norm": ["Rotary Wing UAS"],
            "raw_n": [0.0],
            "raw_e": [0.0],
            "n": [np.nan],
            "e": [np.nan],
            "model": ["Mavic 3"],
            "manufacturer": ["DJI"],
            "protocol": ["ocusync"],
            "serial_norm": ["F45TB21BR1AE03FP"],
            "freq_mhz": [np.nan],
            "freq_band": [None],
        }
    )

    sidecar = build_metadata_tracks(tracks, detections)

    assert sidecar.loc[0, "uav_model/manufacturer"] == "Unknown"
    assert sidecar.loc[0, "protocol"] == "Unknown"
    assert sidecar.loc[0, "serial_number"] == "Unknown"
    assert sidecar.loc[0, "signal_frequency_band"] == "Unknown"
