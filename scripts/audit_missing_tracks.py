"""Audita si los GT sin track vienen de falta de detección o de iniciación."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.prefilter import preprocess_detections
from src.tracker import _apply_latency_offsets

ROOT = Path(__file__).resolve().parents[1]
TOL_MS = 500
GATE_M = 50.0


def nearest_within(
    row: pd.Series,
    frame: pd.DataFrame,
    time_tol_ms: int,
) -> float:
    if frame.empty:
        return np.inf
    times = frame["ts_ms"].to_numpy(dtype=np.int64)
    index = int(np.searchsorted(times, int(row["ts_ms"])))
    best = np.inf
    for j in range(max(0, index - 20), min(len(frame), index + 20)):
        if abs(int(times[j]) - int(row["ts_ms"])) > time_tol_ms:
            continue
        distance = float(
            np.hypot(
                float(frame["n"].iloc[j]) - float(row["n"]),
                float(frame["e"].iloc[j]) - float(row["e"]),
            )
        )
        best = min(best, distance)
    return best


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    detections = pd.read_parquet(cfg.interim / "detections.parquet")
    detections = preprocess_detections(
        detections,
        cfg.data["tracker"] | {"prefilter": cfg.data["prefilter"]},
    )
    detections = _apply_latency_offsets(detections, cfg.data["tracker"])
    detections = detections[detections["has_position"].astype(bool)]
    tracks = pd.read_parquet(cfg.reports / "tracks.parquet")
    ground_truth = pd.read_parquet(cfg.interim / "ground_truth.parquet")

    rows = []
    for split_group, group_gt in ground_truth.groupby("split_group"):
        group_det = detections[detections["split_group"] == split_group].sort_values("ts_ms")
        group_tracks = tracks[tracks["split_group"] == split_group].sort_values("ts_ms")
        for _, row in group_gt.iterrows():
            det_distance = nearest_within(row, group_det, TOL_MS)
            track_distance = nearest_within(row, group_tracks, TOL_MS)
            rows.append(
                {
                    "split_group": split_group,
                    "drone_key": row["drone_key"],
                    "ts_ms": int(row["ts_ms"]),
                    "has_detection": det_distance <= GATE_M,
                    "has_track": track_distance <= GATE_M,
                }
            )
    audit = pd.DataFrame(rows)
    audit["category"] = np.where(
        audit["has_track"],
        "track",
        np.where(audit["has_detection"], "det_no_track", "no_detection"),
    )
    summary = (
        audit.groupby("split_group")["category"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["track", "det_no_track", "no_detection"], fill_value=0)
    )
    summary["total"] = summary.sum(axis=1)
    print(summary.to_string())
    print("\nTotal")
    print(summary.sum().to_string())
    print("\nUnique GT drones")
    drones = (
        audit.groupby(["split_group", "drone_key"])["category"]
        .agg(lambda values: "track" if "track" in set(values) else ("det_no_track" if "det_no_track" in set(values) else "no_detection"))
        .reset_index()
    )
    print(drones["category"].value_counts().to_string())
    print(drones.groupby(["split_group", "category"]).size().unstack(fill_value=0).to_string())
    output = cfg.reports / "missing_tracks_audit.csv"
    audit.to_csv(output, index=False)
    drones.to_csv(cfg.reports / "missing_tracks_drones.csv", index=False)
    print("\nsaved", output)


if __name__ == "__main__":
    main()
