"""Entrena el clasificador de tracks real/falso leave-one-iteration-out.

Genera los tracks de `test` con la config actual sin el paso
`track_classifier` (es el último del postfiltro y solo ve tracks EKF), los
etiqueta contra el GT (real si >=20 % de sus filas cae a <=50 m horizontales de
un GT) y entrena:

- un modelo por iteración de `test`, con las otras cinco
  (`models/track_classifier_loo/<split_group>.json`), para medir sin fuga;
- un modelo con todo `test` (`models/track_classifier_integration.json`), para `eval`.

Uso: python scripts/fit_track_classifier_loo.py [-j 6]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fit_track_classifier import fit_logistic  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluate import _interpolate_on_grid  # noqa: E402
from src.tracker import run_tracker  # noqa: E402
from src.track_classifier import FEATURE_NAMES, extract_track_features  # noqa: E402


def _tracks_without_classifier(split_group: str) -> pd.DataFrame:
    base = load_config(ROOT / "config.yaml")
    data = copy.deepcopy(base.data)
    methods = [m for m in data["postfilter"]["methods"] if m != "track_classifier"]
    data["postfilter"]["methods"] = methods
    data.setdefault("selfreport", {})["enabled"] = False
    cfg = replace(base, data=data)
    detections = pd.read_parquet(cfg.interim / "detections.parquet")
    detections = detections[detections["split_group"] == split_group]
    return run_tracker(detections, cfg)


def _labels(tracks: pd.DataFrame, gt: pd.DataFrame, radius_m: float = 50.0) -> pd.Series:
    times = np.sort(tracks["ts_ms"].unique())
    matrix, _ = _interpolate_on_grid(gt, times)
    index = {int(t): i for i, t in enumerate(times)}
    rows = matrix[[index[int(t)] for t in tracks["ts_ms"]]]
    delta = rows[:, :, :2] - tracks[["n", "e"]].to_numpy(float)[:, None, :]
    distance = np.sqrt(np.nansum(delta**2, axis=2))
    distance[np.isnan(rows[:, :, 0])] = np.inf
    near = (distance.min(axis=1) if distance.shape[1] else np.full(len(tracks), np.inf)) <= radius_m
    frac = pd.Series(near, index=tracks.index).groupby([tracks["split_group"], tracks["track_id"]]).mean()
    return (frac >= 0.2).astype(float)


def _fit(features: pd.DataFrame) -> dict:
    values = features[FEATURE_NAMES].to_numpy(dtype=float)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0.0] = 1.0
    weights = fit_logistic((values - mean) / scale, features["label"].to_numpy(dtype=float))
    return {
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": weights[1:].tolist(),
        "intercept": float(weights[0]),
        "train_tracks": int(len(features)),
        "train_real": int(features["label"].sum()),
        "train_groups": sorted(features["split_group"].astype(str).unique().tolist()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=6)
    args = parser.parse_args()
    cfg = load_config(ROOT / "config.yaml")
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    groups = sorted(gt["split_group"].unique())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tracks = pd.concat(list(pool.map(_tracks_without_classifier, groups)), ignore_index=True)
    features = extract_track_features(tracks)
    labels = pd.concat(
        [_labels(tracks[tracks["split_group"] == g], gt[gt["split_group"] == g]) for g in groups]
    )
    features["label"] = [labels.get((sg, tid), 0.0) for sg, tid in zip(features["split_group"], features["track_id"])]
    out_dir = ROOT / "models" / "track_classifier_loo"
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for group in groups:
        model = _fit(features[features["split_group"] != group])
        path = out_dir / (group.replace(":", "_") + ".json")
        path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        mapping[group] = str(path.relative_to(ROOT))
    full = _fit(features)
    (ROOT / "models" / "track_classifier_integration.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    summary = features.groupby("split_group")["label"].agg(["size", "sum"]).rename(columns={"size": "tracks", "sum": "real"})
    print(summary.to_string())
    print(json.dumps({"model_path_by_split_group": mapping}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
