"""Barrido del postfiltro sobre tracks ya remuestreados.

Construye una vez los tracks base (tracker sin postfiltro, sin selfreport), guarda
las detecciones para los tracks cyber/RF y aplica cientos de configuraciones de
postfiltro en paralelo. No reescribe ETL, evaluate ni submit.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config, load_config  # noqa: E402
from src.evaluate import evaluate_group  # noqa: E402
from src.postfilter import postprocess_tracks  # noqa: E402
from src.selfreport import build_selfreport_tracks, merge_selfreport  # noqa: E402
from src.tracker import _renumber_track_ids, run_tracker  # noqa: E402

_BASE: dict[str, pd.DataFrame] = {}
_OWN: dict[str, pd.DataFrame] = {}
_GT: dict[str, pd.DataFrame] = {}
_POST: dict = {}
_ROOT: str = ""
_GRID_MS: int = 100
_CUTS = (20.0, 30.0, 50.0)


def _cfg_with(cfg: Config, overrides: dict) -> Config:
    data = copy.deepcopy(cfg.data)
    for key, value in overrides.items():
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(
        path=cfg.path,
        root=cfg.root,
        raw_test=cfg.raw_test,
        raw_eval=cfg.raw_eval,
        interim=cfg.interim,
        reports=cfg.reports,
        out=cfg.out,
        data=data,
    )


def build_base() -> None:
    cfg = load_config(ROOT / "config.yaml")
    det = pd.read_parquet(cfg.interim / "detections.parquet")
    det = det[det["split"] == "test"]
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    gt = gt[gt["split"] == "test"]
    base_cfg = _cfg_with(
        cfg,
        {
            "postfilter.methods": [],
            "selfreport.enabled": False,
            "tracker.output_tentative": False,
        },
    )
    out = ROOT / "reports" / "ceiling" / "postfilter_base"
    out.mkdir(parents=True, exist_ok=True)
    for group in sorted(gt["split_group"].unique()):
        started = time.time()
        det_group = det[det["split_group"] == group]
        base = run_tracker(det_group, base_cfg)
        tracker_cfg = {
            "selfreport": base_cfg.data.get("selfreport", {}),
            "_root": str(base_cfg.root),
        }
        own = build_selfreport_tracks(det_group, tracker_cfg, 100)
        base.to_parquet(out / f"{group.replace(':', '_')}_base.parquet", index=False)
        own.to_parquet(out / f"{group.replace(':', '_')}_own.parquet", index=False)
        gt[gt["split_group"] == group].to_parquet(
            out / f"{group.replace(':', '_')}_gt.parquet", index=False
        )
        print(group, "base", len(base), "own", len(own), "%.1fs" % (time.time() - started), flush=True)


def _load_base() -> None:
    cfg = load_config(ROOT / "config.yaml")
    out = ROOT / "reports" / "ceiling" / "postfilter_base"
    for path in sorted(out.glob("*_base.parquet")):
        name = path.name[: -len("_base.parquet")]
        group = name.replace("_", ":", 2)
        _BASE[group] = pd.read_parquet(path)
        _OWN[group] = pd.read_parquet(out / f"{name}_own.parquet")
        _GT[group] = pd.read_parquet(out / f"{name}_gt.parquet")
    global _POST, _ROOT, _GRID_MS
    _POST = copy.deepcopy(cfg.data.get("postfilter", {}))
    _ROOT = str(cfg.root)
    _GRID_MS = int(cfg.data.get("submission", {}).get("grid_ms", 100))


def _sample(rng: random.Random) -> dict:
    cfg = copy.deepcopy(_POST)
    methods: list[str] = []
    if rng.random() < 0.95:
        methods.append("tube_merge")
        cfg["tube_merge"] = {
            "radius_m": rng.choice([10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0]),
            "min_overlap_ratio": rng.choice([0.5, 0.6, 0.7, 0.8, 0.9, 0.95]),
            "min_time_overlap_s": rng.choice([0.5, 1.0, 2.0, 3.0, 5.0]),
            "min_points": rng.choice([2, 3, 5, 8]),
            "keep": rng.choice(["longest", "hits", "lower_sigma"]),
        }
    if rng.random() < 0.8:
        method = rng.choice(["stitch_fragments", "stitch_global"])
        methods.append(method)
        cfg[method] = {
            "max_gap_s": rng.choice([1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0]),
            "max_jump_m": rng.choice([25.0, 50.0, 100.0, 200.0, 500.0, 1000.0]),
            "max_predicted_jump_m": rng.choice([25.0, 50.0, 100.0, 200.0, 500.0]),
            "max_mean_speed_mps": rng.choice([10.0, 20.0, 30.0, 45.0, 60.0]),
            "max_heading_diff_deg": rng.choice([30.0, 45.0, 60.0, 90.0, 120.0]),
            "max_speed_diff_mps": rng.choice([5.0, 10.0, 20.0, 40.0]),
            "min_points": rng.choice([2, 3, 5]),
        }
        if method == "stitch_fragments":
            cfg[method]["ambiguity_ratio"] = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9])
            cfg[method]["one_to_one"] = rng.choice([True, False])
    if rng.random() < 0.6:
        methods.append("rescue_short")
        cfg["rescue_short"] = {
            "radius_m": rng.choice([25.0, 50.0, 75.0, 100.0, 150.0]),
            "min_overlap_ratio": rng.choice([0.3, 0.5, 0.7, 0.9]),
            "long_min_points": rng.choice([5, 10, 20]),
            "short_max_points": rng.choice([5, 10, 20]),
            "min_points": 1,
        }
    if rng.random() < 0.5:
        methods.append("fill_gaps")
        cfg["max_gap_ms"] = rng.choice([500, 1000, 2000, 5000])
    if rng.random() < 0.6:
        methods.append("moving_average")
        cfg["smooth_window"] = rng.choice([1, 3, 5, 7, 9])
    if rng.random() < 0.5:
        methods.append("plausibility")
        cfg["max_speed_mps"] = rng.choice([45.0, 60.0, 90.0, 120.0, 180.0])
    if rng.random() < 0.6:
        methods.append("small_track_prune")
        cfg["small_track_prune"] = {
            "min_contour_m": rng.choice([100.0, 250.0, 500.0, 1000.0]),
            "neighbor_min_contour_m": rng.choice([500.0, 1000.0, 2000.0]),
            "neighbor_radius_m": rng.choice([50.0, 100.0, 200.0]),
            "min_points": 2,
        }
    if rng.random() < 0.85:
        methods.append("altitude")
        cfg["altitude"] = {
            "min_median_alt_m": rng.choice([0.0, 15.0, 30.0, 50.0]),
            "max_median_alt_m": rng.choice([200.0, 300.0, 500.0, 1000.0]),
        }
    cfg["methods"] = methods
    return cfg


def _evaluate_one(args: tuple[int, dict]) -> dict:
    index, postfilter_cfg = args
    row = {"variant": f"pf{index:04d}", "methods": "|".join(postfilter_cfg.get("methods", [])), "params": json.dumps(postfilter_cfg, sort_keys=True)}
    tracker_cfg = {"postfilter": postfilter_cfg, "_root": _ROOT}
    tracks = []
    values = {c: {"gospa": [], "recall": [], "false": []} for c in _CUTS}
    for group, base in _BASE.items():
        filtered = postprocess_tracks(base, tracker_cfg, _GRID_MS)
        if not _OWN[group].empty:
            filtered = merge_selfreport(filtered, _OWN[group], {"selfreport": {"absorb_radius_m": 50.0, "absorb_track_ratio": 0.5}})
        filtered = _renumber_track_ids(filtered)
        tracks.append(filtered)
        for c in _CUTS:
            metrics = evaluate_group(filtered, _GT[group], c, 2.0, 50.0)
            values[c]["gospa"].append(metrics["gospa"])
            values[c]["recall"].append(metrics["recall"])
            values[c]["false"].append(metrics["false_per_ts"])
    for c in _CUTS:
        row[f"gospa_c{int(c)}"] = float(np.mean(values[c]["gospa"]))
        row[f"recall_c{int(c)}"] = float(np.mean(values[c]["recall"]))
        row[f"false_c{int(c)}"] = float(np.mean(values[c]["false"]))
    row["n_tracks"] = int(sum(t["track_id"].nunique() for t in tracks))
    return row


def sweep(n: int, jobs: int, out: Path, seed: int) -> None:
    rng = random.Random(seed)
    configs = [_sample(rng) for _ in range(n)]
    started = time.time()
    rows = []
    with mp.Pool(jobs) as pool:
        for row in pool.imap_unordered(_evaluate_one, list(enumerate(configs)), chunksize=4):
            rows.append(row)
            if len(rows) % 50 == 0:
                print("done", len(rows), "%.1fs" % (time.time() - started), flush=True)
    frame = pd.DataFrame(rows).sort_values("gospa_c50")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(frame.head(20).to_string())
    print("MEAN", frame[["gospa_c20", "gospa_c30", "gospa_c50", "recall_c50", "false_c50", "n_tracks"]].mean().to_dict())


def _set(cfg: dict, dotted: str, value: object) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _base_postfilter() -> dict:
    cfg = copy.deepcopy(_POST)
    cfg["methods"] = ["tube_merge", "stitch_fragments", "small_track_prune", "altitude"]
    cfg["track_classifier"] = dict(cfg.get("track_classifier", {}), enabled=False)
    return cfg


PARAMS = {
    "tube_merge.radius_m": [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0],
    "tube_merge.min_overlap_ratio": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    "tube_merge.min_time_overlap_s": [0.5, 1.0, 2.0, 3.0, 5.0],
    "tube_merge.min_points": [2, 3, 5, 8],
    "tube_merge.keep": ["longest", "hits", "lower_sigma"],
    "stitch_fragments.max_gap_s": [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0],
    "stitch_fragments.max_jump_m": [25.0, 50.0, 100.0, 200.0, 500.0, 1000.0],
    "stitch_fragments.max_predicted_jump_m": [25.0, 50.0, 100.0, 200.0, 500.0],
    "stitch_fragments.max_mean_speed_mps": [10.0, 20.0, 30.0, 45.0, 60.0],
    "stitch_fragments.max_heading_diff_deg": [30.0, 45.0, 60.0, 90.0, 120.0],
    "stitch_fragments.max_speed_diff_mps": [5.0, 10.0, 20.0, 40.0],
    "stitch_fragments.ambiguity_ratio": [0.5, 0.6, 0.7, 0.8, 0.9],
    "stitch_fragments.one_to_one": [True, False],
    "small_track_prune.min_contour_m": [100.0, 250.0, 500.0, 1000.0],
    "small_track_prune.neighbor_min_contour_m": [500.0, 1000.0, 2000.0],
    "small_track_prune.neighbor_radius_m": [50.0, 100.0, 200.0],
    "altitude.min_median_alt_m": [0.0, 15.0, 30.0, 50.0],
    "altitude.max_median_alt_m": [200.0, 300.0, 500.0, 1000.0],
    "rescue_short.radius_m": [25.0, 50.0, 75.0, 100.0, 150.0],
    "rescue_short.min_overlap_ratio": [0.3, 0.5, 0.7, 0.9],
    "rescue_short.long_min_points": [5, 10, 20],
    "rescue_short.short_max_points": [5, 10, 20],
    "stitch_global.max_gap_s": [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0],
    "stitch_global.max_jump_m": [25.0, 50.0, 100.0, 200.0, 500.0, 1000.0],
    "stitch_global.max_predicted_jump_m": [25.0, 50.0, 100.0, 200.0, 500.0],
    "stitch_global.max_mean_speed_mps": [10.0, 20.0, 30.0, 45.0, 60.0],
    "stitch_global.max_heading_diff_deg": [30.0, 45.0, 60.0, 90.0, 120.0],
    "stitch_global.max_speed_diff_mps": [5.0, 10.0, 20.0, 40.0],
    "stitch_global.min_points": [2, 3, 5],
}

METHOD_SETS = [
    ["tube_merge", "stitch_fragments", "small_track_prune", "altitude"],
    ["tube_merge", "stitch_fragments", "rescue_short", "small_track_prune", "altitude"],
    ["tube_merge", "stitch_global", "small_track_prune", "altitude"],
    ["tube_merge", "stitch_fragments", "stitch_global", "rescue_short", "small_track_prune", "altitude"],
]


def _coordinate_batch(best: dict, jobs: int) -> tuple[dict, list[dict]]:
    configs: list[tuple[str, object, dict]] = []
    for path, values in PARAMS.items():
        for value in values:
            cfg = copy.deepcopy(best)
            _set(cfg, path, value)
            configs.append((path, value, cfg))
    for methods in METHOD_SETS:
        cfg = copy.deepcopy(best)
        cfg["methods"] = list(methods)
        configs.append(("methods", methods, cfg))
    rows = []
    with mp.Pool(jobs) as pool:
        for row in pool.imap_unordered(_evaluate_one, list(enumerate([c for _, _, c in configs])), chunksize=4):
            rows.append(row)
    by_index = {int(row["variant"][2:]): row for row in rows}
    best_per_path: dict[str, tuple[float, object]] = {}
    for index, (path, value, _) in enumerate(configs):
        score = float(by_index[index]["gospa_c50"])
        if path not in best_per_path or score < best_per_path[path][0]:
            best_per_path[path] = (score, value)
    current = float(_evaluate_one((0, best))["gospa_c50"])
    improved = copy.deepcopy(best)
    for path, (score, value) in best_per_path.items():
        if score < current - 1e-9:
            _set(improved, path, value)
    return improved, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-base", action="store_true")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", default="random", choices=["random", "coordinate"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", default="reports/ceiling/postfilter_sweep.csv")
    args = parser.parse_args()
    if args.build_base:
        build_base()
        return
    _load_base()
    if args.mode == "coordinate":
        best = _base_postfilter()
        best_row = _evaluate_one((0, best))
        print("start", best_row["gospa_c50"], best_row["recall_c50"], best_row["false_c50"], flush=True)
        for round_index in range(args.rounds):
            best, rows = _coordinate_batch(best, args.jobs)
            row = _evaluate_one((0, best))
            print("round", round_index, "best", row["gospa_c50"], row["recall_c50"], row["false_c50"], "methods", best.get("methods"), flush=True)
            pd.DataFrame(rows).sort_values("gospa_c50").to_csv(Path(args.out).with_name(f"{Path(args.out).stem}_round{round_index}.csv"), index=False)
        with open(Path(args.out), "w", encoding="utf-8") as handle:
            json.dump(best, handle, indent=2, sort_keys=True)
        print(json.dumps(best, indent=2, sort_keys=True))
        return
    sweep(args.n, args.jobs, Path(args.out), args.seed)


if __name__ == "__main__":
    main()
