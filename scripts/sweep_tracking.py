"""Barrido paralelo de configuraciones del tracker sobre los folds de `test`.

Cada variante es un conjunto de overrides con claves con puntos sobre
`config.yaml` (p. ej. `tracker.lifecycle.max_coast_s=1.5`). Cada tarea ejecuta
el tracker completo (prefiltro → EKF → postfiltro) en una iteración de `test` y
la evalúa con GOSPA sobre la rejilla oficial completa. No toca `eval`.

Uso:
    python scripts/sweep_tracking.py --grid sweeps/grid.yaml --out reports/sweeps/run.csv -j 22
El YAML de rejilla es una lista de variantes: `- {name: base}` o
`- {name: coast1, set: {tracker.lifecycle.max_coast_s: 1.0}}`.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluate import evaluate_group  # noqa: E402
from src.tracker import run_tracker  # noqa: E402

_DETECTIONS: pd.DataFrame | None = None
_GT: pd.DataFrame | None = None


def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _load(cfg) -> None:
    global _DETECTIONS, _GT
    if _DETECTIONS is None:
        detections = pd.read_parquet(cfg.interim / "detections.parquet")
        _DETECTIONS = detections[detections["split"] == "test"]
        _GT = pd.read_parquet(cfg.interim / "ground_truth.parquet")


def _run_one(config_path: str, variant: dict[str, Any], split_group: str) -> dict[str, Any]:
    base = load_config(config_path)
    data = copy.deepcopy(base.data)
    for key, value in (variant.get("set") or {}).items():
        _set(data, key, value)
    cfg = replace(base, data=data)
    _load(cfg)
    start = time.time()
    detections = _DETECTIONS[_DETECTIONS["split_group"] == split_group]
    tracks = run_tracker(detections, cfg)
    evaluation = data.get("evaluation", {})
    c = float(evaluation.get("gospa_c_m", 50.0))
    p = float(evaluation.get("gospa_p", 2.0))
    gt = _GT[_GT["split_group"] == split_group]
    row = {"variant": variant["name"], "split_group": split_group}
    row.update(evaluate_group(tracks, gt, c, p, float(evaluation.get("match_distance_m", 50.0))))
    row["n_track_ids"] = int(tracks["track_id"].nunique()) if len(tracks) else 0
    row["seconds"] = round(time.time() - start, 1)
    row["overrides"] = yaml.safe_dump(variant.get("set") or {}, default_flow_style=True).strip()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--grid", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("-j", "--jobs", type=int, default=8)
    args = parser.parse_args()
    variants = yaml.safe_load(Path(args.grid).read_text(encoding="utf-8"))
    cfg = load_config(args.config)
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet", columns=["split_group"])
    groups = sorted(gt["split_group"].unique())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_one, args.config, variant, group): (variant["name"], group)
            for variant in variants
            for group in groups
        }
        for future in as_completed(futures):
            name, group = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001
                rows.append({"variant": name, "split_group": group, "error": repr(error)})
            pd.DataFrame(rows).to_csv(out, index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    ok = frame[frame.get("gospa").notna()] if "gospa" in frame else frame.iloc[0:0]
    if not ok.empty:
        summary = (
            ok.groupby("variant")
            .agg(gospa=("gospa", "mean"), empty=("gospa_empty", "mean"), recall=("recall", "mean"),
                 false_per_ts=("false_per_ts", "mean"), ids=("id_switches", "sum"), n=("gospa", "size"))
            .sort_values("gospa")
        )
        summary.to_csv(out.with_suffix(".summary.csv"))
        print(summary.round(3).to_string())
    errors = frame[frame["error"].notna()] if "error" in frame else frame.iloc[0:0]
    if not errors.empty:
        print(errors[["variant", "split_group", "error"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
