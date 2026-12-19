"""Evalúa una configuración YAML en los folds de test y escribe un CSV.

Adaptador de evaluación: carga `config.yaml`, aplica overrides opcionales y mide
GOSPA(c, p=2) sobre la rejilla oficial completa en una o varias iteraciones.
No reescribe ETL, evaluate ni submit.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluate import evaluate_group  # noqa: E402
from src.tracker import run_tracker  # noqa: E402


def _set(data: dict, dotted: str, value: object) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--override", action="append", default=[], help="clave=valor JSON")
    parser.add_argument("--groups", default="all", help="all o lista separada por comas")
    parser.add_argument("--c-list", default="20,30,50")
    parser.add_argument("--out", default="reports/ceiling/eval_config.csv")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    data.setdefault("project", {})["root"] = str(ROOT)
    for item in args.override:
        key, _, raw = item.partition("=")
        _set(data, key.strip(), json.loads(raw))
    tmp = ROOT / "reports" / "ceiling" / "_tmp_config.yaml"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg = load_config(tmp)
    cfg.ensure_dirs()

    det = pd.read_parquet(cfg.interim / "detections.parquet")
    det = det[det["split"] == "test"]
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    gt = gt[gt["split"] == "test"]
    groups = sorted(gt["split_group"].unique())
    if args.groups != "all":
        wanted = {g.strip() for g in args.groups.split(",")}
        groups = [g for g in groups if g in wanted]
    cuts = [float(c) for c in args.c_list.split(",")]

    rows = []
    for group in groups:
        tracks = run_tracker(det[det["split_group"] == group], cfg)
        row = {"split_group": group, "config": str(cfg_path.name), "n_tracks": int(tracks["track_id"].nunique())}
        for c in cuts:
            metrics = evaluate_group(tracks, gt[gt["split_group"] == group], c, 2.0, 50.0)
            row[f"gospa_c{int(c)}"] = metrics["gospa"]
            row[f"recall_c{int(c)}"] = metrics["recall"]
            row[f"false_c{int(c)}"] = metrics["false_per_ts"]
        rows.append(row)
        print(group, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("\nMEAN")
    print(out.drop(columns=["split_group", "config"]).mean().to_string())


if __name__ == "__main__":
    main()
