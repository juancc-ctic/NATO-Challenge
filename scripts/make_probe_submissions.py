"""Genera los tres Excel de sondeo del leaderboard sobre eval.

1) vacío, 2) top098 (precisión), 3) top016 (mejor c50 interno).
Escribe en out/sondeo/<variante>/ y no toca test ni eval para tuning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.schema import TRACK_COLUMNS  # noqa: E402
from src.submit import run_submission  # noqa: E402
from src.tracker import run_tracker  # noqa: E402

CONFIGS = {
    "vacio": "configs/vacio_eval.yaml",
    "top098": "configs/top098.yaml",
    "top016": "configs/top016_eval.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(CONFIGS), default=None)
    args = parser.parse_args()
    variants = [args.variant] if args.variant else list(CONFIGS)
    det = pd.read_parquet(ROOT / "data" / "interim" / "detections.parquet")
    det = det[det["split"] == "eval"]
    for name in variants:
        cfg = load_config(ROOT / CONFIGS[name])
        cfg.ensure_dirs()
        cfg.out.mkdir(parents=True, exist_ok=True)
        if name == "vacio":
            tracks = pd.DataFrame(columns=TRACK_COLUMNS)
        else:
            tracks = run_tracker(det, cfg)
            tracks.to_parquet(cfg.out / "tracks.parquet", index=False)
        result = run_submission(tracks, cfg, split="eval")
        print(name, result["n_written"], result["manifest"], flush=True)
        for item in result["results"]:
            print(" ", item.get("split_group"), item.get("status"), item.get("rows"), item.get("track_rows"), item.get("output"), flush=True)


if __name__ == "__main__":
    main()
