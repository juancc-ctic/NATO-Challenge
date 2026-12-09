"""Diagnóstico de tracks autorreportados (cyber/RF) en `test`.

Evalúa los tracks por serial solos (sin EKF) con GOSPA sobre la rejilla
oficial y mide el error 3D/horizontal/vertical frente al GT. También cuenta
filas cyber/RF por iteración de `eval` (solo conteos, sin GT). No toca `eval`
más allá de contar filas.

Uso:
    python scripts/diagnose_selfreport.py --out reports/cyber_rf
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluate import _interpolate_on_grid, evaluate_group, evaluation_grid  # noqa: E402
from src.selfreport import build_selfreport_tracks, select_observations  # noqa: E402


def _set(data, dotted, value):
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _errors(tracks: pd.DataFrame, gt: pd.DataFrame) -> dict:
    """Error de cada punto SR al GT más cercano (3D) en la rejilla."""
    grid = evaluation_grid(gt)
    matrix, _ = _interpolate_on_grid(gt, grid)
    pos = {int(t): i for i, t in enumerate(grid)}
    d3, dh, dv = [], [], []
    for row in tracks.itertuples():
        i = pos.get(int(row.ts_ms))
        if i is None:
            continue
        g = matrix[i]
        ok = ~np.isnan(g).any(axis=1)
        if not ok.any():
            continue
        g = g[ok]
        p = np.array([row.n, row.e, row.u])
        dist = np.linalg.norm(g - p, axis=1)
        horiz = np.linalg.norm(g[:, :2] - p[:2], axis=1)
        j = int(np.argmin(horiz))
        d3.append(dist.min()); dh.append(horiz[j]); dv.append(p[2] - g[j, 2])
    d3, dh, dv = map(np.asarray, (d3, dh, dv))
    if len(d3) == 0:
        return {"sr_points": 0}
    return {
        "sr_points": len(d3),
        "sr_med_3d": float(np.median(d3)),
        "sr_med_h": float(np.median(dh)),
        "sr_med_dv": float(np.median(dv)),
        "sr_frac_3d_lt35": float(np.mean(d3 < 35.4)),
        "sr_frac_3d_lt50": float(np.mean(d3 < 50)),
        "sr_frac_h_lt35": float(np.mean(dh < 35.4)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "cyber_rf"))
    parser.add_argument("--set", action="append", default=[], help="override clave=valor (YAML)")
    parser.add_argument("--name", default="sr_only")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = copy.deepcopy(cfg.data)
    for item in args.set:
        key, value = item.split("=", 1)
        _set(data, key, yaml.safe_load(value))
    sr_cfg = {"selfreport": data.get("selfreport", {})}
    detections = pd.read_parquet(cfg.interim / "detections.parquet")
    gt_all = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    test = detections[detections["split"] == "test"]
    for split_group, gt in gt_all.groupby("split_group"):
        det = test[test["split_group"] == split_group]
        tracks = build_selfreport_tracks(det, sr_cfg, 100)
        row = {"variant": args.name, "split_group": split_group,
               "n_obs": len(select_observations(det, sr_cfg)),
               "n_sr_tracks": tracks["track_id"].nunique() if len(tracks) else 0}
        row.update(evaluate_group(tracks, gt, 50.0, 2.0, 50.0))
        row.update(_errors(tracks, gt))
        rows.append(row)
    frame = pd.DataFrame(rows)
    path = out / f"{args.name}.csv"
    frame.to_csv(path, index=False)
    cols = ["split_group", "n_obs", "n_sr_tracks", "gospa", "gospa_empty", "recall", "false_per_ts",
            "sr_points", "sr_med_3d", "sr_med_h", "sr_med_dv", "sr_frac_3d_lt35", "sr_frac_h_lt35"]
    print(frame[[c for c in cols if c in frame]].round(3).to_string(index=False))
    # Conteos de eval: solo filas, sin GT.
    ev = detections[(detections["split"] == "eval") & detections["sensor_type"].isin(["cyber", "rf"])]
    counts = ev.groupby(["split_group", "sensor_type"]).size().unstack(fill_value=0)
    usable = select_observations(ev, sr_cfg).groupby("split_group").size().rename("usable_selfreport")
    counts = counts.join(usable).fillna(0).astype(int)
    tcounts = detections[(detections["split"] == "test") & detections["sensor_type"].isin(["cyber", "rf"])]
    tc = tcounts.groupby(["split_group", "sensor_type"]).size().unstack(fill_value=0)
    tc = tc.join(select_observations(tcounts, sr_cfg).groupby("split_group").size().rename("usable_selfreport")).fillna(0).astype(int)
    pd.concat([tc, counts]).to_csv(out / "row_counts.csv")
    print(pd.concat([tc, counts]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
