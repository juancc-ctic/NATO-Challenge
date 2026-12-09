"""Ajusta la calibración radar por sensor con GT de `test`, leave-one-iteration-out.

Para cada iteración de `test` ajusta las correcciones con las otras cinco y las
guarda en `split_group_corrections[<iteración>]`; aparte ajusta con todo `test`
(`corrections`, la que usaría `eval`). También escribe el ajuste por iteración
para ver la estabilidad y la fracción de detecciones a <=50 m (2D y 3D) antes y
después de corregir cada iteración retenida.

La población por defecto es la que ve el tracker: prefiltro + latencia.

Uso:
    python scripts/fit_radar_calibration.py --out reports/radar_calibration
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
from src.prefilter import preprocess_detections  # noqa: E402
from src.radar_calibration import apply_corrections, fit_corrections, matched_pairs  # noqa: E402
from src.tracker import _apply_latency_offsets, _tracker_config  # noqa: E402


def coverage(det: pd.DataFrame, gt: pd.DataFrame) -> dict[str, float]:
    pairs = matched_pairs(det, gt, 50.0)
    n = max(len(det), 1)
    if pairs.empty:
        return {"m50_2d": 0.0, "m50_3d": 0.0}
    d3 = np.hypot(pairs["dist"], pairs["u"] - pairs["gt_u"])
    return {"m50_2d": len(pairs) / n, "m50_3d": float((d3 <= 50).sum()) / n}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--out", default=str(ROOT / "reports/radar_calibration"))
    parser.add_argument("--population", choices=["prefiltered", "all"], default="prefiltered")
    parser.add_argument("--components", default="az,range,vertical")
    parser.add_argument("--min-pairs", type=int, default=50)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tracker_cfg = copy.deepcopy(dict(_tracker_config(cfg)))
    if args.population == "all":
        tracker_cfg["prefilter"] = {**tracker_cfg["prefilter"], "drop_class_norm": [], "min_det_conf": None}
    det = pd.read_parquet(cfg.interim / "detections.parquet")
    det = det[det["split"] == "test"]
    det = preprocess_detections(det, tracker_cfg)
    det = _apply_latency_offsets(det, tracker_cfg)
    det = det[(det["sensor_type"] == "radar") & det["has_position"].fillna(False).astype(bool)]
    gt = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    groups = sorted(gt["split_group"].unique())
    components = tuple(c.strip() for c in args.components.split(",") if c.strip())
    kwargs = {"min_pairs": args.min_pairs, "components": components}

    loio: dict[str, dict] = {}
    rows = []
    for held in groups:
        train = det[det["split_group"] != held]
        loio[held] = fit_corrections(train, gt[gt["split_group"] != held], **kwargs)
        test_det = det[det["split_group"] == held]
        before = coverage(test_det, gt)
        after = coverage(apply_corrections(test_det, {"split_group_corrections": {held: loio[held]}}), gt)
        rows.append({"split_group": held, "n_det": len(test_det), **{f"{k}_before": v for k, v in before.items()},
                     **{f"{k}_after": v for k, v in after.items()}})
        # Coverage por sensor en la iteración retenida.
        for sensor_id, sub in test_det.groupby("sensor_id"):
            b = coverage(sub, gt)
            a = coverage(apply_corrections(sub, {"split_group_corrections": {held: loio[held]}}), gt)
            rows.append({"split_group": held, "sensor_id": sensor_id, "n_det": len(sub),
                         **{f"{k}_before": v for k, v in b.items()}, **{f"{k}_after": v for k, v in a.items()},
                         **{f"fit_{k}": v for k, v in (loio[held].get(sensor_id) or {}).items()}})
    all_fit = fit_corrections(det, gt, **kwargs)
    # Ajuste de cada iteración por separado: estabilidad.
    stab = []
    for group in groups:
        fit = fit_corrections(det[det["split_group"] == group], gt[gt["split_group"] == group],
                              min_pairs=max(20, args.min_pairs // 2), components=components)
        for sensor_id, params in fit.items():
            salt = det.loc[(det["split_group"] == group) & (det["sensor_id"] == sensor_id), "sensor_alt_m"].median()
            stab.append({"split_group": group, "sensor_id": sensor_id, "sensor_alt_m": salt, **params})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"corrections_loio{tag}.yaml").write_text(
        yaml.safe_dump({"split_group_corrections": loio}, sort_keys=True), encoding="utf-8")
    (out / f"corrections_all_test{tag}.yaml").write_text(
        yaml.safe_dump({"corrections": all_fit}, sort_keys=True), encoding="utf-8")
    # Fichero combinado para `tracker.radar_calibration.corrections_file`:
    # LOIO para cada iteración de test y ajuste con todo test para el resto (eval).
    header = ("# Generado por scripts/fit_radar_calibration.py. split_group_corrections: LOIO\n"
              "# (cada iteración de test ajustada con las otras); corrections: todo test (eval).\n")
    (out / f"corrections{tag}.yaml").write_text(
        header + yaml.safe_dump({"corrections": all_fit, "split_group_corrections": loio}, sort_keys=True),
        encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / f"loio_coverage{tag}.csv", index=False)
    stab_df = pd.DataFrame(stab).sort_values(["sensor_id", "split_group"])
    stab_df.to_csv(out / f"per_iteration_fit{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(stab_df.round(2).to_string(index=False))
        frame = pd.DataFrame(rows)
        print(frame[frame.get("sensor_id").isna()].round(3).to_string(index=False))
        print(yaml.safe_dump(all_fit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
