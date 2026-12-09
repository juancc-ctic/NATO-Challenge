"""Auditoría de posiciones cyber/RF/other frente al GT en `test`.

Para cada fila con posición cruda busca el GT más cercano en horizontal en el
mismo instante (interpolado) y escribe:
- `audit_by_serial.csv`: error horizontal/vertical y pureza por iteración,
  sensor, serial y clase.
- `latency_scan.csv`: error horizontal mediano de las filas dron con serial al
  desplazar el reloj del sensor -5…+5 s.
Solo `test`; no mira `eval`.

Uso:
    python scripts/audit_selfreport.py --out reports/cyber_rf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _nearest(cg: pd.DataFrame, gg: pd.DataFrame) -> pd.DataFrame:
    keys = gg["drone_key"].unique()
    pos = np.full((len(cg), len(keys), 3), np.nan)
    for k, key in enumerate(keys):
        t = gg[gg["drone_key"] == key].sort_values("ts_ms")
        for j, col in enumerate(["n", "e", "u"]):
            pos[:, k, j] = np.interp(cg["ts_ms"], t["ts_ms"], t[col], left=np.nan, right=np.nan)
    det = cg[["raw_n", "raw_e", "raw_u"]].to_numpy()
    dh = np.hypot(pos[:, :, 0] - det[:, None, 0], pos[:, :, 1] - det[:, None, 1])
    dh = np.where(np.isnan(dh), np.inf, dh)
    best = dh.argmin(1)
    rows = np.arange(len(cg))
    err = dh[rows, best]
    return cg.assign(
        err_h=np.where(np.isfinite(err), err, np.nan),
        err_u=det[:, 2] - pos[rows, best, 2],
        gt_key=[str(keys[b]).split(":")[-1] for b in best],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "reports" / "cyber_rf"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det = pd.read_parquet(ROOT / "data/interim/detections.parquet")
    gt = pd.read_parquet(ROOT / "data/interim/ground_truth.parquet")
    det = det[(det["split"] == "test") & det["sensor_type"].isin(["cyber", "rf", "other"]) & det["raw_lat"].notna()]
    parts = [_nearest(cg, gt[gt["split_group"] == sg]) for sg, cg in det.groupby("split_group")]
    audit = pd.concat(parts)
    audit["within_50m"] = audit["err_h"] <= 50
    by_serial = audit.groupby(["split_group", "sensor_id", "serial_norm", "class_norm"], dropna=False).agg(
        n=("ts_ms", "size"),
        dur_s=("ts_ms", lambda t: (t.max() - t.min()) / 1000),
        med_err_h=("err_h", "median"),
        p90_err_h=("err_h", lambda s: s.quantile(0.9)),
        frac_h_le50=("within_50m", "mean"),
        med_err_u_raw=("err_u", "median"),
        alt_m_med=("alt_m", "median"),
        gt_mode=("gt_key", lambda s: s.value_counts().index[0]),
        gt_purity=("gt_key", lambda s: s.value_counts(normalize=True).iloc[0]),
        model=("model", lambda s: s.dropna().iloc[0] if s.notna().any() else None),
    )
    by_serial.round(2).to_csv(out / "audit_by_serial.csv")
    drone = audit[(audit["class_norm"] == "Rotary Wing UAS") & audit["serial_norm"].notna() & (audit["err_h"] < 100)]
    scan = []
    for (sg, sid), grp in drone.groupby(["split_group", "sensor_id"]):
        row = {"split_group": sg, "sensor_id": sid, "n": len(grp)}
        for off in np.arange(-5.0, 5.01, 0.5):
            errs = []
            for key, gk in grp.groupby("gt_key"):
                gg = gt[(gt["split_group"] == sg) & gt["drone_key"].str.endswith(key)].sort_values("ts_ms")
                t = gk["ts_ms"].to_numpy() + off * 1000
                errs.append(np.hypot(np.interp(t, gg["ts_ms"], gg["n"]) - gk["raw_n"].to_numpy(),
                                     np.interp(t, gg["ts_ms"], gg["e"]) - gk["raw_e"].to_numpy()))
            row[f"{off:+.1f}"] = float(np.median(np.concatenate(errs)))
        scan.append(row)
    scan = pd.DataFrame(scan)
    offs = [c for c in scan.columns if c.startswith(("+", "-"))]
    scan["best_offset_s"] = scan[offs].idxmin(axis=1)
    scan.round(2).to_csv(out / "latency_scan.csv", index=False)
    print(by_serial.round(1).to_string())
    print(scan[["split_group", "sensor_id", "n", "-1.0", "+0.0", "best_offset_s"]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
