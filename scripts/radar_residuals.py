"""Residuos radar→GT por sensor e iteración (solo `test`).

Para cada detección radar con posición interpola cada dron GT en `ts + offset`
(sin interpolar huecos > 2 s) y toma el GT más cercano en horizontal. Con los
pares a <= `gate` m estima:

- sesgo de traslación (mediana de dn, de),
- sesgo polar respecto al sensor: rango (dr) y azimut (daz),
- escala de rango y rotación ajustadas por mínimos cuadrados robustos,
- mejor desfase temporal (barrido),

y la fracción de detecciones emparejadas antes/después de corregir.

Uso:
    python scripts/radar_residuals.py --out reports/radar_calibration
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_GT_GAP_MS = 2000


def gt_tracks(gt: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Por iteración: lista de (t, xyz) por dron GT, ordenado por tiempo."""
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for (group, _key), frame in gt.groupby(["split_group", "drone_key"]):
        frame = frame.sort_values("ts_ms").drop_duplicates("ts_ms")
        out.setdefault(group, []).append(
            (frame["ts_ms"].to_numpy(np.int64), frame[["n", "e", "u"]].to_numpy(float))
        )
    return out


def interp_gt(tracks: list[tuple[np.ndarray, np.ndarray]], ts: np.ndarray) -> np.ndarray:
    """(len(ts), n_drones, 3) con NaN fuera de cobertura o en huecos largos."""
    result = np.full((len(ts), len(tracks), 3), np.nan)
    for j, (t, xyz) in enumerate(tracks):
        idx = np.searchsorted(t, ts)
        ok = (idx > 0) & (idx < len(t))
        lo = np.clip(idx - 1, 0, len(t) - 1)
        hi = np.clip(idx, 0, len(t) - 1)
        ok &= (t[hi] - t[lo]) <= MAX_GT_GAP_MS
        exact = t[np.clip(idx, 0, len(t) - 1)] == ts
        ok |= exact
        for axis in range(3):
            v = np.interp(ts, t, xyz[:, axis])
            result[ok, j, axis] = v[ok]
    return result


def nearest(det_ne: np.ndarray, gt_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distancia horizontal al GT más cercano y su posición (n, e, u)."""
    if gt_xyz.shape[1] == 0:
        return np.full(len(det_ne), np.inf), np.full((len(det_ne), 3), np.nan)
    d = np.hypot(gt_xyz[:, :, 0] - det_ne[:, None, 0], gt_xyz[:, :, 1] - det_ne[:, None, 1])
    d = np.where(np.isfinite(d), d, np.inf)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(det_ne))
    return d[rows, j], gt_xyz[rows, j]


def fit_similarity(sensor: np.ndarray, det: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Ajusta gt - s ≈ k R(θ) (det - s) + t con Procrustes en 2D (robusto por 2 pasadas)."""
    a = det - sensor
    b = gt - sensor
    keep = np.ones(len(a), bool)
    for _ in range(3):
        ma, mb = a[keep].mean(0), b[keep].mean(0)
        a0, b0 = a[keep] - ma, b[keep] - mb
        h = a0.T @ b0
        u, s, vt = np.linalg.svd(h)
        r = (u @ vt).T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = (u @ vt).T
        k = s.sum() / (a0 ** 2).sum()
        t = mb - k * (r @ ma)
        pred = k * (a @ r.T) + t
        res = np.hypot(*(pred - b).T)
        keep = res <= max(np.percentile(res, 80), 1.0)
    theta = float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))
    return {"sim_scale": float(k), "sim_rot_deg": theta, "sim_tn": float(t[0]), "sim_te": float(t[1]),
            "sim_res_med": float(np.median(res))}


def analyse(det: pd.DataFrame, gt_by_group, gate: float, offsets_ms: list[int]) -> pd.DataFrame:
    rows = []
    for (group, sensor_id), frame in det.groupby(["split_group", "sensor_id"]):
        tracks = gt_by_group.get(group, [])
        if not tracks or len(frame) < 50:
            continue
        ts = frame["ts_ms"].to_numpy(np.int64)
        ne = frame[["n", "e"]].to_numpy(float)
        sensor = frame[["sensor_n", "sensor_e"]].median().to_numpy(float)
        # Barrido de desfase: mediana del error de los emparejados y nº emparejados.
        scan = []
        for off in offsets_ms:
            dist, _ = nearest(ne, interp_gt(tracks, ts + off))
            m = dist <= gate
            scan.append((off, int(m.sum()), float(np.median(dist[m])) if m.any() else np.nan))
        scan_df = pd.DataFrame(scan, columns=["off", "n", "med"])
        best = scan_df.loc[scan_df["n"].idxmax()]
        off = int(best["off"])
        dist0, _ = nearest(ne, interp_gt(tracks, ts))
        dist, g = nearest(ne, interp_gt(tracks, ts + off))
        m = dist <= gate
        row = {"split_group": group, "sensor_id": sensor_id, "n_det": len(frame),
               "sensor_n": sensor[0], "sensor_e": sensor[1],
               "matched50_at0": float((dist0 <= 50).mean()), "matched_gate_at0": float((dist0 <= gate).mean()),
               "best_offset_ms": off, "matched_gate_best": float(m.mean()),
               "matched50_best": float((dist <= 50).mean()), "n_pairs": int(m.sum())}
        if m.sum() >= 20:
            dn = ne[m, 0] - g[m, 0]
            de = ne[m, 1] - g[m, 1]
            row.update({"med_err": float(np.median(dist[m])), "bias_n": float(np.median(dn)),
                        "bias_e": float(np.median(de)),
                        "bias_rel": float(np.hypot(np.median(dn), np.median(de)) / np.median(dist[m]))})
            rng_det = np.hypot(*(ne[m] - sensor).T)
            rng_gt = np.hypot(*(g[m, :2] - sensor).T)
            az_det = np.degrees(np.arctan2(ne[m, 1] - sensor[1], ne[m, 0] - sensor[0]))
            az_gt = np.degrees(np.arctan2(g[m, 1] - sensor[1], g[m, 0] - sensor[0]))
            daz = (az_det - az_gt + 180) % 360 - 180
            row.update({"rng_med_gt": float(np.median(rng_gt)), "d_range_med": float(np.median(rng_det - rng_gt)),
                        "range_ratio_med": float(np.median(rng_det / np.maximum(rng_gt, 1))),
                        "d_az_med_deg": float(np.median(daz)), "d_az_mad_deg": float(np.median(np.abs(daz - np.median(daz)))),
                        "d_range_mad": float(np.median(np.abs(rng_det - rng_gt - np.median(rng_det - rng_gt)))),
                        "u_err_med": float(np.nanmedian(frame["u"].to_numpy(float)[m] - g[m, 2]))})
            row.update(fit_similarity(sensor, ne[m], g[m, :2]))
            # Emparejados tras corregir solo la traslación mediana.
            dist_t, _ = nearest(ne - [row["bias_n"], row["bias_e"]], interp_gt(tracks, ts + off))
            row["matched50_after_bias"] = float((dist_t <= 50).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "reports/radar_calibration"))
    parser.add_argument("--gate", type=float, default=150.0)
    parser.add_argument("--all-classes", action="store_true", help="no quitar Unknown ni det_conf<0.9")
    args = parser.parse_args()
    det = pd.read_parquet(ROOT / "data/interim/detections.parquet",
                          columns=["split", "split_group", "sensor_id", "sensor_type", "ts_ms", "n", "e", "u",
                                   "sensor_n", "sensor_e", "has_position", "class_norm", "det_conf"])
    det = det[(det["split"] == "test") & (det["sensor_type"] == "radar") & det["has_position"].fillna(False)]
    det = det[np.hypot(det["n"], det["e"]) <= 5000]
    tag = "all"
    if not args.all_classes:
        det = det[(det["class_norm"] != "Unknown") & (det["det_conf"].fillna(0) >= 0.9)]
        tag = "prefiltered"
    gt = pd.read_parquet(ROOT / "data/interim/ground_truth.parquet")
    offsets = list(range(-6000, 6001, 500))
    table = analyse(det, gt_tracks(gt), args.gate, offsets)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"residuals_{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
