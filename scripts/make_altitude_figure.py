"""Genera la figura explicativa del postfiltro de altitud baja.

Panel (a): distribución de la mediana de |u| por track, separando tracks reales y
falsos con el GT de `test`. Panel (b): perfil de altitud de un track falso bajo
que se elimina y de un track real que se conserva.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

OUT = ROOT / "assets" / "altitude_low.png"

A = "#1F4E79"
REAL = "#2CA02C"
FALSE = "#D64545"
GRID = "#D9E1E8"
MUTED = "#5B6770"
LOW = "#F4C7C3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _gt_index(ground_truth: pd.DataFrame) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    index: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for split_group, group in ground_truth.groupby("split_group", sort=False):
        drones: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for drone_key, drone in group.groupby("drone_key", sort=False):
            ordered = drone.sort_values("ts_ms")
            drones[str(drone_key)] = (
                ordered["ts_ms"].to_numpy(dtype=np.int64),
                ordered[["n", "e", "u"]].to_numpy(dtype=float),
            )
        index[str(split_group)] = drones
    return index


def _near_frac(track: pd.DataFrame, gt_index: dict) -> float:
    drones = gt_index.get(str(track["split_group"].iloc[0]), {})
    if not drones:
        return float("nan")
    hit = total = 0
    for _, row in track.iterrows():
        timestamp = int(row["ts_ms"])
        position = row[["n", "e", "u"]].to_numpy(dtype=float)
        total += 1
        best = np.inf
        for times, values in drones.values():
            if timestamp < times[0] or timestamp > times[-1]:
                continue
            interp = np.array(
                [np.interp(timestamp, times, values[:, axis]) for axis in range(3)]
            )
            best = min(best, float(np.linalg.norm(position - interp)))
        if best <= 50.0:
            hit += 1
    return hit / total if total else float("nan")


def _track_stats(tracks: pd.DataFrame, gt_index: dict) -> pd.DataFrame:
    rows = []
    for (split_group, track_id), track in tracks.groupby(
        ["split_group", "track_id"], sort=False
    ):
        ordered = track.sort_values("ts_ms")
        values = ordered["u"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        rows.append(
            {
                "split_group": str(split_group),
                "track_id": str(track_id),
                "u_median_abs": float(np.median(np.abs(values))) if len(values) else np.nan,
                "near_frac": _near_frac(ordered, gt_index),
            }
        )
    return pd.DataFrame(rows)


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(labelsize=8)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    tracks = pd.read_parquet(
        cfg.reports / "fragmentation_experiments" / "tracks" / "base.parquet"
    )
    ground_truth = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    gt_index = _gt_index(ground_truth)
    stats = _track_stats(tracks[tracks["split_group"].astype(str).str.startswith("test")], gt_index)
    stats = stats[np.isfinite(stats["u_median_abs"]) & np.isfinite(stats["near_frac"])]
    stats["real"] = stats["near_frac"] >= 0.2
    min_alt = float(cfg.data["postfilter"]["altitude"].get("min_median_alt_m", 15.0))
    max_alt = float(cfg.data["postfilter"]["altitude"].get("max_median_alt_m", 500.0))

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.98, bottom=0.12, top=0.80,
                          wspace=0.16, width_ratios=[1.0, 1.15])
    ax_hist = fig.add_subplot(gs[0, 0])
    ax_profile = fig.add_subplot(gs[0, 1])

    real_values = stats.loc[stats["real"], "u_median_abs"].to_numpy(dtype=float)
    false_values = stats.loc[~stats["real"], "u_median_abs"].to_numpy(dtype=float)
    clip = 220.0
    bins = np.linspace(0.0, clip, 34)
    ax_hist.hist(
        np.clip(false_values, 0.0, clip), bins=bins, color=FALSE, alpha=0.55,
        edgecolor="white", linewidth=0.4, label=f"falsos ({len(false_values)})",
    )
    ax_hist.hist(
        np.clip(real_values, 0.0, clip), bins=bins, color=REAL, alpha=0.62,
        edgecolor="white", linewidth=0.4, label=f"reales ({len(real_values)})",
    )
    ax_hist.axvline(min_alt, color=FALSE, lw=1.8, linestyle="--")
    ax_hist.axvline(max_alt, color=MUTED, lw=1.5, linestyle=":")
    ax_hist.text(min_alt + 3.0, ax_hist.get_ylim()[1] * 0.92,
                  f"{min_alt:.0f} m", color=FALSE, fontsize=8.5, va="top")
    ax_hist.text(max_alt - 4.0, ax_hist.get_ylim()[1] * 0.92,
                  f"{max_alt:.0f} m", color=MUTED, fontsize=8.5, ha="right", va="top")
    ax_hist.set_xlabel("mediana de |u| por track [m]")
    ax_hist.set_ylabel("nº de tracks")
    ax_hist.set_title("(a) Altitud baja separa falsos de reales", loc="left")
    ax_hist.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style(ax_hist)

    false_example = stats[~stats["real"]].sort_values(
        ["u_median_abs", "near_frac"], ascending=[True, True]
    )
    false_example = false_example[false_example["u_median_abs"] < min_alt]
    false_row = false_example.iloc[0]
    real_candidates = stats[
        stats["real"]
        & (stats["u_median_abs"] >= min_alt)
        & (stats["u_median_abs"] <= max_alt)
    ]
    real_row = real_candidates.sort_values("near_frac", ascending=False).iloc[0]

    for row, color, label in (
        (false_row, FALSE, "track falso bajo: se elimina"),
        (real_row, REAL, "track real: se conserva"),
    ):
        track = tracks[
            (tracks["split_group"].astype(str) == row["split_group"])
            & (tracks["track_id"].astype(str) == row["track_id"])
        ].sort_values("ts_ms")
        times = (track["ts_ms"].to_numpy(dtype=np.int64) - int(track["ts_ms"].min())) / 1000.0
        altitude = np.abs(track["u"].to_numpy(dtype=float))
        ax_profile.plot(times, altitude, color=color, lw=2.4, label=label)
        ax_profile.scatter(times[0], altitude[0], color=color, s=30, zorder=5,
                           edgecolor="white", linewidth=0.6)
        ax_profile.annotate(
            f"{row['track_id']}\nmediana {row['u_median_abs']:.1f} m",
            xy=(times[-1], altitude[-1]), xytext=(6, 8), textcoords="offset points",
            fontsize=8.2, color=color,
        )
    ax_profile.axhspan(0.0, min_alt, color=LOW, alpha=0.55, zorder=0)
    ax_profile.axhline(min_alt, color=FALSE, lw=1.4, linestyle="--")
    ax_profile.axhline(max_alt, color=MUTED, lw=1.2, linestyle=":")
    ax_profile.text(1.0, min_alt + 6.0, f"|u| < {min_alt:.0f} m → se elimina",
                    color=FALSE, fontsize=8.5)
    ax_profile.text(1.0, max_alt + 6.0, f"|u| > {max_alt:.0f} m → se elimina",
                    color=MUTED, fontsize=8.5)
    ax_profile.set_xlabel("tiempo desde el inicio del track [s]")
    ax_profile.set_ylabel("|u| [m]")
    ax_profile.set_ylim(0.0, max(clip, float(np.nanmax(np.abs(tracks["u"]))) * 0.0 + max_alt + 80.0))
    ax_profile.set_title("(b) Decisión por track completo", loc="left")
    ax_profile.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style(ax_profile)

    fig.text(0.06, 0.965, "altitude: limpieza de tracks por altitud ENU",
             fontsize=18, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.06, 0.905,
             "El GT de test está entre 3 y 438 m; los tracks que nunca salen de 15 m son clutter de suelo. "
             "El filtro es por track completo, no por detección.",
             fontsize=10, color=MUTED, ha="left", va="top")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
