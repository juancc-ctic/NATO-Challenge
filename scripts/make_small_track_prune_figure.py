"""Genera la figura explicativa de `small_track_prune`.

Panel (a): longitud de contorno frente a duración, separando tracks reales y
falsos con el GT de `test`. Paneles (b) y (c): dos ejemplos cenitales, un track
corto sin vecino grande que se elimina y otro con vecino grande que se conserva.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

OUT = ROOT / "assets" / "small_track_prune.png"

A = "#1F4E79"
REAL = "#2CA02C"
FALSE = "#D64545"
BIG = "#9AA5B1"
GRID = "#D9E1E8"
MUTED = "#5B6770"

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
        positions = ordered[["n", "e", "u"]].to_numpy(dtype=float)
        positions = positions[np.isfinite(positions).all(axis=1)]
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        rows.append(
            {
                "split_group": str(split_group),
                "track_id": str(track_id),
                "n": len(ordered),
                "duration": (int(ordered["ts_ms"].max()) - int(ordered["ts_ms"].min())) / 1000.0,
                "contour": float(np.nansum(steps)),
                "near_frac": _near_frac(ordered, gt_index),
                "positions": positions,
            }
        )
    return pd.DataFrame(rows)


def _style(ax):
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_xlabel("n [m]")
    ax.set_ylabel("e [m]")
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def _top_view(ax, big, short, radius, decision):
    for track in big:
        positions = track["positions"]
        ax.plot(positions[:, 0], positions[:, 1], color=BIG, lw=2.0, alpha=0.75)
        for point in positions[:: max(1, len(positions) // 8)]:
            ax.add_patch(Circle((point[0], point[1]), radius, facecolor=BIG, edgecolor="none", alpha=0.035))
    positions = short["positions"]
    color = FALSE if decision == "remove" else REAL
    ax.plot(positions[:, 0], positions[:, 1], color=color, lw=2.6)
    ax.scatter(positions[0, 0], positions[0, 1], color=color, s=32, marker="o",
               edgecolor="white", linewidth=0.6, zorder=5)
    ax.scatter(positions[-1, 0], positions[-1, 1], color=color, s=38, marker="s",
               edgecolor="white", linewidth=0.6, zorder=5)
    if decision == "keep":
        best = min(
            (float(np.linalg.norm(short["positions"][0] - point)), point)
            for track in big
            for point in track["positions"]
        )[1]
        ax.add_patch(Circle((best[0], best[1]), radius, facecolor="none",
                            edgecolor=REAL, lw=1.4, linestyle="--"))
        ax.annotate("vecino grande\na ≤ 100 m", xy=(best[0], best[1]),
                    xytext=(8, 10), textcoords="offset points", fontsize=8.2,
                    color=REAL)
    else:
        ax.annotate("sin vecino grande\n→ se elimina", xy=(positions[len(positions) // 2, 0],
                    positions[len(positions) // 2, 1]), xytext=(8, 10),
                    textcoords="offset points", fontsize=8.2, color=FALSE)
    ax.set_title(("(c) " if decision == "keep" else "(b) ") +
                 ("track corto con vecino grande: se conserva" if decision == "keep"
                  else "track corto aislado: se elimina"), loc="left")
    _style(ax)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    tracks = pd.read_parquet(
        cfg.reports / "fragmentation_experiments" / "tracks" / "base.parquet"
    )
    tracks = tracks[tracks["split_group"].astype(str).str.startswith("test")]
    ground_truth = pd.read_parquet(cfg.interim / "ground_truth.parquet")
    gt_index = _gt_index(ground_truth)
    stats = _track_stats(tracks, gt_index)
    stats = stats[np.isfinite(stats["near_frac"])]
    stats["real"] = stats["near_frac"] >= 0.2
    prune = cfg.data["postfilter"]["small_track_prune"]
    min_contour = float(prune["min_contour_m"])
    neighbor_min = float(prune["neighbor_min_contour_m"])
    radius = float(prune["neighbor_radius_m"])

    fig = plt.figure(figsize=(15.0, 6.6))
    gs = fig.add_gridspec(1, 3, left=0.05, right=0.98, bottom=0.12, top=0.80,
                          wspace=0.22, width_ratios=[1.15, 1.0, 1.0])
    ax_scatter = fig.add_subplot(gs[0, 0])
    ax_remove = fig.add_subplot(gs[0, 1])
    ax_keep = fig.add_subplot(gs[0, 2])

    for mask, color, label in (
        (~stats["real"], FALSE, f"falsos ({(~stats['real']).sum()})"),
        (stats["real"], REAL, f"reales ({stats['real'].sum()})"),
    ):
        part = stats[mask]
        ax_scatter.scatter(
            np.clip(part["contour"], 1.0, None), np.clip(part["duration"], 0.1, None),
            s=22, color=color, alpha=0.62, edgecolor="white", linewidth=0.35,
            label=label,
        )
    ax_scatter.axvline(min_contour, color=FALSE, lw=1.8, linestyle="--")
    ax_scatter.text(min_contour * 1.08, 2.0, f"{min_contour:.0f} m",
                    color=FALSE, fontsize=8.5)
    ax_scatter.set_xscale("log")
    ax_scatter.set_yscale("log")
    ax_scatter.set_xlabel("longitud de contorno 3D [m]")
    ax_scatter.set_ylabel("duración [s]")
    ax_scatter.set_title("(a) Los tracks cortos son casi todos falsos", loc="left")
    ax_scatter.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax_scatter.grid(True, which="both", color=GRID, linewidth=0.6, alpha=0.7)
    ax_scatter.tick_params(labelsize=8)
    for spine in ax_scatter.spines.values():
        spine.set_color(GRID)

    big = stats[stats["contour"] >= neighbor_min]
    short = stats[(stats["contour"] < min_contour) & (stats["duration"] >= 2.0)]
    remove_example = None
    keep_example = None
    for _, row in short.sort_values("duration", ascending=False).iterrows():
        same_group_big = big[big["split_group"] == row["split_group"]]
        if same_group_big.empty:
            continue
        distances = [
            float(np.min(cKDTree(track["positions"]).query(row["positions"])[0]))
            for _, track in same_group_big.iterrows()
        ]
        nearest = min(distances)
        if remove_example is None and nearest > radius:
            remove_example = row
        if keep_example is None and nearest <= radius:
            keep_example = row
        if remove_example is not None and keep_example is not None:
            break
    if remove_example is None or keep_example is None:
        raise RuntimeError("No se encontraron ejemplos para la figura de small_track_prune.")

    for row, ax, decision in (
        (remove_example, ax_remove, "remove"),
        (keep_example, ax_keep, "keep"),
    ):
        group = stats[stats["split_group"] == row["split_group"]]
        same_group_big = group[group["contour"] >= neighbor_min]
        _top_view(ax, [item for _, item in same_group_big.iterrows()],
                   row, radius, decision)

    fig.text(0.05, 0.965, "small_track_prune: limpieza de tracks cortos y aislados",
             fontsize=18, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.05, 0.905,
             "Un track corto solo se conserva si hay un track grande (contorno ≥ 1000 m) "
             "a ≤ 100 m. Así se eliminan fragmentos sueltos sin borrar fragmentos que acompañan a un track real.",
             fontsize=10, color=MUTED, ha="left", va="top")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
