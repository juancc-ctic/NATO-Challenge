"""Genera figuras explicativas de stitching y pool de tracks perdidos."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]

A = "#1F4E79"
B = "#2CA02C"
C = "#E07B39"
POOL = "#4C78A8"
GRID = "#D9E1E8"
MUTED = "#5B6770"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
})


def out_paths(name: str):
    home = Path.home()
    downloads = home / "Descargas"
    if not downloads.exists():
        downloads = home / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    assets = Path(__file__).resolve().parents[1] / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    return downloads / name, assets / name


def box(ax, xy, w, h, text, color, dashed=False, fontsize=9, text_color="#111111"):
    patch = FancyBboxPatch((xy[0], xy[1]), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                           linewidth=1.4, edgecolor=color, facecolor=color + "18",
                           linestyle="--" if dashed else "-")
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, linespacing=1.25)


def arrow(ax, start, end, color=MUTED, style="-|>", dashed=False, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14,
                                linewidth=lw, color=color, linestyle="--" if dashed else "-",
                                connectionstyle=f"arc3,rad={rad}"))


def _real_stitch_example():
    """Busca un componente real con 3-5 fragmentos del mismo dron."""
    import copy
    import sys

    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.postfilter import postprocess_tracks

    cfg = load_config(ROOT / "config.yaml")
    # `base.parquet` es el tracking real antes del postfiltro; así la figura
    # compara los fragmentos originales con el resultado de stitch_fragments.
    tracks = pd.read_parquet(
        cfg.reports / "fragmentation_experiments" / "tracks" / "base.parquet"
    )
    data = copy.deepcopy(cfg.data)
    data["postfilter"]["methods"] = ["stitch_fragments"]
    grid_ms = int(cfg.data.get("submission", {}).get("grid_ms", 100))
    after = postprocess_tracks(tracks, data, grid_ms)

    best: tuple[float, int, str, str, list[str]] | None = None
    for split_group in tracks["split_group"].unique():
        base = tracks[tracks["split_group"] == split_group].reset_index(drop=True)
        stitched = after[after["split_group"] == split_group].reset_index(drop=True)
        if len(base) != len(stitched):
            continue
        mapping = pd.DataFrame(
            {"old": base["track_id"].astype(str), "new": stitched["track_id"].astype(str)}
        ).drop_duplicates()
        for new_id, group in mapping.groupby("new")["old"]:
            old_ids = sorted(set(group))
            if not (3 <= len(old_ids) <= 5):
                continue
            total_ms = 0
            for old_id in old_ids:
                track = base[base["track_id"].astype(str) == old_id]
                total_ms += int(track["ts_ms"].max() - track["ts_ms"].min())
            key = (float(total_ms), len(old_ids))
            if best is None or key > best[0]:
                best = (key, len(old_ids), split_group, new_id, old_ids)
    if best is None:
        raise RuntimeError("No se encontró un ejemplo real de 3-5 fragmentos para la figura.")

    _, _, split_group, new_id, old_ids = best
    base = tracks[tracks["split_group"] == split_group]
    old_ids = sorted(
        old_ids,
        key=lambda track_id: int(
            base[base["track_id"].astype(str) == track_id]["ts_ms"].min()
        ),
    )
    return split_group, new_id, old_ids, tracks, after


def stitch_figure():
    split_group, new_id, old_ids, tracks, _ = _real_stitch_example()
    colors = ["#1F4E79", "#2CA02C", "#E07B39", "#8E44AD", "#B8860B"]
    colors = colors[: len(old_ids)]
    frames = {
        track_id: tracks[
            (tracks["split_group"] == split_group)
            & (tracks["track_id"].astype(str) == track_id)
        ].sort_values("ts_ms")
        for track_id in old_ids
    }
    start_ms = min(int(frame["ts_ms"].min()) for frame in frames.values())
    end_ms = max(int(frame["ts_ms"].max()) for frame in frames.values())

    fig = plt.figure(figsize=(15.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.3, 1.1], hspace=0.24, wspace=0.08)
    ax_before = fig.add_subplot(gs[0, 0])
    ax_after = fig.add_subplot(gs[0, 1])
    ax_time = fig.add_subplot(gs[1, :])

    for ax in (ax_before, ax_after):
        ax.set_aspect("equal")
        ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
        ax.set_xlabel("n [m]")
        ax.set_ylabel("e [m]")
        ax.tick_params(labelsize=8)

    all_positions = np.vstack(
        [frame[["n", "e"]].to_numpy(dtype=float) for frame in frames.values()]
    )
    x_min, x_max = all_positions[:, 0].min(), all_positions[:, 0].max()
    y_min, y_max = all_positions[:, 1].min(), all_positions[:, 1].max()
    pad_x = max((x_max - x_min) * 0.12, 50.0)
    pad_y = max((y_max - y_min) * 0.12, 50.0)
    for ax in (ax_before, ax_after):
        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)

    before_handles = []
    for index, track_id in enumerate(old_ids):
        color = colors[index]
        positions = frames[track_id][["n", "e"]].to_numpy(dtype=float)
        ax_before.plot(
            positions[:, 0], positions[:, 1], color=color, lw=2.8,
            solid_capstyle="round", zorder=3,
        )
        ax_before.scatter(
            positions[0, 0], positions[0, 1], color=color, s=38, marker="o",
            edgecolor="white", linewidth=0.7, zorder=5,
        )
        ax_before.scatter(
            positions[-1, 0], positions[-1, 1], color=color, s=44, marker="s",
            edgecolor="white", linewidth=0.7, zorder=5,
        )
        before_handles.append(
            Line2D([0], [0], color=color, lw=3, label=track_id)
        )

    for left, right in zip(old_ids[:-1], old_ids[1:]):
        left_pos = frames[left][["n", "e"]].to_numpy(dtype=float)
        right_pos = frames[right][["n", "e"]].to_numpy(dtype=float)
        gap_s = (int(frames[right]["ts_ms"].min()) - int(frames[left]["ts_ms"].max())) / 1000.0
        ax_before.plot(
            [left_pos[-1, 0], right_pos[0, 0]],
            [left_pos[-1, 1], right_pos[0, 1]],
            color=MUTED, lw=1.3, linestyle=(0, (3, 3)), zorder=2,
        )
        mid_x = (left_pos[-1, 0] + right_pos[0, 0]) / 2
        mid_y = (left_pos[-1, 1] + right_pos[0, 1]) / 2
        ax_before.annotate(
            f"{gap_s:.1f} s", (mid_x, mid_y), xytext=(0, 12),
            textcoords="offset points", ha="center", color=MUTED, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
        )

    before_handles.append(
        Line2D([0], [0], color=MUTED, lw=1.3, linestyle=(0, (3, 3)), label="hueco")
    )
    ax_before.legend(
        handles=before_handles, loc="lower right", frameon=True, framealpha=0.95,
        fontsize=8.2, borderpad=0.5, handlelength=2.2,
    )
    ax_before.set_title(
        f"(a) Antes: {len(old_ids)} fragmentos, {len(old_ids)} IDs",
        loc="left", fontsize=12, fontweight="bold",
    )
    ax_before.text(
        0.02, 0.02, "● inicio   ■ fin", transform=ax_before.transAxes,
        fontsize=8, color=MUTED,
    )

    for track_id in old_ids:
        positions = frames[track_id][["n", "e"]].to_numpy(dtype=float)
        color = colors[0]
        ax_after.plot(
            positions[:, 0], positions[:, 1], color=color, lw=2.8,
            solid_capstyle="round", zorder=3,
        )
        ax_after.scatter(
            positions[0, 0], positions[0, 1], color=color, s=38, marker="o",
            edgecolor="white", linewidth=0.7, zorder=5,
        )
        ax_after.scatter(
            positions[-1, 0], positions[-1, 1], color=color, s=44, marker="s",
            edgecolor="white", linewidth=0.7, zorder=5,
        )
    for left, right in zip(old_ids[:-1], old_ids[1:]):
        left_pos = frames[left][["n", "e"]].to_numpy(dtype=float)
        right_pos = frames[right][["n", "e"]].to_numpy(dtype=float)
        ax_after.plot(
            [left_pos[-1, 0], right_pos[0, 0]],
            [left_pos[-1, 1], right_pos[0, 1]],
            color=colors[0], lw=1.3, linestyle=(0, (3, 3)), alpha=0.8, zorder=2,
        )
    ax_after.legend(
        handles=[Line2D([0], [0], color=colors[0], lw=3, label=new_id)],
        loc="lower right", frameon=True, framealpha=0.95, fontsize=9,
        borderpad=0.5, handlelength=2.2,
    )
    ax_after.set_title(
        f"(b) Después: 1 track, 1 ID ({new_id})",
        loc="left", fontsize=12, fontweight="bold",
    )
    ax_after.text(
        0.02, 0.02, "● inicio   ■ fin · mismas posiciones",
        transform=ax_after.transAxes, fontsize=8, color=MUTED,
    )

    bars = []
    for index, track_id in enumerate(old_ids):
        frame = frames[track_id]
        start = (int(frame["ts_ms"].min()) - start_ms) / 1000.0
        end = (int(frame["ts_ms"].max()) - start_ms) / 1000.0
        bars.append((start, end, track_id, colors[index]))

    for y, label in ((0.72, "Antes"), (0.28, "Después")):
        for start, end, track_id, color in bars:
            color = color if label == "Antes" else colors[0]
            ax_time.barh(
                y, end - start, left=start, height=0.26, color=color,
                edgecolor="white", linewidth=1.2,
            )
            ax_time.text(
                (start + end) / 2, y, track_id if label == "Antes" else new_id,
                ha="center", va="center", color="white", fontsize=8,
                fontweight="bold",
            )
        for (_, left_end, _, _), (right_start, _, _, _) in zip(bars[:-1], bars[1:]):
            ax_time.text(
                (left_end + right_start) / 2, y, f"{right_start - left_end:.1f} s",
                ha="center", va="center", color=MUTED, fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9),
            )

    ax_time.set_ylim(0, 1)
    ax_time.set_yticks([0.72, 0.28])
    ax_time.set_yticklabels(["Antes", "Después"], fontsize=9)
    ax_time.set_xlabel("tiempo desde el inicio del primer fragmento [s]")
    ax_time.set_xlim(0, (end_ms - start_ms) / 1000.0 + 8)
    ax_time.grid(True, axis="x", color=GRID, lw=0.6, alpha=0.7)
    ax_time.tick_params(labelsize=8)
    for spine in ("top", "right"):
        ax_time.spines[spine].set_visible(False)

    fig.suptitle(
        f"stitch_fragments sobre tracks reales: {split_group} ({new_id})",
        fontsize=16, fontweight="bold", x=0.04, ha="left", y=0.985,
    )
    fig.text(
        0.04, 0.942,
        "Fragmentos del mismo dron pasan a compartir el ID del primero; "
        "no se mueve ninguna posición ni se rellena el hueco.",
        fontsize=9.5, color=MUTED, ha="left", va="top",
    )
    fig.text(
        0.04, 0.012,
        "Fuente: reports/fragmentation_experiments/tracks/base.parquet · postfiltro stitch_fragments · vista cenital n/e",
        fontsize=8, color=MUTED, ha="left", va="bottom",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.09)
    return fig

def pool_figure():
    fig, ax = plt.subplots(figsize=(15.0, 7.4))
    ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 8)

    box(ax, (0.3, 5.0), 2.1, 1.35, "Track A\nactivo", A, fontsize=10)
    box(ax, (3.2, 5.0), 2.5, 1.35, "Sin detecciones\n> max_coast_s", MUTED, dashed=True, fontsize=9)
    box(ax, (6.5, 4.75), 2.6, 1.85,
        "Pool de perdidos\n(no se emite)\nposición · velocidad\nclase · serial · TTL", POOL, dashed=True, fontsize=8.6)
    box(ax, (3.2, 1.8), 2.5, 1.35, "Nueva\ndetección", B, fontsize=9)
    box(ax, (6.5, 1.55), 2.6, 1.85, "¿Casa con A?\nposición / velocidad\nclase / serial", "#B8860B", fontsize=8.6)
    box(ax, (9.7, 2.2), 2.0, 1.15, "Revive A\n(mismo ID)", A, fontsize=9)
    box(ax, (9.7, 0.2), 2.0, 1.15, "Nuevo track B", C, fontsize=9)

    arrow(ax, (2.4, 5.67), (3.2, 5.67), color=MUTED)
    ax.text(2.8, 5.82, "1", color=MUTED, fontsize=8.5, ha="center", fontweight="bold")
    arrow(ax, (5.7, 5.67), (6.5, 5.67), color=MUTED)
    ax.text(6.1, 5.82, "2", color=MUTED, fontsize=8.5, ha="center", fontweight="bold")
    arrow(ax, (5.7, 2.47), (6.5, 2.47), color=MUTED)
    ax.text(6.1, 2.62, "3", color=MUTED, fontsize=8.5, ha="center", fontweight="bold")
    arrow(ax, (7.8, 4.75), (7.8, 3.4), color=POOL, dashed=True)
    ax.text(7.95, 4.05, "4", color=POOL, fontsize=8.5, ha="left", fontweight="bold")
    arrow(ax, (9.1, 2.7), (9.7, 2.75), color=B, rad=-0.15)
    arrow(ax, (9.1, 2.2), (9.7, 0.8), color=C, rad=0.15)
    ax.text(9.2, 2.85, "sí · 5", color=B, fontsize=9, fontweight="bold")
    ax.text(9.2, 1.55, "no · 5", color=C, fontsize=9, fontweight="bold")

    ax.text(6.1, 0.95, "si no casa en lost_ttl_s,\nA se borra definitivamente",
            fontsize=8.3, color=MUTED, ha="left", va="top")

    # timeline
    ax.plot([0.6, 11.4], [6.95, 6.95], color=GRID, lw=2)
    ax.plot([0.6, 3.8], [6.95, 6.95], color=A, lw=6, solid_capstyle="butt")
    ax.plot([3.8, 6.6], [6.95, 6.95], color=MUTED, lw=6, alpha=0.35, solid_capstyle="butt")
    ax.plot([6.6, 7.4], [6.95, 6.95], color=B, lw=6, solid_capstyle="butt")
    ax.text(2.2, 7.25, "A activo", color=A, fontsize=8.5, ha="center")
    ax.text(5.2, 7.25, "hueco (A en pool, no se emite)", color=MUTED, fontsize=8.2, ha="center")
    ax.text(7.0, 7.25, "nueva detección", color=B, fontsize=8.2, ha="center")
    ax.text(0.6, 6.55, "t = 0", color=MUTED, fontsize=8, ha="left")
    ax.text(11.4, 6.55, "t = 60 s", color=MUTED, fontsize=8, ha="right")

    fig.text(0.04, 0.95, "Pool de tracks perdidos: mantener la identidad a través de huecos largos",
             fontsize=16, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.04, 0.90,
             "En vez de borrar A al superar max_coast_s, se guarda en un pool. Si llega una detección compatible, se reasocia y revive con el mismo ID.",
             fontsize=9.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return fig


def main():
    for name, builder in [("stitch_fragments.png", stitch_figure), ("lost_track_pool.png", pool_figure)]:
        fig = builder()
        dl, asset = out_paths(name)
        fig.savefig(dl, dpi=300, bbox_inches="tight")
        fig.savefig(asset, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(dl)
        print(asset)


if __name__ == "__main__":
    main()
