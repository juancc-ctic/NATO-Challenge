"""Figura explicativa del clasificador de tracks real/falso."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BG = "#F7F9FC"
INK = "#14213D"
MUTED = "#5B6770"
GRID = "#DCE3EC"
BLUE = "#1F4E79"
ORANGE = "#E07B39"
PURPLE = "#7D4E9A"
GREEN = "#2A9D6F"
RED = "#C44545"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
})


def card(ax, x, y, w, h, title, color, number=None):
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.05, y - 0.05), w, h,
            boxstyle="round,pad=0.14,rounding_size=0.24",
            linewidth=0, facecolor="#000000", alpha=0.05,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.14,rounding_size=0.24",
            linewidth=1.2, edgecolor=color, facecolor=color + "12",
        )
    )
    if number is not None:
        ax.add_patch(plt.Circle((x + 0.28, y + h - 0.28), 0.16, color=color, zorder=5))
        ax.text(x + 0.28, y + h - 0.28, str(number), color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)
    ax.text(x + 0.55, y + h - 0.25, title, color=INK, fontsize=10.5, fontweight="bold", va="center")


def chip(ax, x, y, text, color, width=1.25):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, 0.28,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=0.8, edgecolor=color + "66", facecolor="white",
        )
    )
    ax.text(x + width / 2.0, y + 0.14, text, ha="center", va="center", fontsize=7.3, color=INK)


def arrow(ax, start, end, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=13,
            linewidth=1.2, color=color,
            connectionstyle="arc3,rad=0.0",
        )
    )


def main():
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(0.5, 8.55, "track_classifier", fontsize=24, fontweight="bold", color=INK)
    ax.text(0.5, 8.12, "Postfiltro: tracks anónimos → features → probabilidad de ser real → conservar o eliminar",
            fontsize=10, color=MUTED)

    # Pipeline cards
    card(ax, 0.5, 5.55, 2.7, 1.9, "Tracks anónimos", BLUE, 1)
    ax.text(1.05, 6.55, "id_0 · id_1 · id_2 · …", fontsize=8.2, color=MUTED)
    chip(ax, 0.75, 5.95, "sin clase", BLUE, width=1.05)
    chip(ax, 1.9, 5.95, "sin identidad", BLUE, width=1.05)

    card(ax, 3.45, 5.55, 3.2, 1.9, "Features por track", ORANGE, 2)
    features = ["hits / misses", "edad", "duración", "altitud", "velocidad", "covarianza", "huecos", "estado"]
    for i, feature in enumerate(features):
        chip(ax, 3.7 + (i % 2) * 1.35, 6.72 - (i // 2) * 0.38, feature, ORANGE, width=1.3)

    card(ax, 6.95, 5.55, 2.8, 1.9, "Modelo logístico", PURPLE, 3)
    ax.text(7.55, 6.5, "P(real) = σ(w·x + b)", fontsize=8.2, color=MUTED)
    ax.text(7.55, 6.05, "umbral = 0.3", fontsize=9, color=INK, fontweight="bold")

    card(ax, 10.05, 5.55, 2.6, 1.9, "P(real) ≥ 0.3", GREEN, 4)
    ax.text(10.55, 6.45, "Conservar", fontsize=13, color=GREEN, fontweight="bold")
    ax.text(10.55, 6.02, "track real", fontsize=8.2, color=MUTED)

    card(ax, 12.95, 5.55, 2.6, 1.9, "P(real) < 0.3", RED, 5)
    ax.text(13.45, 6.45, "Eliminar", fontsize=13, color=RED, fontweight="bold")
    ax.text(13.45, 6.02, "track falso", fontsize=8.2, color=MUTED)

    arrow(ax, (3.25, 6.5), (3.45, 6.5), BLUE)
    arrow(ax, (6.7, 6.5), (6.95, 6.5), ORANGE)
    ax.plot([8.35, 9.0], [5.55, 5.2], color=PURPLE, lw=1.2)
    arrow(ax, (9.0, 5.2), (11.35, 5.55), PURPLE)
    arrow(ax, (9.0, 5.2), (14.25, 5.55), PURPLE)

    # Bottom left: stylized tracks
    plot = fig.add_axes([0.055, 0.09, 0.43, 0.40])
    plot.set_facecolor("white")
    plot.grid(True, color=GRID, lw=0.7, alpha=0.8)
    plot.set_xticks([]); plot.set_yticks([])
    plot.set_ylabel("e [m]", fontsize=8, color=MUTED)
    plot.set_title("Qué aprende a separar", loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=8)
    t = np.linspace(0, 1, 60)
    real_tracks = [
        (2.0 + 5.8 * t, 2.0 + 0.8 * np.sin(3 * t)),
        (1.8 + 5.6 * t, 4.0 + 0.6 * np.cos(2.2 * t)),
    ]
    false_tracks = [
        (2.2 + 5.2 * t, 5.4 - 1.8 * t + 0.2 * np.sin(10 * t)),
        (3.0 + 4.6 * t, 1.0 + 2.0 * t + 0.3 * np.cos(12 * t)),
    ]
    for x, y in real_tracks:
        plot.plot(x, y, color=GREEN, lw=2.6, solid_capstyle="round")
        plot.scatter(x[::15], y[::15], color=GREEN, s=12, zorder=4)
    for x, y in false_tracks:
        plot.plot(x, y, color=RED, lw=2.4, ls=(0, (3, 2)), solid_capstyle="round")
        plot.scatter(x[::15], y[::15], color=RED, s=12, zorder=4)
    gt_x = np.concatenate([x[::15] for x, _ in real_tracks])
    gt_y = np.concatenate([y[::15] for _, y in real_tracks])
    plot.scatter(gt_x, gt_y, color="#9AA5B1", s=9, marker="x", zorder=3, label="GT")
    plot.legend(handles=[
        Line2D([0], [0], color=GREEN, lw=2.6, label="real"),
        Line2D([0], [0], color=RED, lw=2.4, ls=(0, (3, 2)), label="falso"),
        Line2D([0], [0], color="#9AA5B1", marker="x", lw=0, label="GT"),
    ], loc="upper right", frameon=False, fontsize=7.5)

    # Bottom right: probability bars
    bars = fig.add_axes([0.58, 0.09, 0.37, 0.40])
    bars.set_facecolor("white")
    names = ["real 1", "real 2", "falso 1", "falso 2"]
    probabilities = [0.86, 0.62, 0.18, 0.05]
    colors = [GREEN, GREEN, RED, RED]
    y = np.arange(len(names))
    bars.barh(y, probabilities, color=colors, height=0.55)
    bars.axvline(0.3, color=INK, lw=1.2, ls="--")
    bars.text(0.31, 3.35, "umbral 0.3", color=INK, fontsize=8, fontweight="bold")
    for index, probability in enumerate(probabilities):
        bars.text(probability + 0.02, index, f"{probability:.2f}", va="center", fontsize=8, color=MUTED)
    bars.set_yticks(y)
    bars.set_yticklabels(names, fontsize=8)
    bars.set_xlim(0, 1)
    bars.set_xlabel("P(real)", fontsize=8, color=MUTED)
    bars.set_title("Decisión por track", loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=8)
    bars.grid(True, axis="x", color=GRID, lw=0.7, alpha=0.8)
    for spine in ("top", "right"):
        bars.spines[spine].set_visible(False)

    ax.text(0.5, 7.72, "No asigna clase ni identidad: mantiene el track_id anónimo y solo decide conservar o eliminar.",
            fontsize=8.8, color=MUTED)
    ax.text(15.5, 7.72, "CV: GOSPA 78.97 → 78.85 · IDs 63 → 54 · tracks 420 → 308",
            fontsize=8.2, color=MUTED, ha="right")

    output = ROOT / "assets" / "track_classifier.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    home = Path.home() / "Descargas"
    if not home.exists():
        home = Path.home() / "Downloads"
    home.mkdir(parents=True, exist_ok=True)
    fig.savefig(home / "track_classifier.png", dpi=300, bbox_inches="tight")
    print(output)
    print(home / "track_classifier.png")


if __name__ == "__main__":
    main()
