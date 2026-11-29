"""Genera la figura explicativa del clasificador de tracks real/falso."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
GRID = "#D9E1E8"
MUTED = "#5B6770"
BLUE = "#1F4E79"
GREEN = "#2CA02C"
RED = "#C0392B"
ORANGE = "#E07B39"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def box(ax, xy, w, h, text, color, dashed=False, fontsize=9):
    ax.add_patch(
        FancyBboxPatch(
            xy, w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            linewidth=1.4,
            edgecolor=color,
            facecolor=color + "18",
            linestyle="--" if dashed else "-",
        )
    )
    ax.text(
        xy[0] + w / 2, xy[1] + h / 2, text,
        ha="center", va="center", fontsize=fontsize, color="#111111",
        linespacing=1.25,
    )


def arrow(ax, start, end, color=MUTED, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=14,
            linewidth=1.4, color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(15.5, 7.2))
    ax.axis("off")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)

    ax.text(0.3, 7.55, "track_classifier: filtrar tracks reales/falsos en el postfiltro",
            fontsize=16, fontweight="bold", color="#111111")
    ax.text(0.3, 7.15, "No asigna clase ni identidad: mantiene el track_id anónimo y solo decide conservar o eliminar.",
            fontsize=9.5, color=MUTED)

    box(ax, (0.4, 3.9), 2.6, 2.1, "Tracks anónimos\nid_0 · id_1 · id_2 · …\n\nsin clase\nsin identidad", BLUE, fontsize=9)
    box(ax, (3.6, 3.9), 3.1, 2.1,
        "Features por track\n\nhits · misses · edad\nduración · estado\naltitud · velocidad\ncovarianza · huecos",
        ORANGE, fontsize=8.8)
    box(ax, (7.4, 3.9), 2.5, 2.1,
        "Modelo logístico\n\nP(real)\n\numbral 0.3", "#8E44AD", fontsize=9)
    box(ax, (10.6, 5.05), 3.0, 1.05, "P(real) ≥ 0.3\nConservar track", GREEN, fontsize=9.5)
    box(ax, (10.6, 2.85), 3.0, 1.05, "P(real) < 0.3\nEliminar track", RED, fontsize=9.5)

    arrow(ax, (3.0, 4.95), (3.6, 4.95), BLUE)
    arrow(ax, (6.7, 4.95), (7.4, 4.95), ORANGE)
    arrow(ax, (9.9, 5.35), (10.6, 5.55), GREEN)
    arrow(ax, (9.9, 4.55), (10.6, 3.35), RED)

    ax.text(0.4, 2.4, "Entrenamiento en test", fontsize=10, fontweight="bold", color="#111111")
    ax.text(0.4, 2.05, "Track real si se acerca al GT al menos un 20 % de su vida;\nsi no, track falso.",
            fontsize=8.6, color=MUTED)
    ax.text(0.4, 1.35, "Validación leave-one-split_group-out", fontsize=10, fontweight="bold", color="#111111")
    ax.text(0.4, 1.0, "Entrena con 5 grupos y predice el que deja fuera.\nModelo final: todo test → eval.",
            fontsize=8.6, color=MUTED)

    ax.text(10.6, 2.2, "Resultado CV", fontsize=10, fontweight="bold", color="#111111", va="top")
    ax.text(10.6, 1.95, "GOSPA 78.97 → 78.85\nRecall igual · falsos 0.622 → 0.603\nIDs 63 → 54 · tracks 420 → 308",
            fontsize=8.7, color=MUTED, va="top")

    fig.tight_layout()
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
