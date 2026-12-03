"""Genera la figura explicativa de `shape_merge`.

Compara un duplicado con la misma forma (trasladado, girado y escalado) con un
track de forma distinta. Muestra la alineación de Procrustes, el coste DTW y la
firma GFT del grafo kNN, y la decisión de fusionar o conservar.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "shape_merge.png"

A = "#1F4E79"
B = "#2CA02C"
C = "#E07B39"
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


def _procrustes(left: np.ndarray, right: np.ndarray):
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    covariance = left_centered.T @ right_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        vt[-1, :] *= -1.0
        rotation = u @ vt
    denominator = float(np.sum(left_centered**2))
    scale = float(np.sum(right_centered * (left_centered @ rotation.T))) / denominator
    aligned = scale * (left_centered @ rotation.T)
    rms = float(np.sqrt(np.mean(np.sum((aligned - right_centered) ** 2, axis=1))))
    return aligned, right_centered, rms


def _dtw(left: np.ndarray, right: np.ndarray, band: int = 8) -> float:
    n_left, n_right = len(left), len(right)
    infinity = 1.0e18
    cost = np.full((n_left + 1, n_right + 1), infinity)
    cost[0, 0] = 0.0
    for i in range(1, n_left + 1):
        for j in range(max(1, i - band), min(n_right, i + band) + 1):
            distance = float(np.linalg.norm(left[i - 1] - right[j - 1]))
            cost[i, j] = distance + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n_left, n_right] / max(n_left, n_right))


def _gft(positions: np.ndarray, neighbors: int = 6) -> np.ndarray:
    centered = positions - positions.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    centered = centered / scale
    n_points = len(centered)
    distances = np.linalg.norm(centered[:, None, :] - centered[None, :, :], axis=2)
    weights = np.zeros((n_points, n_points))
    for index in range(n_points):
        nearest = np.argsort(distances[index])[1 : neighbors + 1]
        sigma = float(np.median(distances[index, nearest])) + 1.0e-9
        for other in nearest:
            weight = float(np.exp(-(distances[index, other] ** 2) / (2.0 * sigma**2)))
            weights[index, other] = max(weights[index, other], weight)
            weights[other, index] = weights[index, other]
    degree = weights.sum(axis=1)
    inverse = 1.0 / np.sqrt(np.maximum(degree, 1.0e-12))
    laplacian = np.eye(n_points) - np.diag(inverse) @ weights @ np.diag(inverse)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    features = list(eigenvalues[:8])
    for axis in range(3):
        features.extend(np.abs((eigenvectors.T @ centered[:, axis])[:8]))
    descriptor = np.asarray(features)
    return descriptor / (float(np.linalg.norm(descriptor)) + 1.0e-12)


def main() -> None:
    t = np.linspace(0.0, 1.0, 160)
    reference = np.column_stack([
        70.0 * t,
        26.0 * np.sin(2.0 * np.pi * 1.1 * t) + 9.0 * np.sin(2.0 * np.pi * 2.7 * t),
        24.0 + 7.0 * np.sin(2.0 * np.pi * 1.4 * t + 0.5),
    ])
    angle = np.deg2rad(20.0)
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    duplicate = 0.92 * reference @ rotation.T + np.array([18.0, -12.0, 4.0])
    different = np.column_stack([
        70.0 * t,
        44.0 * np.sin(2.0 * np.pi * 1.8 * t) + 8.0 * np.cos(2.0 * np.pi * 4.2 * t),
        24.0 + 14.0 * np.sin(2.0 * np.pi * 2.3 * t + 0.3),
    ])

    aligned_dup, ref_centered, rms_dup = _procrustes(reference, duplicate)
    aligned_diff, _, rms_diff = _procrustes(reference, different)
    dtw_dup = _dtw(aligned_dup, duplicate - duplicate.mean(axis=0))
    dtw_diff = _dtw(aligned_diff, different - different.mean(axis=0))
    gft_dup = float(np.linalg.norm(_gft(reference) - _gft(duplicate)))
    gft_diff = float(np.linalg.norm(_gft(reference) - _gft(different)))

    fig = plt.figure(figsize=(15.0, 9.2))
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.98, bottom=0.06, top=0.83,
                          hspace=0.22, wspace=0.24, height_ratios=[1.25, 2.7],
                          width_ratios=[1.0, 1.0, 1.05])
    ax_eq = fig.add_subplot(gs[0, :])
    ax_eq.axis("off")
    ax_before = fig.add_subplot(gs[1, 0])
    ax_align = fig.add_subplot(gs[1, 1])
    ax_score = fig.add_subplot(gs[1, 2])

    ax_before.plot(reference[:, 0], reference[:, 1], color=A, lw=2.8, label="track A")
    ax_before.plot(duplicate[:, 0], duplicate[:, 1], color=B, lw=2.4, linestyle="--",
                   label="B: misma forma (girada, escalada, trasladada)")
    ax_before.plot(different[:, 0], different[:, 1], color=C, lw=2.4, linestyle=":",
                   label="C: forma distinta")
    ax_before.set_title("(a) Antes: ¿qué track es duplicado?", loc="left")
    ax_before.legend(frameon=False, fontsize=8.2, loc="upper left")
    _style(ax_before)

    ax_align.plot(ref_centered[:, 0], ref_centered[:, 1], color=A, lw=2.8, label="A")
    ax_align.plot(aligned_dup[:, 0], aligned_dup[:, 1], color=B, lw=2.2, linestyle="--",
                  label=f"B tras Procrustes (RMS {rms_dup:.1f} m)")
    ax_align.plot(aligned_diff[:, 0], aligned_diff[:, 1], color=C, lw=2.2, linestyle=":",
                  label=f"C tras Procrustes (RMS {rms_diff:.1f} m)")
    ax_align.set_title("(b) Procrustes + DTW sobre el solape", loc="left")
    ax_align.legend(frameon=False, fontsize=8.2, loc="upper left")
    _style(ax_align)

    labels = ["Procrustes\nRMS", "DTW\ncoste", "GFT\ndistancia"]
    thresholds = [25.0, 30.0, 0.35]
    values_dup = [rms_dup, dtw_dup, gft_dup]
    values_diff = [rms_diff, dtw_diff, gft_diff]
    x = np.arange(len(labels))
    width = 0.34
    ax_score.bar(x - width / 2, [v / th for v, th in zip(values_dup, thresholds)],
                 width, color=B, alpha=0.75, label="A–B: se fusiona")
    ax_score.bar(x + width / 2, [v / th for v, th in zip(values_diff, thresholds)],
                 width, color=C, alpha=0.75, label="A–C: se conserva")
    ax_score.axhline(1.0, color=MUTED, lw=1.4, linestyle="--")
    ax_score.text(len(labels) - 0.5, 1.04, "umbral", color=MUTED, fontsize=8.5,
                   ha="right")
    ax_score.set_xticks(x)
    ax_score.set_xticklabels(labels, fontsize=8.2)
    ax_score.set_ylabel("valor / umbral")
    ax_score.set_ylim(0.0, max(2.0, max([v / th for v, th in zip(values_dup + values_diff, thresholds * 2)])) * 1.12)
    ax_score.set_title("(c) Firma de forma y decisión", loc="left")
    ax_score.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax_score.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_score.tick_params(labelsize=8)
    for spine in ax_score.spines.values():
        spine.set_color(GRID)

    panel = FancyBboxPatch(
        (0.005, 0.02), 0.99, 0.94,
        transform=ax_eq.transAxes, boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.0, edgecolor=GRID, facecolor="#F7F9FC",
    )
    ax_eq.add_patch(panel)

    ax_eq.text(0.018, 0.90, "Regla de decisión", transform=ax_eq.transAxes,
               fontsize=10.5, fontweight="bold", color=A, va="top")
    ax_eq.text(
        0.018, 0.82,
        r"$\mathrm{merge}(A,B)\;\Leftrightarrow\;"
        r"\mathrm{RMS}_{\mathrm{Proc}}(A,B)\leq\tau_R\;\wedge\;"
        r"\mathrm{DTW}(A,B)\leq\tau_D$",
        transform=ax_eq.transAxes, fontsize=11.0, color="#111111", va="top",
    )
    ax_eq.text(
        0.018, 0.73,
        r"$\wedge\;\|\phi(A)-\phi(B)\|_2\leq\tau_G$",
        transform=ax_eq.transAxes, fontsize=11.0, color="#111111", va="top",
    )
    ax_eq.text(
        0.54, 0.82,
        "Se fusionan A y B solo si pasan las tres pruebas:\n"
        "forma (RMS), tiempo (DTW) y geometría fina (GFT).",
        transform=ax_eq.transAxes, fontsize=8.4, color=MUTED, va="top",
        linespacing=1.35,
    )

    ax_eq.text(0.018, 0.56, "Procrustes: superpone A sobre B quitando posición, giro y escala; mismo objeto ⇒ RMS pequeño",
               transform=ax_eq.transAxes, fontsize=8.6, color=MUTED, va="top")
    ax_eq.text(
        0.018, 0.48,
        r"$\mathrm{RMS}_{\mathrm{Proc}}=\min_{s,R,t}\sqrt{\frac{1}{N}\sum_i"
        r"\|sR(x_i^A-\mu_A)+t-(x_i^B-\mu_B)\|^2}$",
        transform=ax_eq.transAxes, fontsize=8.9, color="#111111", va="top",
    )

    ax_eq.text(0.018, 0.34, "DTW: busca el mejor alineamiento temporal (estira/comprime el tiempo); misma forma ⇒ coste espacial bajo",
               transform=ax_eq.transAxes, fontsize=8.6, color=MUTED, va="top")
    ax_eq.text(
        0.018, 0.26,
        r"$\mathrm{DTW}(A,B)=\min_{\pi}\frac{1}{|\pi|}\sum_{(i,j)\in\pi}"
        r"\|x_i^A-x_j^B\|_2$",
        transform=ax_eq.transAxes, fontsize=8.9, color="#111111", va="top",
    )

    ax_eq.text(0.54, 0.56, "GFT: firma espectral del grafo kNN",
               transform=ax_eq.transAxes, fontsize=8.6, color=MUTED, va="top")
    ax_eq.text(
        0.54, 0.48,
        r"$L=I-D^{-1/2}WD^{-1/2}$",
        transform=ax_eq.transAxes, fontsize=8.9, color="#111111", va="top",
    )
    ax_eq.text(
        0.54, 0.40,
        r"$W_{ij}=\exp(-\|x_i-x_j\|^2/(2\sigma_i^2))$",
        transform=ax_eq.transAxes, fontsize=8.9, color="#111111", va="top",
    )
    ax_eq.text(
        0.54, 0.32,
        r"$\phi(A)=[\lambda_{1:k},\,|U^\top x^A|_{1:k}]$",
        transform=ax_eq.transAxes, fontsize=8.9, color="#111111", va="top",
    )
    gft_text = (
        "Uᵀxᴬ proyecta la trayectoria sobre los modos del grafo y se queda con k autovalores y k coeficientes (k=8). "
        "λ dice cómo es el grafo (conectividad/forma); |Uᵀxᴬ| dice cómo usa la trayectoria esos modos; "
        "||φ(A)−φ(B)|| pequeño ⇒ misma geometría fina."
    )
    ax_eq.text(
        0.54, 0.22,
        textwrap.fill(gft_text, width=120),
        transform=ax_eq.transAxes, fontsize=6.8, color=MUTED, va="top",
        linespacing=1.25,
    )

    ax_eq.text(
        0.018, 0.09,
        r"$\tau_R=25\ \mathrm{m},\quad \tau_D=30\ \mathrm{m},\quad \tau_G=0.35$",
        transform=ax_eq.transAxes, fontsize=8.4, color="#111111", va="top",
    )

    fig.text(0.05, 0.985, "shape_merge: Procrustes + DTW + GFT para duplicados no co-locados",
             fontsize=18, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.05, 0.945,
             "La ecuación de decisión combina tres distancias; cada una elimina un tipo de ambigüedad.",
             fontsize=10, color=MUTED, ha="left", va="top")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.16)
    print(OUT)
    print("dup", rms_dup, dtw_dup, gft_dup, "diff", rms_diff, dtw_diff, gft_diff)


def _style(ax):
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_xlabel("Este [m]")
    ax.set_ylabel("Norte [m]")
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)


if __name__ == "__main__":
    main()
