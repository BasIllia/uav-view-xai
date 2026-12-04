"""Графіки для веб-застосунку та для тексту роботи (matplotlib, без вікон)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 110})


def fig_cam(img: np.ndarray, heat: np.ndarray, title: str = "") -> plt.Figure:
    """Зображення, карта важливості та їх накладення."""
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.6))
    ax[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Вхід")
    ax[1].imshow(heat, cmap="jet", vmin=0, vmax=1)
    ax[1].set_title("Карта важливості")
    ax[2].imshow(img, cmap="gray", vmin=0, vmax=1)
    ax[2].imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax[2].set_title(title or "Накладення")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    return fig


def fig_heatmap(M: np.ndarray, rows: list[str], cols: list[str], title: str = "",
                fmt: str = "{:.2f}", cmap: str = "viridis", vmin=None, vmax=None,
                figsize=None, cbar_label: str = "") -> plt.Figure:
    figsize = figsize or (max(4.5, 0.9 * len(cols) + 2), max(2.5, 0.55 * len(rows) + 1.2))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    lo, hi = np.nanmin(M), np.nanmax(M)
    mid = (lo + hi) / 2 if vmin is None else (vmin + (vmax if vmax is not None else hi)) / 2
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] < mid else "black")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if cbar_label:
        cb.set_label(cbar_label)
    fig.tight_layout()
    return fig


def fig_bars(values: dict[str, float], errs: dict[str, float] | None = None, title: str = "",
             ylabel: str = "", highlight: tuple = ()) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3))
    names = list(values)
    colors = ["#d95f02" if n in highlight else "#4c72b0" for n in names]
    ax.bar(names, [values[n] for n in names], yerr=[errs[n] for n in names] if errs else None,
           color=colors, capsize=3)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def fig_sweep(Phi: np.ndarray, view_names: list[str], group_names: list[str], title: str = "") -> plt.Figure:
    """Стовпчики часток значущості по групах для кожного ракурсу."""
    M, P = Phi.shape
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.8 / M
    for a in range(M):
        ax.bar(np.arange(P) + a * w - 0.4 + w / 2, np.nan_to_num(Phi[a]), w, label=view_names[a])
    ax.set_xticks(range(P), group_names, rotation=20, ha="right")
    ax.set_ylabel("Частка значущості")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig
