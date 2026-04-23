"""Matplotlib / seaborn plotting for integrated-gradient attribution.

Heavy imports are inside the functions so the rest of the package stays
importable on machines without matplotlib/seaborn.
"""

from __future__ import annotations

import numpy as np


def IGplot(results, input_type, output_type, savefig=None, title="Integrated Gradient Visualisation",
           cmap_color="PuOr", return_fig=False):
    import matplotlib.pyplot as plt
    import seaborn as sns

    src = results["src"]
    predicted = results["pred"]
    ig_grid = results["IG"]

    fig, axs = plt.subplots(
        nrows=2, ncols=1, gridspec_kw={"height_ratios": [10, 1]},
        figsize=(10, 10), dpi=400, facecolor="white",
    )
    axh = sns.heatmap(
        ig_grid,
        yticklabels=predicted.split(),
        xticklabels=[None for _ in src.split()],
        annot=None, fmt="s", ax=axs[0],
        vmax=1, vmin=-1, linewidth=0.6, square=False,
        cmap=cmap_color,
        cbar_kws={"location": "top", "orientation": "horizontal"},
    )
    axh.figure.axes[-1].xaxis.label.set_size(13)
    sns.heatmap(
        np.expand_dims(ig_grid.sum(axis=0).round(2), axis=0),
        annot=True,
        yticklabels=["Total"],
        xticklabels=src.split(),
        linewidth=0.6,
        vmax=1, vmin=-1,
        ax=axs[1], cbar=False, square=True,
        cmap=cmap_color,
    )
    axs[1].set_title("Total weights", fontsize=13)
    fig.suptitle(title, fontsize=15)
    axs[0].set_ylabel(output_type, fontsize=13)
    axs[1].set_xlabel(input_type, fontsize=13)
    fig.tight_layout()
    if savefig:
        fig.savefig(savefig)
    if return_fig:
        return fig
    return None


def Attn_plot(src, predicted, attn, input_type, output_type, savefig=None, cmap_color="Purples", return_fig=False):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axs = plt.subplots(
        nrows=2, ncols=1, gridspec_kw={"height_ratios": [10, 2]},
        figsize=(10, 10), dpi=400, facecolor="white",
    )
    axh = sns.heatmap(
        attn,
        yticklabels=predicted.split(),
        xticklabels=[None for _ in src.split()],
        annot=None, fmt="s", ax=axs[0],
        vmax=1, linewidth=0.6, square=False, cmap=cmap_color,
        cbar_kws={"location": "top", "orientation": "horizontal"},
    )
    axh.figure.axes[-1].xaxis.label.set_size(13)
    sns.heatmap(
        np.expand_dims(attn.sum(axis=0).round(2), axis=0),
        annot=True, yticklabels=["Total"], xticklabels=src.split(),
        linewidth=0.6, ax=axs[1], cbar=False, square=True, cmap=cmap_color,
    )
    axs[1].set_title("Total attention weights", fontsize=13)
    fig.suptitle("Attention Visualisation", fontsize=15)
    axs[0].set_ylabel(output_type, fontsize=13)
    axs[1].set_xlabel(input_type, fontsize=13)
    fig.tight_layout()
    if savefig:
        fig.savefig(savefig)
    if return_fig:
        return fig
    return None
