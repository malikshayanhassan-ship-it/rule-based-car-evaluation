"""
figures.py - Publication figures for the paper (matplotlib, 300 dpi PNG).

Colour use: one fixed categorical colour per system (never re-assigned),
a single-hue sequential ramp for the confusion matrices, recessive grids,
and no dual axes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .data import CLASSES  # noqa: E402

COLOURS = {"Expert system": "#257de0", "PRISM": "#f47230", "Hybrid": "#00b894",
           "OneR": "#9c9c9c", "ZeroR": "#c8c8c8"}
LABELS = {"Expert system": "A: Expert system", "PRISM": "B: PRISM", "Hybrid": "C: Hybrid"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.edgecolor": "#b5b5b5",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Figure 1 - system architecture
# --------------------------------------------------------------------------- #
def _box(ax, x, y, w, h, text, fc="#ffffff", ec="#b5b5b5", tc=TEXT, bold=False, size=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.25)


def _arrow(ax, p, q, colour="#8a8a8a", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                 color=colour, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1))


def plot_architecture(path, es):
    blue, orange, aqua = COLOURS["Expert system"], COLOURS["PRISM"], COLOURS["Hybrid"]
    blue_bg, orange_bg, aqua_bg = "#e8f1fc", "#fdeee6", "#e0f6f1"
    fig, ax = plt.subplots(figsize=(7.0, 4.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-8, 62)
    ax.axis("off")

    # ---------- (a) expert system ----------
    ax.text(0, 60.5, "(a) System A: forward-chaining expert system", fontsize=8.6,
            fontweight="bold", color=TEXT, va="top")
    counts = {}
    for r in es.rules:
        counts[r.conclusion[0]] = counts.get(r.conclusion[0], 0) + 1
    ins = [("buying", 1), ("maint", 9.5), ("doors", 18), ("persons", 26.5), ("lug_boot", 35), ("safety", 43.5)]
    for name, x in ins:
        _box(ax, x, 15, 7, 3.6, name, size=7)
    _box(ax, 1.2, 25, 15.6, 5.4, f"PRICE\n{counts['price']} rules (P1-P11)", fc=blue_bg, ec=blue)
    _box(ax, 21.5, 25, 18, 5.4, f"COMFORT\n{counts['comfort']} rules (C1-C7)", fc=blue_bg, ec=blue)
    _box(ax, 27, 35.5, 18, 5.4, f"TECH\n{counts['tech']} rules (T1-T8)", fc=blue_bg, ec=blue)
    _box(ax, 13, 46, 18, 5.4, f"CAR (goal)\n{counts['car']} rules (K1-K8)", fc=blue, ec=blue, tc="#ffffff", bold=True)
    for x in (4.5, 13):
        _arrow(ax, (x, 18.9), (9.25 if x < 10 else 11, 24.7))
    for x in (21.5, 30, 38.5):
        _arrow(ax, (x, 18.9), (30.5, 24.7))
    _arrow(ax, (47, 18.9), (40, 35.2))
    _arrow(ax, (30.5, 30.7), (33, 35.2))
    _arrow(ax, (9.25, 30.7), (18, 45.7))
    _arrow(ax, (36, 41.2), (27, 45.7))
    ax.text(0.5, 12.2, "Inference cycle: MATCH rules against working memory  >\n"
                       "RESOLVE conflicts by salience (5 veto rules), then\n"
                       "specificity, then order  >  ACT: assert the new fact.\n"
                       f"{len(es.rules)} hand-written rules; no class labels used to build them.",
            fontsize=6.9, color=TEXT2, va="top", linespacing=1.35)

    # ---------- (b) PRISM ----------
    x0 = 55
    ax.text(x0, 60.5, "(b) System B: PRISM rule induction", fontsize=8.6, fontweight="bold",
            color=TEXT, va="top")
    steps = [
        (51, "For each class c (unacc, acc, good, vgood)"),
        (43.5, "E = all training instances"),
        (36, "Grow rule: add the attribute = value test\nwith the highest p(c | rule) on covered E"),
        (27.5, "Rule covers only class c?\n(no: keep adding tests)"),
        (19.5, "Store rule; remove covered instances from E"),
        (12, "Any class-c instance left in E?\n(yes: grow another rule)"),
    ]
    w = 39
    for i, (y, t) in enumerate(steps):
        h = 5.2 if "\n" in t else 4.2
        _box(ax, x0 + 2, y - h / 2, w, h, t, fc=orange_bg if i in (2, 4) else "#ffffff",
             ec=orange if i in (2, 4) else "#b5b5b5", size=7)
    for (ya, ta), (yb, tb) in zip(steps[:-1], steps[1:]):
        ha = (5.2 if "\n" in ta else 4.2) / 2
        hb = (5.2 if "\n" in tb else 4.2) / 2
        _arrow(ax, (x0 + 2 + w / 2, ya - ha - 0.4), (x0 + 2 + w / 2, yb + hb + 0.4))
    _arrow(ax, (x0 + 2 + w + 0.6, 27.5), (x0 + 2 + w + 0.6, 36), colour=orange, rad=0.6)
    _arrow(ax, (x0 + 1.4, 12), (x0 + 1.4, 36), colour=orange, rad=-0.35)

    # ---------- (c) hybrid ----------
    ax.add_patch(FancyBboxPatch((0.5, -7.4), 99, 6.2, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=aqua_bg, ec=aqua, lw=0.9))
    ax.text(2, -4.3, "(c) System C\n(extension)", fontsize=7.6, fontweight="bold", color=TEXT,
            va="center", linespacing=1.25)
    ax.text(17, -4.3, "If any PRISM rule covers the car, use PRISM's decision; otherwise ask the expert system.\n"
                      "The expert knowledge replaces PRISM's uninformed majority-class default rule.",
            fontsize=7.2, color=TEXT, va="center", linespacing=1.35)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2 - confusion matrices
# --------------------------------------------------------------------------- #
def plot_confusions(cms, path):
    names = ["Expert system", "PRISM", "Hybrid"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    for ax, name in zip(axes, names):
        cm = np.array(cms[name])
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7.6,
                        color="#ffffff" if norm[i, j] > 0.55 else TEXT)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{LABELS[name]}  (accuracy {acc:.1%})", fontsize=8.2)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES if name == names[0] else [""] * 4)
        ax.set_xlabel("Predicted class")
        if name == names[0]:
            ax.set_ylabel("Actual class")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.text(0.5, -0.06, "Counts from one repetition of stratified 10-fold CV (n = 1,728); "
                         "shading = row-normalised recall.", ha="center", fontsize=7, color=TEXT2)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3 - per-class F1
# --------------------------------------------------------------------------- #
def plot_per_class_f1(reps, path):
    names = ["Expert system", "PRISM", "Hybrid"]
    support = {"unacc": 1210, "acc": 384, "good": 69, "vgood": 65}
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    width = 0.25
    x = np.arange(len(CLASSES))
    for k, name in enumerate(names):
        sub = reps[reps.model == name]
        means = [sub[f"f1_{c}"].mean() for c in CLASSES]
        sds = [sub[f"f1_{c}"].std() for c in CLASSES]
        ax.bar(x + (k - 1) * (width + 0.02), means, width, color=COLOURS[name], label=LABELS[name],
               yerr=sds, error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#555555"})
    ax.set_xticks(x, [f"{c}\n(n = {support[c]})" for c in CLASSES])
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    _grid(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=7.6)
    ax.text(1.0, -0.30, "Mean of 10 repetitions of 10-fold CV; error bars = 1 SD.", transform=ax.transAxes,
            ha="right", fontsize=6.8, color=TEXT2)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4 - learning curves
# --------------------------------------------------------------------------- #
def plot_learning_curve(lc, path):
    names = ["Expert system", "PRISM", "Hybrid"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["(a) Accuracy", "(b) Macro-averaged F1"]):
        for name in names:
            g = lc[lc.model == name].groupby("fraction")[metric]
            m, s = g.mean(), g.std()
            xs = m.index.to_numpy() * 100
            ax.plot(xs, m.values, color=COLOURS[name], lw=1.6, marker="o", ms=3.2, label=LABELS[name])
            ax.fill_between(xs, m.values - s.values, m.values + s.values, color=COLOURS[name], alpha=0.13, lw=0)
        ax.set_xscale("log")
        ticks = [1, 2, 5, 10, 20, 30, 50, 90]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training set size (% of 1,728 cars)")
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_ylabel("Score on held-out cars")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=7.6)
    fig.text(0.5, -0.04, "Mean of 30 stratified random splits per size; bands = 1 SD. "
                         "The expert system is not trained, so its curve is flat.",
             ha="center", fontsize=6.8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 5 - label noise
# --------------------------------------------------------------------------- #
def plot_noise(nz, path):
    names = ["Expert system", "PRISM", "Hybrid"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    for ax, metric, title in zip(axes[:2], ["accuracy", "macro_f1"], ["(a) Accuracy", "(b) Macro-averaged F1"]):
        for name in names:
            g = nz[nz.model == name].groupby("noise")[metric]
            m, s = g.mean(), g.std()
            xs = m.index.to_numpy() * 100
            ax.plot(xs, m.values, color=COLOURS[name], lw=1.6, marker="o", ms=3.2, label=LABELS[name])
            ax.fill_between(xs, m.values - s.values, m.values + s.values, color=COLOURS[name], alpha=0.13, lw=0)
        ax.set_xlabel("Training labels corrupted (%)")
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_ylabel("Score on clean test labels")
    g = nz[nz.model == "PRISM"].groupby("noise")["n_rules"]
    xs = g.mean().index.to_numpy() * 100
    axes[2].bar(xs, g.mean().values, width=3.2, color=COLOURS["PRISM"])
    axes[2].set_title("(c) PRISM rule-set size", loc="left")
    axes[2].set_xlabel("Training labels corrupted (%)")
    axes[2].set_ylabel("Rules induced")
    axes[2].set_xticks(xs)
    _grid(axes[2])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=7.6)
    fig.text(0.5, -0.05, "5 repetitions of stratified 10-fold CV per noise level; bands = 1 SD.",
             ha="center", fontsize=6.8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
