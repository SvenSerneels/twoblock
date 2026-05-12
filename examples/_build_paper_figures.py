"""Generate publication-grade PDF figures for the tbtree paper.

Outputs into ``~/Dropbox/texfiles/ArtS43_TBTREE/figures/``:

* ``fig1_sim_pruning_effect.pdf`` -- Scenario B pruning effect on
  regime recovery (F_1) and leaf count, four impurity x pruning combos.
* ``fig2_energy_dendrogram.pdf`` -- the 10-leaf variant-B tree on the
  UCI energy-efficiency dataset.
* ``fig3_energy_score_scatter.pdf`` -- root-model (t1, u1) plane with
  leaf coloring for variant B.
* ``fig4_energy_pred_vs_obs.pdf`` -- per-leaf predicted-vs-observed
  for heating and cooling load (variant B).
* ``fig5_gasturbine_pred_vs_obs.pdf`` -- per-leaf NOx predicted-vs-observed
  for variant F (slope impurity, pruning on) on the 2015 hold-out.

Run from the project root::

    .venv/bin/python examples/_build_paper_figures.py
"""
from __future__ import annotations

import pathlib
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as ps
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, r2_score

from twoblock import tbtree, twoblock

warnings.filterwarnings("ignore")


# ----- publication-grade style -------------------------------------------
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["DejaVu Serif", "Computer Modern Roman"],
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    10,
    "legend.fontsize":   8,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "mathtext.fontset":  "cm",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.7,
    "lines.linewidth":   1.2,
    "patch.linewidth":   0.4,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.02,
})


FIG_DIR = pathlib.Path.home() / "Dropbox/texfiles/ArtS43_TBTREE/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Helpers
# ============================================================================
def _leaf_colors(n: int) -> list:
    """Colorblind-safe, greyscale-friendly palette for leaves."""
    base = plt.get_cmap("tab10").colors
    if n <= 10:
        return list(base[:n])
    cmap = plt.get_cmap("tab20").colors
    return list(cmap[:n])


def _draw_dendrogram(ax, root_node, *, height_attr="cost_"):
    """Lay out a binary tbtree as a hierarchical dendrogram.

    Leaves are placed at unit-spaced x-positions in in-order traversal.
    Internal nodes are centred on their children. The vertical coordinate
    of an internal node is its ``cost_`` (= merge_height_); leaves are
    drawn at the cost of their deepest descending split.
    """
    leaves = []

    def _collect_leaves(node):
        if node.is_leaf_:
            leaves.append(node)
            return
        _collect_leaves(node.left_)
        _collect_leaves(node.right_)

    _collect_leaves(root_node)
    leaf_to_x = {id(lf): float(i) for i, lf in enumerate(leaves)}
    colours = _leaf_colors(len(leaves))

    leaf_y = 0.0   # leaves sit on y = 0

    def _layout(node):
        if node.is_leaf_:
            return leaf_to_x[id(node)], leaf_y
        xL, yL = _layout(node.left_)
        xR, yR = _layout(node.right_)
        x = 0.5 * (xL + xR)
        y = float(getattr(node, height_attr))
        # vertical line for left child
        ax.plot([xL, xL], [yL, y], color="0.2", lw=0.9)
        # vertical line for right child
        ax.plot([xR, xR], [yR, y], color="0.2", lw=0.9)
        # horizontal connector at parent height
        ax.plot([xL, xR], [y, y], color="0.2", lw=0.9)
        return x, y

    _layout(root_node)
    # leaf labels with color swatches
    for i, lf in enumerate(leaves):
        ax.scatter([i], [leaf_y], s=22, color=colours[i],
                   edgecolor="black", linewidth=0.4, zorder=4)
        ax.text(i, leaf_y - 0.04, f"L{i+1}\n(n={len(lf.members_)})",
                ha="center", va="top", fontsize=7,
                color=colours[i])

    ax.set_xlim(-0.5, len(leaves) - 0.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("split cost")


def _regime_f1(tree, X, regime_true) -> float:
    leaf = tree.apply(X)
    leaves = np.unique(leaf)
    regimes = np.unique(regime_true)
    cm = np.zeros((len(leaves), len(regimes)), dtype=int)
    for i, lf in enumerate(leaves):
        for j, rg in enumerate(regimes):
            cm[i, j] = np.sum((leaf == lf) & (regime_true == rg))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {leaves[i]: regimes[j] for i, j in zip(row_ind, col_ind)}
    y_pred = np.array([mapping.get(lf, -1) for lf in leaf])
    return f1_score(regime_true, y_pred, average="macro")


# ============================================================================
# Figure 1 -- Simulation Scenario B pruning effect
# ============================================================================
def make_regime_data(n_per_regime=100, p_x=10, p_y=3, noise=0.15,
                     y_mean_scale=2.0, seed=0):
    rng = np.random.default_rng(seed)
    n_regimes = 4
    centers = rng.normal(scale=2.0, size=(n_regimes, p_x))
    y_means = rng.normal(scale=y_mean_scale, size=(n_regimes, p_y))
    Xs, Ys, regimes = [], [], []
    for k in range(n_regimes):
        Pk, _ = np.linalg.qr(rng.normal(size=(p_x, 2)))
        Qk = rng.normal(size=(p_y, 2))
        T = rng.normal(size=(n_per_regime, 2))
        Xk = centers[k] + T @ Pk.T + noise * rng.normal(size=(n_per_regime, p_x))
        Yk = y_means[k] + T @ Qk.T + noise * rng.normal(size=(n_per_regime, p_y))
        Xs.append(Xk); Ys.append(Yk)
        regimes.append(np.full(n_per_regime, k))
    X = np.vstack(Xs); Y = np.vstack(Ys); regime = np.concatenate(regimes)
    perm = rng.permutation(len(X))
    return X[perm], Y[perm], regime[perm]


def figure_1_simulation():
    X, Y, regime = make_regime_data(seed=0)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    k = int(0.7 * len(X))
    Xtr, Xte = X[idx[:k]], X[idx[k:]]
    Ytr, Yte = Y[idx[:k]], Y[idx[k:]]
    rte = regime[idx[k:]]

    cfgs = [
        ("var, $\\tau_{\\mathrm{cv}}=-1$", "variance", -1.0),
        ("var, $\\tau_{\\mathrm{cv}}=0.01$", "variance", 0.01),
        ("slope, $\\tau_{\\mathrm{cv}}=-1$", "slope", -1.0),
        ("slope, $\\tau_{\\mathrm{cv}}=0.01$", "slope", 0.01),
    ]
    rows = []
    for label, imp, tol in cfgs:
        tree = tbtree(
            base="twoblock", n_components_x=2,
            max_depth=3, n_min=15, scale="std",
            search="exhaustive", impurity=imp, gamma=0.0,
            cv=3, cv_tol=tol, verbose=False,
        ).fit(Xtr, Ytr)
        yp = tree.predict(Xte)
        r2 = r2_score(Yte, yp, multioutput="uniform_average")
        f1 = _regime_f1(tree, Xte, rte)
        rows.append((label, tree.n_leaves_, float(r2), float(f1)))

    labels = [r[0] for r in rows]
    leaves = [r[1] for r in rows]
    f1s    = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(5.5, 3.1))
    x = np.arange(len(labels))
    width = 0.6
    bars = ax.bar(x, f1s, width=width,
                  color=["#4C72B0", "#4C72B0", "#DD8452", "#DD8452"],
                  edgecolor="black", linewidth=0.5,
                  hatch=[None, "////", None, "////"])
    # annotate leaf count + F1 on each bar
    for i, (b, n_lv, f1) in enumerate(zip(bars, leaves, f1s)):
        ax.text(b.get_x() + b.get_width() / 2, f1 + 0.015,
                f"$F_1$={f1:.2f}\n{n_lv} leaves",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"regime $F_1$")
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
    # legend explaining hatching
    leg_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white",
                      edgecolor="black", linewidth=0.6, label="pruning off"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white",
                      edgecolor="black", linewidth=0.6, hatch="////",
                      label="pruning on"),
    ]
    ax.legend(handles=leg_elements, loc="upper left", frameon=False,
              fontsize=7.5)
    ax.set_title("Scenario B: regime-jump mixture, $\\sigma_\\varepsilon = 0.15$")
    plt.savefig(FIG_DIR / "fig1_sim_pruning_effect.pdf")
    plt.close(fig)
    print("wrote fig1_sim_pruning_effect.pdf  rows:", rows)


# ============================================================================
# Energy efficiency: shared fit
# ============================================================================
def _fit_energy_treeB():
    df = ps.read_csv("data/energy_efficiency.csv")
    x_cols = ["relative_compactness", "surface_area", "wall_area", "roof_area",
              "overall_height", "orientation", "glazing_area",
              "glazing_area_distribution"]
    y_cols = ["heating_load", "cooling_load"]
    X = df[x_cols]; Y = df[y_cols]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    n_train = int(0.8 * len(X))
    tr, te = idx[:n_train], idx[n_train:]
    Xt, Yt = X.iloc[tr].reset_index(drop=True), Y.iloc[tr].reset_index(drop=True)
    Xv, Yv = X.iloc[te].reset_index(drop=True), Y.iloc[te].reset_index(drop=True)

    tree = tbtree(
        base="twoblock", n_components_x=5, n_components_y=2,
        max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
        cv=5, cv_tol=0.01, verbose=False,
    ).fit(Xt, Yt)
    return tree, Xt, Yt, Xv, Yv, y_cols


# ============================================================================
# Figure 2 -- energy efficiency dendrogram (variant B)
# ============================================================================
def figure_2_energy_dendrogram(tree):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _draw_dendrogram(ax, tree.tree_)
    ax.set_title("UCI energy efficiency: tbtree-B "
                 "(variance impurity, $\\tau_{\\mathrm{cv}}=0.01$, "
                 f"{tree.n_leaves_} leaves, depth {tree.depth_})",
                 fontsize=9.5, pad=4)
    plt.savefig(FIG_DIR / "fig2_energy_dendrogram.pdf")
    plt.close(fig)
    print("wrote fig2_energy_dendrogram.pdf")


# ============================================================================
# Figure 3 -- energy efficiency score scatter (variant B)
# ============================================================================
def figure_3_energy_score_scatter(tree, Xv, Yv):
    root_model = tree.tree_.model_
    Xv_arr = Xv.values
    Xc = (Xv_arr - root_model.x_loc_) / root_model.x_sca_
    Yc = (Yv.values - root_model.y_loc_) / root_model.y_sca_
    t1 = Xc @ np.asarray(root_model.x_weights_)[:, 0]
    u1 = Yc @ np.asarray(root_model.y_weights_)[:, 0]

    leaf_ids = tree.apply(Xv)
    uniq = np.unique(leaf_ids)
    colours = _leaf_colors(len(uniq))

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for lf_id, c in zip(uniq, colours):
        mask = leaf_ids == lf_id
        ax.scatter(t1[mask], u1[mask], s=18, color=c,
                   edgecolor="black", linewidth=0.3,
                   label=f"L{int(lf_id) + 1}")
    ax.set_xlabel(r"$t_1$  (predictor score)")
    ax.set_ylabel(r"$u_1$  (response score)")
    ax.set_title("Root-model $(t_1, u_1)$ plane, test set,\n"
                 "coloured by leaf assignment",
                 fontsize=9.5)
    ax.legend(loc="best", ncol=2, fontsize=7, frameon=False,
              handletextpad=0.4, columnspacing=0.8)
    ax.axhline(0, color="0.7", lw=0.5)
    ax.axvline(0, color="0.7", lw=0.5)
    plt.savefig(FIG_DIR / "fig3_energy_score_scatter.pdf")
    plt.close(fig)
    print("wrote fig3_energy_score_scatter.pdf")


# ============================================================================
# Figure 4 -- energy efficiency per-leaf pred-vs-obs (both responses)
# ============================================================================
def figure_4_energy_pred_vs_obs(tree, Xv, Yv, y_cols):
    yp = tree.predict(Xv)
    Yv_arr = Yv.values
    leaf_ids = tree.apply(Xv)
    uniq = np.unique(leaf_ids)
    colours = _leaf_colors(len(uniq))

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=False)
    for j, (ax, name) in enumerate(zip(axes, y_cols)):
        lo = min(Yv_arr[:, j].min(), yp[:, j].min())
        hi = max(Yv_arr[:, j].max(), yp[:, j].max())
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.6, ls="--")
        for lf_id, c in zip(uniq, colours):
            mask = leaf_ids == lf_id
            ax.scatter(Yv_arr[mask, j], yp[mask, j],
                       s=18, color=c, edgecolor="black",
                       linewidth=0.3, label=f"L{int(lf_id) + 1}")
        r2_j = r2_score(Yv_arr[:, j], yp[:, j])
        ax.set_xlabel(f"observed {name.replace('_', ' ')}")
        ax.set_ylabel(f"predicted {name.replace('_', ' ')}")
        ax.set_title(f"{name.replace('_', ' ')}  ($R^2 = {r2_j:.3f}$)",
                     fontsize=9.5)
    # one legend for both panels at the bottom, outside the axes
    handles = [Line2D([], [], marker="o", linestyle="",
                      markerfacecolor=c, markeredgecolor="black",
                      markersize=5, label=f"L{i + 1}")
               for i, c in enumerate(colours)]
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.legend(handles=handles, loc="lower center",
               ncol=min(len(uniq), 10),
               frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.0)
    plt.savefig(FIG_DIR / "fig4_energy_pred_vs_obs.pdf")
    plt.close(fig)
    print("wrote fig4_energy_pred_vs_obs.pdf")


# ============================================================================
# Figure 5 -- gas turbine variant F NOx per-leaf pred-vs-obs
# ============================================================================
def figure_5_gasturbine_pred_vs_obs():
    df = ps.read_csv("data/gas_turbine.csv")
    x_cols = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
    y_cols = ["CO", "NOX"]
    train_mask = df["year"] <= 2014
    Xt = df.loc[train_mask, x_cols].reset_index(drop=True)
    Yt = df.loc[train_mask, y_cols].reset_index(drop=True)
    Xv = df.loc[~train_mask, x_cols].reset_index(drop=True)
    Yv = df.loc[~train_mask, y_cols].reset_index(drop=True)

    tree = tbtree(
        base="twoblock",
        n_components_x=5, n_components_y=2,
        max_depth=5, n_min=200,
        A=0.3, B=0.3, scale="std",
        search="exhaustive",
        impurity="slope", gamma=0.0,
        sparse=True, eta_x=0.5, eta_y=0.5,
        cv=5, cv_sparsity=True,
        eta_x_grid=[0.0, 0.3, 0.6],
        cv_tol=0.01,
        verbose=False,
    ).fit(Xt, Yt)
    print(f"  gas turbine variant F: {tree.n_leaves_} leaves, "
          f"depth {tree.depth_}")
    yp = tree.predict(Xv)
    Yv_arr = Yv.values
    leaf_ids = tree.apply(Xv)
    uniq = np.unique(leaf_ids)

    # focus on NOX (response idx 1); too many leaves for a coloured plot, so
    # plot all points in dark grey and overlay each leaf's mean residual
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3))
    for j, (ax, name) in enumerate(zip(axes, y_cols)):
        lo = min(Yv_arr[:, j].min(), yp[:, j].min())
        hi = max(Yv_arr[:, j].max(), yp[:, j].max())
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.6, ls="--")
        ax.scatter(Yv_arr[:, j], yp[:, j], s=4,
                   color="0.25", alpha=0.35, edgecolor="none")
        r2_j = r2_score(Yv_arr[:, j], yp[:, j])
        ax.set_xlabel(f"observed {name}")
        ax.set_ylabel(f"predicted {name}")
        ax.set_title(f"{name}  ($R^2 = {r2_j:.3f}$)",
                     fontsize=9.5)
    fig.suptitle("Gas turbine, tbtree-F "
                 f"(slope impurity, sparse, $\\tau_{{\\mathrm{{cv}}}}=0.01$, "
                 f"{tree.n_leaves_} leaves, 2015 hold-out)",
                 fontsize=9.5, y=1.04)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_gasturbine_pred_vs_obs.pdf")
    plt.close(fig)
    print("wrote fig5_gasturbine_pred_vs_obs.pdf")
    return tree


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    print("FIG_DIR =", FIG_DIR)
    figure_1_simulation()
    tree_eB, Xt, Yt, Xv, Yv, y_cols = _fit_energy_treeB()
    print(f"  energy variant B: {tree_eB.n_leaves_} leaves, "
          f"depth {tree_eB.depth_}")
    figure_2_energy_dendrogram(tree_eB)
    figure_3_energy_score_scatter(tree_eB, Xv, Yv)
    figure_4_energy_pred_vs_obs(tree_eB, Xv, Yv, y_cols)
    figure_5_gasturbine_pred_vs_obs()
    print("all figures written.")
