"""Section 6 simulation rerun with 20 seeds (reviewer minor comment 4).

Reruns the coskewness-objective grid of the paper's Section 6 with 20
seeds instead of 5, prints the aggregates that feed Table 1 and the
quoted text numbers, and regenerates Figure 3
(fig10_coskew_regime_R1.pdf) with +/- 1 sd uncertainty bands.
"""
import os
import numpy as np
import pandas as ps
import matplotlib as mpl
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.metrics import r2_score, adjusted_rand_score

from twoblock import tbtree

N_SEEDS = 20
# Output folder: $TWOBLOCK_OUT if set, else examples/output.
OUT = os.environ.get("TWOBLOCK_OUT", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output"))
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID, BASE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
mpl.rcParams.update({
    "axes.edgecolor": BASE, "axes.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.family": "sans-serif",
    "figure.dpi": 110,
})

CONFIGS = [
    ("cov | exhaustive var(t1)",
     dict(search="exhaustive", impurity="variance", objective="cov")),
    ("cov | kmeans t1_u1",
     dict(search="kmeans", kmeans_plane="t1_u1", objective="cov")),
    ("coskew | exhaustive var(t1)",
     dict(search="exhaustive", impurity="variance", objective="coskew")),
    ("coskew | kmeans t1_u1",
     dict(search="kmeans", kmeans_plane="t1_u1", objective="coskew")),
    ("cov+coskew | exhaustive var(t1)",
     dict(search="exhaustive", impurity="variance",
          objective="cov+coskew")),
    ("cov+coskew | kmeans t1_u1",
     dict(search="kmeans", kmeans_plane="t1_u1",
          objective="cov+coskew")),
    ("coskew->cov leaves | exhaustive",
     dict(search="exhaustive", impurity="variance",
          split_objective="coskew", leaf_objective="cov")),
    ("cov+coskew->cov leaves | exhaustive",
     dict(search="exhaustive", impurity="variance",
          split_objective="cov+coskew", leaf_objective="cov")),
    ("coskew STD | kmeans t1_u1",
     dict(search="kmeans", kmeans_plane="t1_u1", objective="coskew",
          standardize=True)),
]


def make_regime_data(n_per_regime=100, p_x=10, p_y=3, noise=0.3,
                     y_mean_scale=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n_regimes = 4
    centers = rng.normal(scale=2.0, size=(n_regimes, p_x))
    y_means = (rng.normal(scale=y_mean_scale, size=(n_regimes, p_y))
               if y_mean_scale > 0 else np.zeros((n_regimes, p_y)))
    Xs, Ys, regimes = [], [], []
    for k in range(n_regimes):
        Pk, _ = np.linalg.qr(rng.normal(size=(p_x, 2)))
        Qk = rng.normal(size=(p_y, 2))
        T = rng.normal(size=(n_per_regime, 2))
        Xs.append(centers[k] + T @ Pk.T
                  + noise * rng.normal(size=(n_per_regime, p_x)))
        Ys.append(y_means[k] + T @ Qk.T
                  + noise * rng.normal(size=(n_per_regime, p_y)))
        regimes.append(np.full(n_per_regime, k))
    X, Y, regime = np.vstack(Xs), np.vstack(Ys), np.concatenate(regimes)
    perm = rng.permutation(len(X))
    return X[perm], Y[perm], regime[perm]


def run_cell(scenario, noise, y_mean_scale, sd):
    X, Y, regime = make_regime_data(noise=noise,
                                    y_mean_scale=y_mean_scale, seed=sd)
    rng = np.random.default_rng(sd)
    order = rng.permutation(len(X))
    cut = int(round(0.7 * len(X)))
    tr, te = order[:cut], order[cut:]
    rows = []
    for label, kw in CONFIGS:
        tree = tbtree(base="twoblock", n_components_x=2, n_components_y=2,
                      max_depth=4, n_min=15, scale="std", verbose=False,
                      objective_gamma=0.5, **kw).fit(X[tr], Y[tr])
        rows.append(dict(
            scenario=scenario, noise=noise, seed=sd, model=label,
            R2_test=r2_score(Y[te], tree.predict(X[te]),
                             multioutput="uniform_average"),
            ARI_train=adjusted_rand_score(regime[tr], tree.apply(X[tr])),
            n_leaves=tree.n_leaves_))
    return rows


tasks = ([("A", nz, 0.0, sd) for nz in [0.1, 0.3, 0.5]
          for sd in range(N_SEEDS)]
         + [("B", nz, 2.0, sd) for nz in [0.05, 0.15, 0.30]
            for sd in range(N_SEEDS)])
out = Parallel(n_jobs=6)(delayed(run_cell)(*t) for t in tasks)
res = ps.DataFrame([r for rows in out for r in rows])
res.to_csv(f"{OUT}/sim6_20seeds_results.csv", index=False)

for scen in ("A", "B"):
    print(f"\n=== Scenario {scen} (mean over {N_SEEDS} seeds) ===")
    print(res[res.scenario == scen]
          .groupby(["noise", "model"], sort=False)
          [["R2_test", "ARI_train", "n_leaves"]]
          .agg(["mean", "std"]).round(3).to_string())

# ---- Figure 3 replacement: Scenario A ARI vs noise, +/- 1 sd bands ----
hue = {"cov": "#2a78d6", "coskew": "#e34948", "cov+coskew": "#eda100"}
fig, ax = plt.subplots(figsize=(7.4, 4.6))
d = res[(res.scenario == "A")
        & (~res.model.str.contains("->"))
        & (~res.model.str.contains("STD"))]
for label in d.model.unique():
    obj, split = label.split(" | ")
    g = (d[d.model == label].groupby("noise")["ARI_train"]
         .agg(["mean", "std"]).reset_index())
    ls = "-" if split.startswith("exhaustive") else "--"
    mk = "o" if split.startswith("exhaustive") else "^"
    ax.plot(g.noise, g["mean"], color=hue[obj], ls=ls, marker=mk,
            ms=5, lw=2)
    ax.fill_between(g.noise, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=hue[obj], alpha=0.10, lw=0)
# two-part legend, as in the submitted figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
handles = ([Patch(color=hue[o], label=o)
            for o in ("cov", "coskew", "cov+coskew")]
           + [Line2D([], [], color="#7a7a7a", ls="-", marker="o",
                     label="exhaustive var($t_1$)"),
              Line2D([], [], color="#7a7a7a", ls="--", marker="^",
                     label="$k$-means $(t_1, u_1)$")])
ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper left")
ax.set_xlabel("noise level $\\sigma_\\varepsilon$")
ax.set_ylabel("regime ARI (leaves vs true regimes)")
plt.tight_layout()
fig.savefig(f"{OUT}/fig10_coskew_regime_R1.pdf")
print("\nfigure written")
