# -*- coding: utf-8 -*-
"""
Mixture-proportion x sample-size study for the coskewness twoblock
objectives (paper revision R1; supplementary material section
"Mixture proportions and sample size"; addresses reviewer Major
Comments 1 and 6).

Design: a two-regime mean-shift Gaussian mixture with a COMMON
within-regime structure, matching the population model of the
manuscript's Section 3.3:

  - regime labels drawn with mixing proportion pi,
  - X | regime k ~ N(mu_k, Sw) with a strong within-regime correlation
    (0.95) between x1 and x2, mean shift Delta_x = 1.5 * e1,
  - Y = X Bw + regime shift + noise, with the within-regime relation Bw
    loading on x4 only (a genuine covariance signal that acts as a
    decoy for the covariance objective) and Y-shift Delta_y = (1, 0.4).

Population targets (Proposition 1 and its corollary in the paper):
  - raw coskewness objective  -> Delta_x (the shift direction),
  - standardized objective    -> Sigma_x^{-1} Delta_x (Fisher/LDA
    direction; with the 0.95 correlation this is far from Delta_x),
  - covariance objective      -> blends the within-regime x4 decoy with
    the shift, so it is NOT consistent for either target.

Metrics, per replicate:
  - |cos angle| between the estimated first X-weight and the method's
    own population target,
  - adjusted Rand index of the 2-means partition of the first score t1
    against the true regime labels.

Grids: pi in {0.5, 0.55, 0.65, 0.75, 0.9}, n in {100, ..., 10000},
R = 50 replicates. pi = 0.5 exhibits the symmetric-mixture blindness of
the third-moment criterion (Proposition 1: the population objective is
identically zero), which no sample size repairs.

Outputs (written next to this script unless --outdir is given):
  fig_supp_pi_n_recovery.pdf   direction recovery vs n, curves per pi
  fig_supp_pi_n_ari.pdf        regime recovery (ARI) vs n and vs pi
  simulation_pi_n_results.csv  raw per-cell summary table
"""

import argparse
import os

import numpy as np
import pandas as ps
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from twoblock import coskew_hopm

# ---- chart chrome (paper figure style) --------------------------------
BLUE, RED, GREEN, YELLOW = "#2a78d6", "#e0403f", "#1baf7a", "#eda100"
INK, MUTED, GRID, BASE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
# sequential ramp for the ordered pi grid, light -> dark
PI_RAMP = ["#85b0e3", "#5f97d8", "#3f83d0", "#2a66ab", "#173f73"]
mpl.rcParams.update({
    "axes.edgecolor": BASE, "axes.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.family": "sans-serif",
    "figure.dpi": 110,
})

# ---- design ------------------------------------------------------------
P, Q = 6, 2
DX = np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
DY = np.array([1.0, 0.4])
SW = np.eye(P)
SW[0, 1] = SW[1, 0] = 0.95          # within-regime x1-x2 correlation
BW = np.zeros((P, Q))
BW[3, :] = [1.0, 0.5]               # within-regime relation through x4
SIGMA_E = 0.5                        # Y noise level

PI_GRID = [0.5, 0.55, 0.65, 0.75, 0.9]
N_GRID = [100, 250, 500, 1000, 2500, 5000, 10000]
N_REP = 50

METHODS = ["cov", "coskew", "coskew_std"]
LABELS = {"cov": "covariance", "coskew": "coskewness (raw)",
          "coskew_std": "coskewness (standardized)"}
COLORS = {"cov": BLUE, "coskew": RED, "coskew_std": GREEN}
MARKERS = {"cov": "o", "coskew": "s", "coskew_std": "^"}


def population_targets(pi):
    """(raw target, standardized target) for mixing proportion pi."""
    sx = SW + pi * (1 - pi) * np.outer(DX, DX)
    return DX, np.linalg.solve(sx, DX)


def draw(rng, n, pi):
    lab = rng.random(n) < pi
    L = np.linalg.cholesky(SW)
    X = rng.standard_normal((n, P)) @ L.T
    X += np.where(lab[:, None], (1 - pi) * DX, -pi * DX)
    Y = X @ BW + SIGMA_E * rng.standard_normal((n, Q))
    Y += np.where(lab[:, None], (1 - pi) * DY, -pi * DY)
    return X, Y, lab.astype(int)


def abs_cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.abs(a @ b) / (na * nb))


def one_cell(pi, n, rep):
    rng = np.random.default_rng(1_000_000 * rep + 1_000 * N_GRID.index(n)
                                + PI_GRID.index(pi))
    X, Y, lab = draw(rng, n, pi)
    t_raw, t_std = population_targets(pi)
    out = {}
    for m in METHODS:
        if m == "cov":
            w, _, _ = coskew_hopm(X, Y, gamma=0.0, scale="None")
            target = t_raw
        elif m == "coskew":
            w, _, _ = coskew_hopm(X, Y, gamma=1.0, scale="None")
            target = t_raw
        else:
            w, _, _ = coskew_hopm(X, Y, gamma=1.0, scale="None",
                                  standardize=True)
            target = t_std
        t1 = (X - X.mean(0)) @ w
        km = KMeans(n_clusters=2, n_init=5,
                    random_state=0).fit(t1.reshape(-1, 1))
        out[m] = (abs_cos(w, target),
                  adjusted_rand_score(lab, km.labels_))
    return out


def run(n_rep):
    rows = []
    for pi in PI_GRID:
        for n in N_GRID:
            cells = [one_cell(pi, n, r) for r in range(n_rep)]
            for m in METHODS:
                cos_v = np.array([c[m][0] for c in cells])
                ari_v = np.array([c[m][1] for c in cells])
                rows.append(dict(
                    pi=pi, n=n, method=m,
                    cos_mean=cos_v.mean(), cos_sd=cos_v.std(ddof=1),
                    ari_mean=ari_v.mean(), ari_sd=ari_v.std(ddof=1),
                ))
            print(f"pi={pi:<5} n={n:<6} done")
    return ps.DataFrame(rows)


def fig_recovery(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, m, ttl in zip(
        axes, ["coskew", "coskew_std"],
        ["(a) coskewness (raw): alignment with $\\Delta_x$",
         "(b) standardized: alignment with $\\Sigma_x^{-1}\\Delta_x$"],
    ):
        for pi, hue in zip(PI_GRID, PI_RAMP):
            sub = res[(res.method == m) & (res.pi == pi)].sort_values("n")
            ax.plot(sub.n, sub.cos_mean, color=hue, lw=2, marker="o",
                    ms=4.5, label=f"$\\pi={pi}$")
            ax.fill_between(sub.n, sub.cos_mean - sub.cos_sd,
                            np.minimum(sub.cos_mean + sub.cos_sd, 1.0),
                            color=hue, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("$n$")
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(ttl, loc="left", color=INK, fontsize=10.5)
    axes[0].set_ylabel("$|\\cos\\angle(\\hat{w}_1,\\ \\mathrm{target})|$")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ari(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    pi_show = 0.75
    ax = axes[0]
    for m in METHODS:
        sub = res[(res.method == m) & (res.pi == pi_show)].sort_values("n")
        ax.plot(sub.n, sub.ari_mean, color=COLORS[m], lw=2,
                marker=MARKERS[m], ms=4.5, label=LABELS[m])
        ax.fill_between(sub.n, sub.ari_mean - sub.ari_sd,
                        np.minimum(sub.ari_mean + sub.ari_sd, 1.0),
                        color=COLORS[m], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("ARI of the 2-means split on $t_1$")
    ax.set_title(f"(a) regime recovery vs $n$  ($\\pi={pi_show}$)",
                 loc="left", color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")

    n_show = 2500
    ax = axes[1]
    for m in METHODS:
        sub = res[(res.method == m) & (res.n == n_show)].sort_values("pi")
        ax.plot(sub.pi, sub.ari_mean, color=COLORS[m], lw=2,
                marker=MARKERS[m], ms=4.5, label=LABELS[m])
        ax.fill_between(sub.pi, sub.ari_mean - sub.ari_sd,
                        np.minimum(sub.ari_mean + sub.ari_sd, 1.0),
                        color=COLORS[m], alpha=0.15, lw=0)
    ax.set_xlabel("$\\pi$")
    ax.set_title(f"(b) regime recovery vs $\\pi$  ($n={n_show}$)",
                 loc="left", color=INK, fontsize=10.5)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.dirname(__file__) or ".")
    ap.add_argument("--reps", type=int, default=N_REP)
    args = ap.parse_args()

    res = run(args.reps)
    res.to_csv(os.path.join(args.outdir, "simulation_pi_n_results.csv"),
               index=False)
    fig_recovery(res, os.path.join(args.outdir,
                                   "fig_supp_pi_n_recovery.pdf"))
    fig_ari(res, os.path.join(args.outdir, "fig_supp_pi_n_ari.pdf"))
    print("done:", args.outdir)
