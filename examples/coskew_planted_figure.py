# -*- coding: utf-8 -*-
"""
Regenerates the paper's planted-skew figure (fig9_coskew_planted) for
revision R1, adding the score-standardized coskewness variant to panel
(a). Panel designs and seeds are identical to the submitted version
(and to coskew_example.ipynb): the antithetic planted-skew design for
the weight-recovery bars, and the companion two-direction design for
the gamma basin transition.

Usage: python coskew_planted_figure.py [--outdir DIR]
Writes fig9_coskew_planted_R1.pdf.
"""

import argparse
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from twoblock import twoblock

BLUE, RED, GREEN, YELLOW = "#2a78d6", "#e0403f", "#1baf7a", "#eda100"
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


def fit_weights(X, Y, objective, **kw):
    tb = twoblock(n_components_x=1, n_components_y=1, scale="std",
                  objective=objective, verbose=False, **kw)
    tb.fit(X, Y)
    w = tb.x_weights_[:, 0]
    return np.abs(w) / np.linalg.norm(w)


def panel_a_data():
    """Planted-skew design of the paper's Section 4 (seed 42)."""
    rng = np.random.default_rng(42)
    half = 500
    g = rng.standard_normal(half)
    z = np.concatenate([g, -g])       # antithetic: odd moments vanish
    n = 2 * half
    x2 = rng.standard_normal(n)
    X = np.column_stack([z, x2, rng.standard_normal((n, 4))])
    y = (z ** 2 - 1) + 0.1 * x2 + 0.05 * rng.standard_normal(n)
    Y = y.reshape(-1, 1)
    cols = [
        ("cov", BLUE, dict(objective="cov")),
        ("coskew", RED, dict(objective="coskew")),
        ("coskew (std)", GREEN, dict(objective="coskew",
                                     standardize=True)),
        ("cov+coskew", YELLOW, dict(objective="cov+coskew", gamma=0.5)),
    ]
    W = {lab: fit_weights(X, Y, **kw) for lab, _, kw in cols}
    hues = {lab: hue for lab, hue, _ in cols}
    return W, hues


def panel_b_data():
    """Companion basin-transition design (seed 7)."""
    rng2 = np.random.default_rng(7)
    half2, n2 = 600, 1200
    g2 = rng2.standard_normal(half2)
    z2 = np.concatenate([g2, -g2])
    w_lin = rng2.standard_normal(n2)
    X2 = np.column_stack([z2, w_lin, rng2.standard_normal((n2, 3))])
    Y2 = np.column_stack([
        w_lin + 0.3 * (w_lin ** 2 - 1) + 0.05 * rng2.standard_normal(n2),
        (z2 ** 2 - 1) + 0.05 * rng2.standard_normal(n2),
    ])
    gammas = np.linspace(0, 1, 21)
    wz, wdecoy = [], []
    for gam in gammas:
        w = fit_weights(X2, Y2, "cov+coskew", gamma=float(gam))
        wz.append(w[0])
        wdecoy.append(w[1])
    return gammas, wz, wdecoy


def main(outdir):
    W, hues = panel_a_data()
    gammas, wz, wdecoy = panel_b_data()
    xnames = ["$z^*$", "x2", "n1", "n2", "n3", "n4"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    ax = axes[0]
    xpos = np.arange(len(xnames))
    labs = list(W)
    bw = 0.2
    for k, lab in enumerate(labs):
        ax.bar(xpos + (k - 1.5) * (bw + 0.015), W[lab], width=bw,
               color=hues[lab], label=lab)
    ax.set_xticks(xpos, xnames)
    ax.set_ylabel("$|w|$ (unit-norm)")
    ax.set_title("(a) planted-skew recovery", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    ax.plot(gammas, wz, color=RED, lw=2, marker="o", ms=5,
            label="$z^*$ (coskew direction)")
    ax.plot(gammas, wdecoy, color=BLUE, lw=2, marker="o", ms=5,
            label="linear direction")
    ax.set_xlabel("$\\gamma$ (coskewness weight)")
    ax.set_ylabel("$|w|$ (unit-norm)")
    ax.set_title("(b) basin transition, cov+coskew", loc="left",
                 color=INK)
    ax.legend(frameon=False, fontsize=9, loc="center left")

    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "fig9_coskew_planted_R1.pdf"))
    plt.close(fig)
    print("done:", outdir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.dirname(__file__) or ".")
    main(ap.parse_args().outdir)
