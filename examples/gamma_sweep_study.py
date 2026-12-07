"""Gamma-sweep for the combined objective (reviewer Major Comment 2).

Sweeps gamma in {0, 0.1, ..., 1.0} for the paper's recommended tree --
decoupled combined split (cov+coskew -> cov leaves), exhaustive search --
on the three examples of the paper, with the notebooks' exact settings:

  - Section 6 simulation, Scenarios A and B, two noise levels, 5 seeds:
    test R^2 and train ARI vs gamma;
  - energy efficiency (per-node CV as in the paper's Table 2 runs):
    test R^2 vs gamma;
  - gas turbine (fixed components, temporal split): RMSEP_w vs gamma.

gamma = 0 is exactly the covariance tree, gamma = 1 exactly the pure
coskewness split, so each panel traces the full continuum the reviewer
asks about. Outputs fig_supp_gamma_sweep.pdf + gamma_sweep_results.csv.
"""
import os
import numpy as np
import pandas as ps
import matplotlib as mpl
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.metrics import r2_score, adjusted_rand_score

from twoblock import tbtree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
GAMMAS = [round(0.1 * k, 1) for k in range(11)]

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


def decoupled_kwargs(gamma):
    if gamma == 0.0:
        return dict(objective="cov")
    return dict(split_objective="cov+coskew", leaf_objective="cov",
                objective_gamma=float(gamma))


# ---------------- simulation ----------------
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


def sim_cell(scenario, noise, y_mean_scale, sd, gamma):
    X, Y, regime = make_regime_data(noise=noise,
                                    y_mean_scale=y_mean_scale, seed=sd)
    rng = np.random.default_rng(sd)
    order = rng.permutation(len(X))
    cut = int(round(0.7 * len(X)))
    tr, te = order[:cut], order[cut:]
    tree = tbtree(base="twoblock", n_components_x=2, n_components_y=2,
                  max_depth=4, n_min=15, scale="std", verbose=False,
                  **decoupled_kwargs(gamma)).fit(X[tr], Y[tr])
    return dict(bench=f"sim {scenario} noise {noise}", gamma=gamma, seed=sd,
                R2=r2_score(Y[te], tree.predict(X[te]),
                            multioutput="uniform_average"),
                ARI=adjusted_rand_score(regime[tr], tree.apply(X[tr])),
                n_leaves=tree.n_leaves_)


# ---------------- energy ----------------
def energy_cell(Xt, Yt, Xv, Yv, gamma):
    # A leaf's score Gram matrix can go singular for some gamma on this
    # partly categorical design; retry with fewer components, as a
    # practitioner would.
    for ncx in (5, 4, 3):
        try:
            tree = tbtree(base="twoblock", n_components_x=ncx,
                          n_components_y=2, max_depth=4, n_min=40,
                          A=0.3, B=0.3, scale="std",
                          cv=5, cv_tol=0.01, verbose=False,
                          **decoupled_kwargs(gamma)).fit(Xt, Yt)
            break
        except np.linalg.LinAlgError:
            if ncx == 3:
                raise
    r2 = r2_score(Yv, tree.predict(np.asarray(Xv)),
                  multioutput="uniform_average")
    return dict(bench="energy", gamma=gamma, seed=0, R2=float(r2),
                ARI=np.nan, n_leaves=tree.n_leaves_, ncx=ncx)


# ---------------- gas turbine ----------------
def gt_cell(Xt, Yt, Xv, Yv_arr, sigma_v, gamma):
    tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                  max_depth=4, n_min=500, A=0.3, B=0.3, scale="std",
                  verbose=False, **decoupled_kwargs(gamma)).fit(Xt, Yt)
    rmsep = np.sqrt(((Yv_arr - tree.predict(np.asarray(Xv))) ** 2)
                    .mean(axis=0))
    return dict(bench="gasturbine", gamma=gamma, seed=0,
                R2=np.nan, ARI=np.nan,
                RMSEP_w=float((rmsep / sigma_v).mean()),
                n_leaves=tree.n_leaves_)


def main():
    import os
    if os.path.exists("gamma_sweep_results.csv"):
        res = ps.read_csv("gamma_sweep_results.csv")
        make_figure(res)
        return
    # simulation tasks
    sim_specs = [("A", 0.3, 0.0), ("A", 0.5, 0.0),
                 ("B", 0.15, 2.0), ("B", 0.30, 2.0)]
    tasks = [delayed(sim_cell)(sc, nz, ym, sd, g)
             for sc, nz, ym in sim_specs for sd in range(5) for g in GAMMAS]

    # energy data
    dfE = ps.read_csv(f"{DATA}/energy_efficiency.csv")
    x_cols = ['relative_compactness', 'surface_area', 'wall_area',
              'roof_area', 'overall_height', 'orientation',
              'glazing_area', 'glazing_area_distribution']
    y_cols = ['heating_load', 'cooling_load']
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(dfE))
    n_train = int(0.8 * len(dfE))
    Xt_e = dfE[x_cols].iloc[idx[:n_train]].reset_index(drop=True)
    Yt_e = dfE[y_cols].iloc[idx[:n_train]].reset_index(drop=True)
    Xv_e = dfE[x_cols].iloc[idx[n_train:]].reset_index(drop=True)
    Yv_e = dfE[y_cols].iloc[idx[n_train:]].reset_index(drop=True)
    tasks += [delayed(energy_cell)(Xt_e, Yt_e, Xv_e, Yv_e, g)
              for g in GAMMAS]

    # gas turbine data
    dfG = ps.read_csv(f"{DATA}/gas_turbine.csv")
    gx = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
    gy = ['CO', 'NOX']
    m = dfG['year'] <= 2014
    Xt_g = dfG.loc[m, gx].reset_index(drop=True)
    Yt_g = dfG.loc[m, gy].reset_index(drop=True)
    Xv_g = dfG.loc[~m, gx].reset_index(drop=True)
    Yv_g = np.asarray(dfG.loc[~m, gy].reset_index(drop=True))
    sigma_v = Yv_g.std(axis=0, ddof=0)
    tasks += [delayed(gt_cell)(Xt_g, Yt_g, Xv_g, Yv_g, sigma_v, g)
              for g in GAMMAS]

    res = ps.DataFrame(Parallel(n_jobs=6)(tasks))
    res.to_csv("gamma_sweep_results.csv", index=False)

    # aggregate
    sim = (res[res.bench.str.startswith("sim")]
           .groupby(["bench", "gamma"])[["R2", "ARI"]]
           .agg(["mean", "std"]))
    print(sim.round(3).to_string())
    print(res[res.bench == "energy"][["gamma", "R2", "n_leaves"]]
          .to_string(index=False))
    print(res[res.bench == "gasturbine"][["gamma", "RMSEP_w", "n_leaves"]]
          .to_string(index=False))

    make_figure(res)


def make_figure(res):
    # ---- figure: 2x2 ----
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0))
    sim_labels = {
        "sim A noise 0.3": ("Scen. A, $\\sigma_\\varepsilon=0.3$", BLUE, "o"),
        "sim A noise 0.5": ("Scen. A, $\\sigma_\\varepsilon=0.5$", RED, "s"),
        "sim B noise 0.15": ("Scen. B, $\\sigma_\\varepsilon=0.15$", GREEN, "^"),
        "sim B noise 0.3": ("Scen. B, $\\sigma_\\varepsilon=0.3$", YELLOW, "D"),
    }

    def sim_panel(ax, col, ylab, title):
        for bench, (lab, hue, mk) in sim_labels.items():
            sub = (res[res.bench == bench].groupby("gamma")[col]
                   .agg(["mean", "std"]).reset_index())
            ax.plot(sub.gamma, sub["mean"], color=hue, lw=2, marker=mk,
                    ms=4.5, label=lab)
            ax.fill_between(sub.gamma, sub["mean"] - sub["std"],
                            sub["mean"] + sub["std"], color=hue,
                            alpha=0.15, lw=0)
        ax.set_xlabel("$\\gamma$")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)

    sim_panel(axes[0, 0], "ARI", "ARI (train partition)",
              "(a) simulation: regime recovery")
    axes[0, 0].legend(frameon=False, fontsize=8)
    sim_panel(axes[0, 1], "R2", "test $R^2$",
              "(b) simulation: prediction")

    ax = axes[1, 0]
    sub = res[res.bench == "energy"].sort_values("gamma")
    ax.plot(sub.gamma, sub.R2, color=BLUE, lw=2, marker="o", ms=4.5)
    ax.set_xlabel("$\\gamma$")
    ax.set_ylabel("test $R^2$")
    ax.set_ylim(0.85, 1.0)
    ax.set_title("(c) energy efficiency", loc="left", color=INK,
                 fontsize=10.5)

    ax = axes[1, 1]
    sub = res[res.bench == "gasturbine"].sort_values("gamma")
    ax.plot(sub.gamma, sub.RMSEP_w, color=BLUE, lw=2, marker="o", ms=4.5)
    ax.set_xlabel("$\\gamma$")
    ax.set_ylabel("$\\overline{\\mathrm{RMSEP}}_w$")
    ax.set_title("(d) gas turbine (lower is better)", loc="left",
                 color=INK, fontsize=10.5)

    plt.tight_layout()
    fig.savefig("fig_supp_gamma_sweep.pdf")
    print("done")


if __name__ == "__main__":
    main()
