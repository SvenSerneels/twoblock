"""Does the paper's reported advantage survive score standardization?

Reruns the three examples of the paper with the headline coskewness
configurations, each with standardize=False (as submitted) and
standardize=True (new whitened variant), plus the covariance baseline.
Matches the notebooks' exact designs, splits and settings.
"""
import os
import numpy as np
import pandas as ps
from joblib import Parallel, delayed
from sklearn.metrics import r2_score, adjusted_rand_score

from twoblock import tbtree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

CONFIGS = [
    ("cov | exhaustive", dict(objective="cov")),
    ("coskew->cov raw", dict(split_objective="coskew",
                             leaf_objective="cov")),
    ("coskew->cov STD", dict(split_objective="coskew",
                             leaf_objective="cov", standardize=True)),
    ("cov+coskew->cov raw", dict(split_objective="cov+coskew",
                                 leaf_objective="cov")),
    ("cov+coskew->cov STD", dict(split_objective="cov+coskew",
                                 leaf_objective="cov", standardize=True)),
    ("coskew kmeans raw", dict(objective="coskew", search="kmeans",
                               kmeans_plane="t1_u1")),
    ("coskew kmeans STD", dict(objective="coskew", search="kmeans",
                               kmeans_plane="t1_u1", standardize=True)),
]


# ---------------- Section 6 simulation ----------------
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


def split_train_test(X, Y, regime, frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    cut = int(round(frac * len(X)))
    tr, te = order[:cut], order[cut:]
    return X[tr], X[te], Y[tr], Y[te], regime[tr], regime[te]


def sim_run(scenario, noise, y_mean_scale, sd):
    X, Y, regime = make_regime_data(noise=noise,
                                    y_mean_scale=y_mean_scale, seed=sd)
    Xtr, Xte, Ytr, Yte, rtr, rte = split_train_test(X, Y, regime, seed=sd)
    rows = []
    for label, kw in CONFIGS:
        tree = tbtree(base="twoblock", n_components_x=2, n_components_y=2,
                      max_depth=4, n_min=15, scale="std", verbose=False,
                      objective_gamma=0.5, **kw).fit(Xtr, Ytr)
        rows.append(dict(
            scenario=scenario, noise=noise, seed=sd, model=label,
            R2_test=r2_score(Yte, tree.predict(Xte),
                             multioutput="uniform_average"),
            ARI_train=adjusted_rand_score(rtr, tree.apply(Xtr)),
            n_leaves=tree.n_leaves_))
    return rows


def run_simulation():
    tasks = ([("A", nz, 0.0, sd) for nz in [0.1, 0.3, 0.5]
              for sd in range(5)]
             + [("B", nz, 2.0, sd) for nz in [0.05, 0.15, 0.30]
                for sd in range(5)])
    out = Parallel(n_jobs=6)(delayed(sim_run)(*t) for t in tasks)
    df = ps.DataFrame([r for rows in out for r in rows])
    for scen in ("A", "B"):
        print(f"\n=== Simulation Scenario {scen} (mean over 5 seeds) ===")
        print(df[df.scenario == scen]
              .groupby(["noise", "model"], sort=False)
              [["R2_test", "ARI_train", "n_leaves"]].mean().round(3)
              .to_string())
    df.to_csv("compare_standardize_sim.csv", index=False)


# ---------------- Energy efficiency ----------------
def run_energy():
    df = ps.read_csv(f"{DATA}/energy_efficiency.csv")
    x_cols = ['relative_compactness', 'surface_area', 'wall_area',
              'roof_area', 'overall_height', 'orientation',
              'glazing_area', 'glazing_area_distribution']
    y_cols = ['heating_load', 'cooling_load']
    X, Y = df[x_cols], df[y_cols]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    n_train = int(0.8 * len(X))
    tr, te = idx[:n_train], idx[n_train:]
    Xt, Yt = X.iloc[tr].reset_index(drop=True), Y.iloc[tr].reset_index(drop=True)
    Xv, Yv = X.iloc[te].reset_index(drop=True), Y.iloc[te].reset_index(drop=True)

    def one(label, kw):
        tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                      max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
                      cv=5, cv_tol=0.01, objective_gamma=0.5,
                      verbose=False, **kw).fit(Xt, Yt)
        r2 = r2_score(Yv, tree.predict(np.asarray(Xv)),
                      multioutput="raw_values")
        return dict(model=label, R2_heat=round(float(r2[0]), 3),
                    R2_cool=round(float(r2[1]), 3),
                    R2_mean=round(float(r2.mean()), 3),
                    n_leaves=tree.n_leaves_, depth=tree.depth_)

    rows = Parallel(n_jobs=6)(delayed(one)(la, kw) for la, kw in CONFIGS)
    print("\n=== Energy efficiency (paper: combined-split R2 = 0.975) ===")
    print(ps.DataFrame(rows).to_string(index=False))


# ---------------- Gas turbine ----------------
def run_gasturbine():
    df = ps.read_csv(f"{DATA}/gas_turbine.csv")
    x_cols = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
    y_cols = ['CO', 'NOX']
    m = df['year'] <= 2014
    Xt = df.loc[m, x_cols].reset_index(drop=True)
    Yt = df.loc[m, y_cols].reset_index(drop=True)
    Xv = df.loc[~m, x_cols].reset_index(drop=True)
    Yv = df.loc[~m, y_cols].reset_index(drop=True)
    Yv_arr = np.asarray(Yv)
    sigma_v = Yv_arr.std(axis=0, ddof=0)

    def one(label, kw):
        tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                      max_depth=4, n_min=500, A=0.3, B=0.3, scale="std",
                      objective_gamma=0.5, verbose=False, **kw).fit(Xt, Yt)
        yp = tree.predict(np.asarray(Xv))
        rmsep = np.sqrt(((Yv_arr - yp) ** 2).mean(axis=0))
        return dict(model=label,
                    RMSEP_CO=round(float(rmsep[0]), 2),
                    RMSEP_NOX=round(float(rmsep[1]), 2),
                    RMSEP_w=round(float((rmsep / sigma_v).mean()), 3),
                    n_leaves=tree.n_leaves_, depth=tree.depth_)

    rows = Parallel(n_jobs=6)(delayed(one)(la, kw) for la, kw in CONFIGS)
    print("\n=== Gas turbine (paper: coskew split best RMSEP_w) ===")
    print(ps.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run_energy()
    run_gasturbine()
    run_simulation()
    print("\ndone")
