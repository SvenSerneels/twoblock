"""Coskewness objectives inside tbtree — simulation evaluation.

Re-runs the four-regime latent-variable simulation from
simulation_tbtree.ipynb over objective x split-search grids:
  objective in {cov, coskew, cov+coskew(0.5)}
  search    in {exhaustive/variance (the var(t1) cut), kmeans t1_u1}
Scenario A (slope-only mixture) and Scenario B (slope + mean-jump,
y_mean_scale=2.0). Metrics match the notebook: test R2, regime F1
(leaf->regime via Hungarian mapping), n_leaves.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as ps
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, r2_score, adjusted_rand_score

from twoblock.tbtree import tbtree


def make_regime_data(n_per_regime=100, p_x=10, p_y=3, noise=0.3,
                     y_mean_scale=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n_regimes = 4
    centers = rng.normal(scale=2.0, size=(n_regimes, p_x))
    if y_mean_scale > 0:
        y_means = rng.normal(scale=y_mean_scale, size=(n_regimes, p_y))
    else:
        y_means = np.zeros((n_regimes, p_y))
    Bs, Xs, Ys, regimes = [], [], [], []
    for k in range(n_regimes):
        Pk, _ = np.linalg.qr(rng.normal(size=(p_x, 2)))
        Qk = rng.normal(size=(p_y, 2))
        Bs.append(Pk @ Qk.T)
        T = rng.normal(size=(n_per_regime, 2))
        Xk = centers[k] + T @ Pk.T + noise * rng.normal(size=(n_per_regime, p_x))
        Yk = y_means[k] + T @ Qk.T + noise * rng.normal(size=(n_per_regime, p_y))
        Xs.append(Xk); Ys.append(Yk)
        regimes.append(np.full(n_per_regime, k))
    X = np.vstack(Xs); Y = np.vstack(Ys); regime = np.concatenate(regimes)
    perm = rng.permutation(len(X))
    return X[perm], Y[perm], regime[perm], Bs


def split_train_test(X, Y, regime, frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    cut = int(round(frac * len(X)))
    tr, te = order[:cut], order[cut:]
    return X[tr], X[te], Y[tr], Y[te], regime[tr], regime[te]


def regime_f1(tree, Xtr, rtr, Xte, rte, n_regimes=4):
    n_leaves = tree.n_leaves_
    counts = np.zeros((n_leaves, n_regimes), dtype=int)
    for lid, rg in zip(tree.apply(Xtr), rtr):
        counts[lid, rg] += 1
    if n_leaves <= n_regimes:
        cost = -counts
        if n_leaves < n_regimes:
            cost = np.vstack([cost, np.zeros((n_regimes - n_leaves, n_regimes), dtype=int)])
        ri, ci = linear_sum_assignment(cost)
        mapping = {int(r): int(c) for r, c in zip(ri, ci) if r < n_leaves}
    else:
        mapping = {lid: int(np.argmax(counts[lid])) for lid in range(n_leaves)}
    pred = np.array([mapping[int(l)] for l in tree.apply(Xte)])
    return float(f1_score(rte, pred, average="macro", labels=list(range(n_regimes))))


CONFIGS = []
for obj, og in [("cov", 0.5), ("coskew", 0.5), ("cov+coskew", 0.5)]:
    CONFIGS.append((f"{obj} | exhaustive var(t1)", dict(
        search="exhaustive", impurity="variance", objective=obj,
        objective_gamma=og)))
    CONFIGS.append((f"{obj} | kmeans t1_u1", dict(
        search="kmeans", kmeans_plane="t1_u1", objective=obj,
        objective_gamma=og)))


def run_scenario(name, noise_levels, y_mean_scale, seeds=range(5)):
    rows = []
    for noise in noise_levels:
        for sd in seeds:
            X, Y, regime, B_true = make_regime_data(
                n_per_regime=100, noise=noise,
                y_mean_scale=y_mean_scale, seed=sd)
            Xtr, Xte, Ytr, Yte, rtr, rte = split_train_test(
                X, Y, regime, frac=0.7, seed=sd)
            for label, kw in CONFIGS:
                tree = tbtree(
                    base="twoblock", n_components_x=2, n_components_y=2,
                    max_depth=4, n_min=15, scale="std", verbose=False,
                    **kw).fit(Xtr, Ytr)
                lab_tr = tree.apply(Xtr)
                rows.append(dict(
                    scenario=name, noise=noise, seed=sd, model=label,
                    R2_test=r2_score(Yte, tree.predict(Xte),
                                     multioutput="uniform_average"),
                    regime_F1=regime_f1(tree, Xtr, rtr, Xte, rte),
                    ARI_train=adjusted_rand_score(rtr, lab_tr),
                    n_leaves=tree.n_leaves_,
                ))
        print(f"{name} noise={noise} done", flush=True)
    return ps.DataFrame(rows)


if __name__ == "__main__":
    dfA = run_scenario("A", [0.1, 0.3, 0.5], y_mean_scale=0.0)
    dfB = run_scenario("B", [0.05, 0.15, 0.30], y_mean_scale=2.0)
    df = ps.concat([dfA, dfB], ignore_index=True)
    df.to_csv("/tmp/coskew_sim_eval.csv", index=False)
    for scen, d in df.groupby("scenario"):
        print(f"\n=== Scenario {scen} — mean over 5 seeds ===")
        agg = (d.groupby(["noise", "model"], sort=False)
                [["R2_test", "regime_F1", "ARI_train", "n_leaves"]]
                .mean().round(3))
        print(agg.to_string())
