"""Supplementary impurity options, recomputed under the R2 protocol (reviewer FU7).

Reruns the four supplementary split options of Supplement S1 next to the
default Eriksson variance criterion, on the covariance objective, using the
exact simulation design of sim6_20seeds.py (Scenarios A and B, 20 seeds,
three noise levels) and the 20 repeated 80/20 energy-efficiency splits of
energy_repeated_splits.py. Also records, for every k-means split, how many
node rows the k-means cluster labels place on the other side of the final
t1 threshold (children and routing both use the threshold).
"""
import os
import sys

import numpy as np
import pandas as ps
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, adjusted_rand_score

from twoblock import tbtree

# Output folder: $TWOBLOCK_OUT if set, else examples/output.
OUT = os.environ.get("TWOBLOCK_OUT", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output"))
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
N_SEEDS = 20

CRITERIA = [
    ("variance (default)", dict(search="exhaustive", impurity="variance")),
    ("Y-latent variance K=1", dict(search="exhaustive",
                                   impurity="variance_u", n_u_components=1)),
    ("slope, kappa=0", dict(search="exhaustive", impurity="slope",
                            gamma=0.0)),
    ("kurtosis", dict(search="exhaustive", impurity="kurtosis_u",
                      n_u_components=1)),
    ("k-means (t1,u1)", dict(search="kmeans", kmeans_plane="t1_u1")),
]

# ---- instrument the k-means search: label/threshold disagreement ----
# Patched inside each task, because joblib workers import twoblock afresh.
def install_kmeans_logger():
    mod = sys.modules["twoblock.tbtree"]
    orig = getattr(mod, "_orig_search_cut_kmeans", mod._search_cut_kmeans)
    mod._orig_search_cut_kmeans = orig
    log = []

    def logged(plane_a, plane_b, Y, A, B, n_min, random_state=0,
               t1_separation_eps=0.05, **kw):
        k, thr, cost = orig(plane_a, plane_b, Y, A, B, n_min,
                            random_state=random_state,
                            t1_separation_eps=t1_separation_eps, **kw)
        t1 = np.asarray(kw["t1_route"] if kw.get("t1_route") is not None
                        else plane_a, dtype="float64")
        pts = np.column_stack([plane_a, plane_b]).astype("float64")
        sd = pts.std(axis=0, ddof=1)
        sd = np.where(sd < 1e-12, 1.0, sd)
        lab = KMeans(n_clusters=2, n_init=10,
                     random_state=random_state).fit(
            (pts - pts.mean(axis=0)) / sd).labels_
        if k is None:
            log.append(dict(n=len(t1), split=False, mismatch=np.nan))
        else:
            side = (t1 > thr).astype(int)
            mis = min(np.mean(side != lab), np.mean(side != 1 - lab))
            log.append(dict(n=len(t1), split=True, mismatch=float(mis)))
        return k, thr, cost

    mod._search_cut_kmeans = logged
    return log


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


def sim_cell(scenario, noise, y_mean_scale, sd):
    KM_LOG = install_kmeans_logger()
    X, Y, regime = make_regime_data(noise=noise,
                                    y_mean_scale=y_mean_scale, seed=sd)
    rng = np.random.default_rng(sd)
    order = rng.permutation(len(X))
    cut = int(round(0.7 * len(X)))
    tr, te = order[:cut], order[cut:]
    rows = []
    for label, kw in CRITERIA:
        tree = tbtree(base="twoblock", n_components_x=2, n_components_y=2,
                      max_depth=4, n_min=15, scale="std", verbose=False,
                      objective="cov", **kw).fit(X[tr], Y[tr])
        rows.append(dict(
            data=f"sim {scenario}", noise=noise, seed=sd, model=label,
            R2=r2_score(Y[te], tree.predict(X[te]),
                        multioutput="uniform_average"),
            ARI=adjusted_rand_score(regime[tr], tree.apply(X[tr])),
            n_leaves=tree.n_leaves_))
    km = [dict(data=f"sim {scenario}", noise=noise, seed=sd, **r)
          for r in KM_LOG]
    return rows, km


df = ps.read_csv(f"{DATA}/energy_efficiency.csv")
x_cols = ['relative_compactness', 'surface_area', 'wall_area',
          'roof_area', 'overall_height', 'orientation',
          'glazing_area', 'glazing_area_distribution']
y_cols = ['heating_load', 'cooling_load']
X_all, Y_all = df[x_cols], df[y_cols]


def energy_split(seed):
    KM_LOG = install_kmeans_logger()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_all))
    n_train = int(0.8 * len(X_all))
    tr, te = idx[:n_train], idx[n_train:]
    Xt = X_all.iloc[tr].reset_index(drop=True)
    Yt = Y_all.iloc[tr].reset_index(drop=True)
    rows = []
    for label, kw in CRITERIA:
        tree = None
        for ncx in (5, 4, 3):
            try:
                tree = tbtree(base="twoblock", n_components_x=ncx,
                              n_components_y=2, max_depth=4, n_min=40,
                              A=0.3, B=0.3, scale="std", cv=5,
                              cv_tol=0.01, verbose=False,
                              split_objective="coskew",
                              leaf_objective="cov", **kw).fit(Xt, Yt)
                break
            except np.linalg.LinAlgError:
                continue
        rows.append(dict(
            data="energy", noise=np.nan, seed=seed, model=label,
            R2=r2_score(np.asarray(Y_all.iloc[te]),
                        tree.predict(np.asarray(X_all.iloc[te])),
                        multioutput="uniform_average"),
            ARI=np.nan, n_leaves=tree.n_leaves_))
    km = [dict(data="energy", noise=np.nan, seed=seed, **r)
          for r in KM_LOG]
    return rows, km


tasks = ([delayed(sim_cell)("A", nz, 0.0, sd) for nz in [0.1, 0.3, 0.5]
          for sd in range(N_SEEDS)]
         + [delayed(sim_cell)("B", nz, 2.0, sd)
            for nz in [0.05, 0.15, 0.30] for sd in range(N_SEEDS)]
         + [delayed(energy_split)(s) for s in range(N_SEEDS)])
out = Parallel(n_jobs=12)(tasks)
res = ps.DataFrame([r for rows, _ in out for r in rows])
km = ps.DataFrame([r for _, kml in out for r in kml])
res.to_csv(f"{OUT}/impurity_options_results.csv", index=False)
km.to_csv(f"{OUT}/impurity_options_kmeans_log.csv", index=False)

pd_opts = dict(sort=False)
print("=== per data set / noise ===")
print(res.groupby(["data", "noise", "model"], dropna=False, **pd_opts)
      [["R2", "ARI", "n_leaves"]].mean().round(3).to_string())
print("\n=== per data set, averaged over noise levels ===")
print(res.groupby(["data", "model"], **pd_opts)
      [["R2", "ARI", "n_leaves"]].agg(["mean", "std"]).round(3).to_string())
print("\n=== k-means: rejections and label/threshold mismatch ===")
print(km.groupby("data").agg(nodes=("n", "size"),
                             rejected=("split", lambda s: int((~s).sum())),
                             mismatch_mean=("mismatch", "mean"),
                             mismatch_max=("mismatch", "max")).round(3))
