"""Coskewness objectives inside tbtree — glass EPXMA evaluation.

Mirrors glass_example_tbtree.ipynb (same split, same per-node CV
settings) over the objective x split grid. Regime recovery: ARI / NMI /
purity of the training leaf partition vs the four known glass groups.
Prediction: RMSEP and R2 on the stratified 30% test set, scope A
(Na2O & Fe2O3) and scope B (all 13 oxides).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
np.seterr(all="ignore")
import pandas as ps
from sklearn.model_selection import train_test_split
from sklearn.metrics import (r2_score, adjusted_rand_score,
                             normalized_mutual_info_score)

from twoblock import tbtree

X_all = ps.read_csv("data/glass_spectra.csv", index_col=0)
Y_all = ps.read_csv("data/glass_compounds.csv", index_col=0)
grp_all = ps.read_csv("data/glass_groups.csv")["x"].to_numpy()
classes = ps.read_csv("data/glass_combined_index.csv")["Class"].to_numpy()

clean = classes != 0
X = X_all[clean].reset_index(drop=True)
Y = Y_all[clean].reset_index(drop=True)
g = grp_all[clean]
OXIDES = list(Y.columns)

idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.30,
                                  random_state=42, stratify=g)
Xt = X.iloc[idx_tr].reset_index(drop=True)
Yt = Y.iloc[idx_tr].reset_index(drop=True)
gt = g[idx_tr]
Xv = X.iloc[idx_te].reset_index(drop=True)
Yv = Y.iloc[idx_te].reset_index(drop=True)
gv = g[idx_te]


def make_tree(search, n_y, objective, impurity="variance"):
    return tbtree(base="twoblock", n_components_x=5, n_components_y=n_y,
                  max_depth=2, n_min=5, A=0.3, B=0.3, search=search,
                  impurity=impurity, n_u_components=n_y,
                  objective=objective, objective_gamma=0.5,
                  centre="mean", scale="std", cv=5, cv_tol=0.01,
                  n_components_x_grid=[1, 2, 3], verbose=False)


def train_leaf_labels(tree, n):
    lab = np.empty(n, dtype=int)
    for lf in tree.leaves_:
        lab[lf.members_] = lf.leaf_id_
    return lab


def eval_tree(tree, YvS):
    lab = train_leaf_labels(tree, len(gt))
    ct = ps.crosstab(gt, lab)
    purity = ct.values.max(axis=0).sum() / ct.values.sum()
    yp = tree.predict(np.asarray(Xv))
    Yv_ = np.asarray(YvS, float)
    rmsep = float(np.sqrt(((Yv_ - yp) ** 2).mean(axis=0)).mean())
    r2 = float(r2_score(Yv_, yp, multioutput="uniform_average"))
    return dict(
        leaves=tree.n_leaves_,
        ARI=adjusted_rand_score(gt, lab),
        NMI=normalized_mutual_info_score(gt, lab),
        purity=purity,
        RMSEP_mean=rmsep,
        R2_mean=r2,
    )


GRID = []
for obj in ("cov", "coskew", "cov+coskew"):
    GRID.append((f"{obj} | exhaustive var(t1)",
                 dict(search="exhaustive", impurity="variance")))
    GRID.append((f"{obj} | exhaustive kurtosis_u",
                 dict(search="exhaustive", impurity="kurtosis_u")))
    GRID.append((f"{obj} | kmeans t1_u1",
                 dict(search="kmeans", impurity="variance")))

SCOPES = {"A": ["Na2O", "Fe2O3"], "B": OXIDES}


def run_one(task):
    scope, label, kw = task
    cols = SCOPES[scope]
    obj = label.split(" | ")[0]
    tree = make_tree(kw["search"], 2, obj,
                     impurity=kw["impurity"]).fit(Xt, Yt[cols])
    print(f"scope {scope}: {label} done", flush=True)
    return scope, dict(model=label, **eval_tree(tree, Yv[cols]))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(scope, label, kw) for scope in SCOPES for label, kw in GRID]
    results = {"A": [], "B": []}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for scope, row in pool.map(run_one, tasks):
            results[scope].append(row)
    for scope in ("A", "B"):
        df = ps.DataFrame(results[scope]).set_index("model")
        df.to_csv(f"/tmp/coskew_glass_{scope}.csv")
        print(f"\n=== Glass scope {scope} ({len(SCOPES[scope])} oxides) ===")
        print(df.round(3).to_string())
