"""Repeated train/test splits on the energy benchmark (reviewer MC5).

20 random 80/20 splits (seeds 0..19). Models exactly as in the paper's
Table 2, with wall-clock fit times. Reports mean +/- sd of mean test
R^2 per model, plus median fit seconds.
"""
import os
import time

import numpy as np
import pandas as ps
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from twoblock import tbtree, twoblock

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
N_REP = 20

df = ps.read_csv(f"{DATA}/energy_efficiency.csv")
x_cols = ['relative_compactness', 'surface_area', 'wall_area',
          'roof_area', 'overall_height', 'orientation',
          'glazing_area', 'glazing_area_distribution']
y_cols = ['heating_load', 'cooling_load']
X_all, Y_all = df[x_cols], df[y_cols]


def fit_tbtree(Xt, Yt, **kw):
    for ncx in (5, 4, 3):
        try:
            return tbtree(base="twoblock", n_components_x=ncx,
                          n_components_y=2, max_depth=4, n_min=40,
                          A=0.3, B=0.3, scale="std", cv=5, cv_tol=0.01,
                          verbose=False, **kw).fit(Xt, Yt)
        except np.linalg.LinAlgError:
            if ncx == 3:
                raise


def one_split(seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_all))
    n_train = int(0.8 * len(X_all))
    tr, te = idx[:n_train], idx[n_train:]
    Xt = X_all.iloc[tr].reset_index(drop=True)
    Yt = Y_all.iloc[tr].reset_index(drop=True)
    Xv = np.asarray(X_all.iloc[te])
    Yv = np.asarray(Y_all.iloc[te])
    rows = []

    def record(name, fit_fn, pred_fn):
        t0 = time.perf_counter()
        model = fit_fn()
        secs = time.perf_counter() - t0
        r2 = r2_score(Yv, pred_fn(model), multioutput="uniform_average")
        rows.append(dict(seed=seed, model=name, R2=float(r2),
                         fit_seconds=secs))

    record("flat twoblock",
           lambda: twoblock(n_components_x=5, n_components_y=2,
                            scale="std", verbose=False).fit(Xt, Yt),
           lambda m: m.predict(Xv))
    record("tbtree coskew split, cov leaves",
           lambda: fit_tbtree(Xt, Yt, split_objective="coskew",
                              leaf_objective="cov"),
           lambda m: m.predict(Xv))
    record("tbtree cov+coskew split, cov leaves",
           lambda: fit_tbtree(Xt, Yt, split_objective="cov+coskew",
                              leaf_objective="cov", objective_gamma=0.5),
           lambda m: m.predict(Xv))
    record("CART regression tree",
           lambda: DecisionTreeRegressor(random_state=0).fit(Xt, Yt),
           lambda m: m.predict(Xv))
    record("Random forest, 200 trees",
           lambda: RandomForestRegressor(n_estimators=200, random_state=0,
                                         n_jobs=1).fit(Xt, Yt),
           lambda m: m.predict(Xv))

    sc = StandardScaler().fit(Xt)
    record("MLP (64,32), ReLU",
           lambda: MLPRegressor(hidden_layer_sizes=(64, 32),
                                activation="relu", max_iter=2000,
                                random_state=0,
                                early_stopping=True).fit(
                                    sc.transform(Xt), Yt),
           lambda m: m.predict(sc.transform(Xv)))
    return rows


out = Parallel(n_jobs=6)(delayed(one_split)(s) for s in range(N_REP))
res = ps.DataFrame([r for rows in out for r in rows])
res.to_csv("energy_repeated_splits.csv", index=False)
summ = (res.groupby("model", sort=False)
        .agg(R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
             secs_median=("fit_seconds", "median")).round(4))
print(summ.to_string())
