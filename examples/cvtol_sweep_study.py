"""CV-gate threshold sweep (reviewer Major Comment 3).

Sweeps tau_cv for the paper's energy-efficiency configuration (the
benchmark where the per-node CV gate is active): decoupled combined
split (gamma = 0.5), covariance leaves, K = 5 folds. tau_cv = -1
disables the gate (every CV-valid split accepted).
Reports test R^2 and tree size.
"""
import os
import numpy as np
import pandas as ps
from joblib import Parallel, delayed
from sklearn.metrics import r2_score

from twoblock import tbtree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
TAUS = [-1.0, 0.0, 0.005, 0.01, 0.02, 0.05, 0.10]

df = ps.read_csv(f"{DATA}/energy_efficiency.csv")
x_cols = ['relative_compactness', 'surface_area', 'wall_area',
          'roof_area', 'overall_height', 'orientation',
          'glazing_area', 'glazing_area_distribution']
y_cols = ['heating_load', 'cooling_load']
rng = np.random.default_rng(0)
idx = rng.permutation(len(df))
n_train = int(0.8 * len(df))
Xt = df[x_cols].iloc[idx[:n_train]].reset_index(drop=True)
Yt = df[y_cols].iloc[idx[:n_train]].reset_index(drop=True)
Xv = df[x_cols].iloc[idx[n_train:]].reset_index(drop=True)
Yv = df[y_cols].iloc[idx[n_train:]].reset_index(drop=True)


def one(tau):
    tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                  max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
                  cv=5, cv_tol=tau, objective_gamma=0.5,
                  split_objective="cov+coskew", leaf_objective="cov",
                  verbose=False).fit(Xt, Yt)
    r2 = r2_score(Yv, tree.predict(np.asarray(Xv)),
                  multioutput="uniform_average")
    return dict(tau_cv=tau, R2=round(float(r2), 3),
                n_leaves=tree.n_leaves_, depth=tree.depth_)


rows = Parallel(n_jobs=6)(delayed(one)(t) for t in TAUS)
res = ps.DataFrame(rows)
res.to_csv("cvtol_sweep_results.csv", index=False)
print(res.to_string(index=False))
