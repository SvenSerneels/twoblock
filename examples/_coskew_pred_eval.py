"""Coskewness objectives inside tbtree — predictive benchmarks.

Energy-efficiency (UCI, 80/20 split seed 0) and concrete slump
(paper's natural 78/25 split), mirroring the tbtree settings of the
corresponding example notebooks, over the objective x split grid.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as ps
from sklearn.metrics import r2_score

from twoblock import tbtree


def run_grid(Xt, Yt, Xv, Yv, tree_kwargs, label_prefix=""):
    rows = []
    for obj in ("cov", "coskew", "cov+coskew"):
        for search_label, search_kw in [
            ("exhaustive var(t1)", dict(search="exhaustive",
                                        impurity="variance")),
            ("kmeans t1_u1", dict(search="kmeans", kmeans_plane="t1_u1")),
        ]:
            tree = tbtree(base="twoblock", scale="std", verbose=False,
                          objective=obj, objective_gamma=0.5,
                          **search_kw, **tree_kwargs).fit(Xt, Yt)
            yp = tree.predict(np.asarray(Xv))
            r2 = r2_score(np.asarray(Yv, float), yp,
                          multioutput="uniform_average")
            rmsep = float(np.sqrt(((np.asarray(Yv, float) - yp) ** 2)
                                  .mean(axis=0)).mean())
            rows.append(dict(model=f"{obj} | {search_label}",
                             R2_test=r2, RMSEP_mean=rmsep,
                             leaves=tree.n_leaves_, depth=tree.depth_))
            print(f"{label_prefix}{obj} | {search_label} done", flush=True)
    return ps.DataFrame(rows).set_index("model")


if __name__ == "__main__":
    # ---- UCI energy efficiency ----
    df = ps.read_csv("data/energy_efficiency.csv")
    x_cols = ["relative_compactness", "surface_area", "wall_area",
              "roof_area", "overall_height", "orientation",
              "glazing_area", "glazing_area_distribution"]
    y_cols = ["heating_load", "cooling_load"]
    X, Y = df[x_cols], df[y_cols]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    n_train = int(0.8 * len(X))
    tr, te = idx[:n_train], idx[n_train:]
    energy = run_grid(
        X.iloc[tr].reset_index(drop=True), Y.iloc[tr].reset_index(drop=True),
        X.iloc[te].reset_index(drop=True), Y.iloc[te].reset_index(drop=True),
        dict(n_components_x=5, n_components_y=2, max_depth=4, n_min=40,
             A=0.3, B=0.3, cv=5, cv_tol=0.01),
        label_prefix="energy: ")
    energy.to_csv("/tmp/coskew_energy.csv")
    print("\n=== Energy efficiency (test) ===")
    print(energy.round(4).to_string())

    # ---- concrete slump ----
    raw = ps.read_csv("data/slump_test.data").drop(columns=["No"])
    x_cols = ["Cement", "Slag", "Fly ash", "Water", "SP",
              "Coarse Aggr.", "Fine Aggr."]
    y_cols = ["SLUMP(cm)", "FLOW(cm)", "Compressive Strength (28-day)(Mpa)"]
    X, Y = raw[x_cols], raw[y_cols]
    slump = run_grid(
        X.iloc[:78], Y.iloc[:78], X.iloc[78:], Y.iloc[78:],
        dict(n_components_x=5, max_depth=2, n_min=15, A=0.3, B=0.3, cv=5),
        label_prefix="slump: ")
    slump.to_csv("/tmp/coskew_slump.csv")
    print("\n=== Concrete slump (test) ===")
    print(slump.round(4).to_string())
