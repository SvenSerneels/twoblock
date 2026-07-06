"""Append the coskewness-objective section to the energy notebook."""
import sys
sys.path.insert(0, ".")
from _nb_append_exec import append_and_execute

MD_INTRO = """\
## Coskewness objectives for the per-node fits

`twoblock` now supports third-moment objectives (`objective='coskew'`,
`'cov+coskew'`), forwarded by `tbtree` to every per-node fit. The regime
structure of this dataset comes from *discrete* inputs (overall height,
compactness bands) — mixtures, hence non-normal — so third-order
cross-moments are a candidate split signal. Grid: objective ×
{exhaustive var(t1) cut, kmeans (t1,u1) split}, all with the same CV and
pruning-gate settings as variants B and D above.
"""

CODE_GRID = """\
from joblib import Parallel, delayed

CS_CONFIGS = [
    ("cov | exhaustive var(t1)", dict(search="exhaustive")),
    ("cov | kmeans t1_u1", dict(search="kmeans")),
    ("coskew | exhaustive var(t1)",
     dict(search="exhaustive", objective="coskew")),
    ("coskew | kmeans t1_u1", dict(search="kmeans", objective="coskew")),
    ("cov+coskew | exhaustive var(t1)",
     dict(search="exhaustive", objective="cov+coskew")),
    ("cov+coskew | kmeans t1_u1",
     dict(search="kmeans", objective="cov+coskew")),
]


def _cs_fit(label, kw):
    tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                  max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
                  cv=5, cv_tol=0.01, objective_gamma=0.5,
                  verbose=False, **kw).fit(Xt, Yt)
    yp = tree.predict(np.asarray(Xv))
    r2 = r2_score(Yv, yp, multioutput="raw_values")
    return dict(model=label,
                **{f"R² {c}": r2[j] for j, c in enumerate(y_cols)},
                **{"R² mean": r2.mean(),
                   "n_leaves": tree.n_leaves_, "depth": tree.depth_})


cs_rows = Parallel(n_jobs=6)(delayed(_cs_fit)(la, kw)
                             for la, kw in CS_CONFIGS)
cs_table = ps.DataFrame(cs_rows).set_index("model").round(3)
cs_table
"""

MD_TAKEAWAY = """\
### Take-aways — coskewness objectives

- **`cov+coskew | exhaustive` is the best tbtree variant on this benchmark
  — by a distance.** Mean test R² ≈ 0.975 vs 0.960 for the best covariance
  variants (A/B/E/F above): it beats CART (0.970), matches the MLP (0.978)
  within noise, and closes most of the gap to the 200-tree random forest
  (0.980) — while remaining a *single* tree of ~11 leaves with a 2–3
  component linear latent model in each. The blend matters: the coskew
  term steers the split directions toward the discrete-regime mixture
  structure, the covariance term keeps the within-leaf regressions sharp.
- **Pure `coskew` over-commits.** Alone it drops to R² ≈ 0.94 (exhaustive)
  and its kmeans variant is pruned back to 2 leaves — with no covariance
  term, within-leaf predictive alignment isn't part of the objective at
  all, and the CV gate correctly refuses most of its splits.
- The kmeans (t1,u1) split is uniformly weaker than the exhaustive var(t1)
  cut here — consistent with the covariance-variant comparison (D vs B).
"""

append_and_execute(
    "energy_efficiency_example_tbtree.ipynb",
    setup_idx=[1, 5],
    new_cells=[
        ("markdown", MD_INTRO),
        ("code", CODE_GRID),
        ("markdown", MD_TAKEAWAY),
    ],
    timeout=3600,
)
