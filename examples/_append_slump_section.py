"""Append the coskewness-objective section to the slump notebook."""
import sys
sys.path.insert(0, ".")
from _nb_append_exec import append_and_execute

MD_INTRO = """\
## Coskewness objectives for the per-node fits

For completeness, the third-moment objective grid on this benchmark:
objective ∈ {cov, coskew, cov+coskew} × {exhaustive var(t1) cut,
kmeans (t1,u1) split}, same CV settings as variant A.
"""

CODE_GRID = """\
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

cs_rows = []
for label, kw in CS_CONFIGS:
    tree = tbtree(base="twoblock", n_components_x=5, max_depth=2, n_min=15,
                  A=0.3, B=0.3, scale="std", cv=5, objective_gamma=0.5,
                  verbose=False, **kw).fit(Xt, Yt)
    yp = tree.predict(np.asarray(Xv))
    r2 = r2_score(Yv, yp, multioutput="raw_values")
    cs_rows.append(dict(model=label,
                        **{f"R² {c}": r2[j] for j, c in enumerate(y_cols)},
                        **{"R² mean": r2.mean(),
                           "n_leaves": tree.n_leaves_}))
ps.DataFrame(cs_rows).set_index("model").round(3)
"""

MD_TAKEAWAY = """\
### Take-aways — coskewness objectives

No gain here, and pure `coskew` clearly hurts. This is the expected
failure mode: with only 78 training samples, third-order moments are
estimated with large error (their sampling noise shrinks like
$\\sqrt{1/n}$ but with a much larger constant than second moments), so
the coskew directions chase noise. The covariance objective remains the
right choice on small-n problems like this one; the coskewness variants
need the sample sizes of the simulation, energy, or glass examples to
pay off.
"""

append_and_execute(
    "slump_example_tbtree.ipynb",
    setup_idx=[1, 3],
    new_cells=[
        ("markdown", MD_INTRO),
        ("code", CODE_GRID),
        ("markdown", MD_TAKEAWAY),
    ],
    timeout=3600,
)
