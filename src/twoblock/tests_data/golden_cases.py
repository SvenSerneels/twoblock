"""
Frozen estimator configurations for the 1.0.0 regression tests.

Plain data and a loader only, with no import of the package: the same
file is used by ``make_golden_1_0_0.py`` (run once against a clean
twoblock 1.0.0 install) and by ``test_regression_1_0.py`` (run against
the working tree), so both evaluate exactly the same cases.
"""
import numpy as np
import pandas as ps


def load_data(data_dir="./data"):
    """Cookie NIR (wide) and a fixed gas-turbine subset with planted outliers."""
    Yc = ps.read_csv(f"{data_dir}/cookie_lab_train.csv", index_col=0).T
    Xc = ps.read_csv(f"{data_dir}/cookie_nir_train.csv", index_col=0).T
    Ycv = ps.read_csv(f"{data_dir}/cookie_lab_test.csv", index_col=0).T
    Xcv = ps.read_csv(f"{data_dir}/cookie_nir_test.csv", index_col=0).T
    gt = ps.read_csv(f"{data_dir}/gas_turbine.csv")
    gt = gt[gt["year"] == 2011].iloc[:400]
    Xg = gt[["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY",
             "CDP"]].to_numpy(dtype="float64")
    Yg = gt[["CO", "NOX"]].to_numpy(dtype="float64")
    # Deterministic contamination: 5% outlying rows, 2% outlying cells.
    rng = np.random.default_rng(2026)
    Xg, Yg = Xg.copy(), Yg.copy()
    rows = rng.choice(300, size=15, replace=False)
    Xg[rows] += 6 * Xg[:300].std(axis=0)
    cells = rng.choice(300 * 9, size=54, replace=False)
    Xg[:300].reshape(-1)[cells] += 8 * np.tile(Xg[:300].std(axis=0), 300)[cells]
    return {
        "cookie": (Xc.to_numpy(dtype="float64"), Yc.to_numpy(dtype="float64"),
                   Xcv.to_numpy(dtype="float64")),
        "gas": (Xg[:300], Yg[:300], Xg[300:]),
    }


# (case id, estimator name, data set, constructor kwargs)
CASES = [
    ("tb_cov_cookie", "twoblock", "cookie",
     dict(n_components_x=5, n_components_y=2, verbose=False)),
    ("tb_sparse_cookie", "twoblock", "cookie",
     dict(n_components_x=5, n_components_y=2, sparse=True, eta_x=.5,
          eta_y=0., verbose=False)),
    ("tb_std_gas", "twoblock", "gas",
     dict(n_components_x=3, n_components_y=2, scale="std", verbose=False)),
    ("tb_coskew_gas", "twoblock", "gas",
     dict(n_components_x=3, n_components_y=2, scale="std",
          objective="coskew", verbose=False)),
    ("tb_covcoskew_gas", "twoblock", "gas",
     dict(n_components_x=3, n_components_y=2, scale="std",
          objective="cov+coskew", gamma=.5, verbose=False)),
    ("rtb_hampel_cookie", "rtb", "cookie",
     dict(n_components_x=5, n_components_y=2, verbose=False)),
    ("rtb_huber_sparse_cookie", "rtb", "cookie",
     dict(n_components_x=5, n_components_y=2, fun="Huber", sparse=True,
          eta_x=.5, eta_y=0., verbose=False)),
    ("rtb_hampel_gas", "rtb", "gas",
     dict(n_components_x=3, n_components_y=2, centre="l1median",
          scale="scaleTau2", verbose=False)),
    ("rtb_fair_gas", "rtb", "gas",
     dict(n_components_x=3, n_components_y=2, fun="Fair", verbose=False)),
    ("crtb_prefilter_gas", "crtb", "gas",
     dict(n_components_x=3, n_components_y=2, centre="l1median",
          scale="scaleTau2", verbose=False)),
    ("crtb_sparse_gas", "crtb", "gas",
     dict(n_components_x=3, n_components_y=2, sparse=True, eta_x=.3,
          eta_y=0., verbose=False)),
    ("crtb_nostart_gas", "crtb", "gas",
     dict(n_components_x=3, n_components_y=2, start_cellwise=False,
          verbose=False)),
]

# Fitted attributes compared, where the estimator has them.
ATTRIBUTES = ["coef_", "intercept_", "x_scores_", "y_scores_", "x_weights_",
              "caseweights_", "x_caseweights_", "y_caseweights_",
              "x_cellweights_", "y_cellweights_"]


def run_case(module, est_name, data, kwargs):
    """Fit one case with the estimator classes of `module`; return arrays."""
    X, Y, Xn = data
    est = getattr(module, est_name)(**kwargs).fit(X, Y)
    out = {"predict": np.asarray(est.predict(Xn), dtype="float64")}
    for a in ATTRIBUTES:
        if hasattr(est, a):
            out[a] = np.asarray(getattr(est, a), dtype="float64")
    return out
