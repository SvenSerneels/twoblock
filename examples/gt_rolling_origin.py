"""Rolling-origin evaluation on the gas-turbine benchmark (MC5).

Three temporal folds that respect the drift design: train on all years
before the test year, test on {2013, 2014, 2015}. Models exactly as in
the paper's Table 3 (incl. TCN and Cubist, replicated from the
reproduction notebook), plus the standardized coskew split. Metric:
scale-weighted RMSEP_w per fold (fold's own test sigma). Fit times
recorded on the 2015 fold (the paper's headline split).
"""
import os
import time
import warnings

import numpy as np
import pandas as ps
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from twoblock import tbtree, twoblock

warnings.filterwarnings("ignore")

# Cubist: guard for pandas string-dtype quirk (as in the repro notebook)
try:
    import cubist._make_names_string as _cms
    import cubist._make_data_string as _cmds
    _orig = _cms._escapes
    _cms._escapes = _cmds._escapes = lambda x: _orig([str(c) for c in x])
except Exception:
    pass
from cubist import Cubist

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
x_cols = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
y_cols = ['CO', 'NOX']
WIN = 24


# ---------------- TCN (verbatim architecture from the notebook) -------
class _Chomp1d(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[..., :-self.n].contiguous() if self.n > 0 else x


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, d, p):
        super().__init__()
        pad = (k - 1) * d
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=d),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(p),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=d),
            _Chomp1d(pad), nn.ReLU(), nn.Dropout(p),
        )
        self.skip = (nn.Conv1d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class TCN(nn.Module):
    def __init__(self, c_in, channels=(32, 32, 32, 32), k=3, p=0.1,
                 n_out=2):
        super().__init__()
        layers, prev = [], c_in
        for i, c in enumerate(channels):
            layers.append(_TCNBlock(prev, c, k, d=2 ** i, p=p))
            prev = c
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_out)

    def forward(self, x):
        return self.head(self.tcn(x)[..., -1])


def fit_predict_tcn(Xt, Yt, Xv):
    def _windows(X, Y, win):
        n = X.shape[0]
        Xs = np.stack([X[i - win + 1:i + 1] for i in range(win - 1, n)])
        return Xs.astype(np.float32), Y[win - 1:].astype(np.float32)

    Xt_w, Yt_w = _windows(Xt.values, Yt.values, WIN)
    Xv_bridged = np.vstack([Xt.values[-(WIN - 1):], Xv.values])
    Xv_w = np.stack([Xv_bridged[i - WIN + 1:i + 1]
                     for i in range(WIN - 1, Xv_bridged.shape[0])]
                    ).astype(np.float32)
    flat_train = Xt_w.reshape(-1, Xt_w.shape[-1])
    x_mu, x_sd = flat_train.mean(0), flat_train.std(0) + 1e-8
    y_mu, y_sd = Yt_w.mean(0), Yt_w.std(0) + 1e-8
    Xt_s = ((Xt_w - x_mu) / x_sd).transpose(0, 2, 1)
    Xv_s = ((Xv_w - x_mu) / x_sd).transpose(0, 2, 1)
    Yt_s = (Yt_w - y_mu) / y_sd

    torch.manual_seed(0)
    np.random.seed(0)
    Xt_t, Xv_t = torch.from_numpy(Xt_s), torch.from_numpy(Xv_s)
    Yt_t = torch.from_numpy(Yt_s)
    n_in = int(0.85 * len(Xt_t))
    loader = DataLoader(TensorDataset(Xt_t[:n_in], Yt_t[:n_in]),
                        batch_size=256, shuffle=True)
    val_X, val_Y = Xt_t[n_in:], Yt_t[n_in:]
    net = TCN(c_in=Xt_t.shape[1], n_out=Yt_t.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best, bad, best_state = float("inf"), 0, None
    for epoch in range(200):
        net.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(net(xb), yb).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(val_X), val_Y).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone()
                          for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(Xv_t).numpy() * y_sd + y_mu


# ---------------- fold runner ----------------------------------------
def run_fold(df, test_year, with_timing=False):
    tr_mask = df["year"] < test_year
    te_mask = df["year"] == test_year
    Xt = df.loc[tr_mask, x_cols].reset_index(drop=True)
    Yt = df.loc[tr_mask, y_cols].reset_index(drop=True)
    Xv = df.loc[te_mask, x_cols].reset_index(drop=True)
    Yv = np.asarray(df.loc[te_mask, y_cols])
    sigma = Yv.std(axis=0, ddof=0)
    rows = []

    def record(name, fit_predict):
        t0 = time.perf_counter()
        yp = fit_predict()
        secs = time.perf_counter() - t0
        rmsep = np.sqrt(((Yv - np.asarray(yp)) ** 2).mean(axis=0))
        rows.append(dict(
            test_year=test_year, model=name,
            RMSEP_CO=float(rmsep[0]), RMSEP_NOX=float(rmsep[1]),
            RMSEP_w=float((rmsep / sigma).mean()),
            fit_seconds=secs if with_timing else np.nan))
        print(f"  {test_year} {name}: RMSEP_w = {rows[-1]['RMSEP_w']:.3f}")

    def tb(**kw):
        return tbtree(base="twoblock", n_components_x=5, n_components_y=2,
                      max_depth=4, n_min=500, A=0.3, B=0.3, scale="std",
                      objective_gamma=0.5, verbose=False,
                      **kw).fit(Xt, Yt).predict(np.asarray(Xv))

    record("tbtree coskew split, cov leaves",
           lambda: tb(split_objective="coskew", leaf_objective="cov"))
    record("tbtree coskew split (standardized), cov leaves",
           lambda: tb(split_objective="coskew", leaf_objective="cov",
                      standardize=True))
    record("tbtree cov+coskew split, cov leaves",
           lambda: tb(split_objective="cov+coskew", leaf_objective="cov"))
    record("TCN (4 blocks)", lambda: fit_predict_tcn(Xt, Yt, Xv))

    def fit_cubist():
        yp = np.zeros_like(Yv, dtype=float)
        for j, c in enumerate(y_cols):
            m = Cubist(n_committees=10, neighbors=5, random_state=0)
            m.fit(Xt, Yt[c])
            yp[:, j] = m.predict(Xv)
        return yp

    record("Cubist (10 committees)", fit_cubist)
    record("Random forest, 200 trees",
           lambda: RandomForestRegressor(n_estimators=200, random_state=0,
                                         n_jobs=-1)
           .fit(Xt, Yt).predict(Xv))

    def fit_mlp():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32, 16),
                                 activation="relu", solver="adam",
                                 max_iter=500, early_stopping=True,
                                 validation_fraction=0.15,
                                 n_iter_no_change=30, random_state=0)),
        ])
        m = TransformedTargetRegressor(regressor=pipe,
                                       transformer=StandardScaler())
        return m.fit(Xt, Yt.values).predict(Xv)

    record("MLP, ReLU", fit_mlp)
    record("flat twoblock",
           lambda: twoblock(n_components_x=5, n_components_y=2,
                            scale="std", verbose=False)
           .fit(Xt, Yt).predict(np.asarray(Xv)))
    record("CART regression tree",
           lambda: DecisionTreeRegressor(random_state=0)
           .fit(Xt, Yt).predict(Xv))
    return rows


df = ps.read_csv(f"{DATA}/gas_turbine.csv")
all_rows = []
for year in (2013, 2014, 2015):
    print(f"fold: test {year}, train {sorted(df.year[df.year < year].unique())}")
    all_rows += run_fold(df, year, with_timing=(year == 2015))
res = ps.DataFrame(all_rows)
res.to_csv("gt_rolling_origin.csv", index=False)
print("\n== RMSEP_w per fold ==")
print(res.pivot(index="model", columns="test_year",
                values="RMSEP_w").round(3).to_string())
print("\n== mean +/- sd across folds ==")
g = res.groupby("model", sort=False)["RMSEP_w"]
print(ps.DataFrame({"mean": g.mean(), "sd": g.std()}).round(3).to_string())
print("\n== fit seconds on the 2015 fold ==")
print(res[res.test_year == 2015][["model", "fit_seconds"]]
      .round(1).to_string(index=False))
