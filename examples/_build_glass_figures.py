"""Build the glass-example figures for the tbtree paper.

Replicates the data prep, models and helpers of
``examples/glass_example_tbtree.ipynb`` (Scope A = Na2O & Fe2O3, the scope
with the cleanest regime recovery) and exports three PDFs into the paper's
``figures/`` directory:

  fig6_glass_dendrogram.pdf      depth-2 exhaustive tree (3 leaves)
  fig7_glass_score_scatter.pdf   root (t1,t2) scores coloured by TRUE glass type
  fig8_glass_pred_vs_obs.pdf     per-leaf predicted-vs-observed, Na2O | Fe2O3

Run from the repo root with the editable install active:
    python examples/_build_glass_figures.py
"""
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np

np.seterr(all="ignore")
import pandas as ps
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, KFold

from twoblock import twoblock, tbtree
from twoblock.plots import tbtree_dendrogram
from twoblock._preproc_utilities import scale_data

# ---- output location: the paper's figures/ folder -------------------------
FIG_DIR = os.path.expanduser("~/Dropbox/texfiles/ArtS43_TBTREE/figures")
os.makedirs(FIG_DIR, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

GROUP_NAMES = {1: "sodic", 2: "potassic", 3: "potasso-calcic", 4: "calcic"}
PALETTE = ["steelblue", "crimson", "seagreen", "darkorange", "purple",
           "teal", "goldenrod", "slategray", "deeppink", "olive"]

# ---- data (clean, outlier-free) -------------------------------------------
X_all = ps.read_csv(os.path.join(DATA, "glass_spectra.csv"), index_col=0)
Y_all = ps.read_csv(os.path.join(DATA, "glass_compounds.csv"), index_col=0)
grp_all = ps.read_csv(os.path.join(DATA, "glass_groups.csv"))["x"].to_numpy()
classes = ps.read_csv(os.path.join(DATA, "glass_combined_index.csv"))["Class"].to_numpy()

clean = classes != 0
X = X_all[clean].reset_index(drop=True)
Y = Y_all[clean].reset_index(drop=True)
g = grp_all[clean]

idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.30,
                                  random_state=42, stratify=g)
Xt, Yt, gt = X.iloc[idx_tr].reset_index(drop=True), Y.iloc[idx_tr].reset_index(drop=True), g[idx_tr]
Xv, Yv, gv = X.iloc[idx_te].reset_index(drop=True), Y.iloc[idx_te].reset_index(drop=True), g[idx_te]


def cv_pick_k(Xtr, Ytr, n_y, grid=range(1, 9)):
    Xa, Ya = np.asarray(Xtr, float), np.asarray(Ytr, float)
    kf = KFold(5, shuffle=True, random_state=0)
    best_k, best_mse = None, np.inf
    for k in grid:
        err = [((Ya[va] - twoblock(n_components_x=k, n_components_y=n_y, centre="mean",
                                   scale="std", verbose=False).fit(Xa[tr], Ya[tr]).predict(Xa[va])) ** 2).mean()
               for tr, va in kf.split(Xa)]
        if np.mean(err) < best_mse:
            best_mse, best_k = np.mean(err), k
    return best_k


# ---- Scope A: reference oxides Na2O & Fe2O3 -------------------------------
COLS = ["Na2O", "Fe2O3"]
YtS, YvS = Yt[COLS], Yv[COLS]
k = cv_pick_k(Xt, YtS, 2)
ex = tbtree(base="twoblock", n_components_x=5, n_components_y=2, max_depth=2,
            n_min=5, A=0.3, B=0.3, search="exhaustive", centre="mean", scale="std",
            cv=5, cv_tol=0.01, n_components_x_grid=[1, 2, 3], verbose=False).fit(Xt, YtS)
print(f"Scope A: flat k={k}; exhaustive depth={ex.depth_}, leaves={ex.n_leaves_}")

# ---- fig6: dendrogram -----------------------------------------------------
fig6 = tbtree_dendrogram(ex, title=None)
fig6.update_layout(width=760, height=460, template="simple_white",
                   margin=dict(l=60, r=20, t=20, b=50))
fig6.write_image(os.path.join(FIG_DIR, "fig6_glass_dendrogram.pdf"))
print("wrote fig6_glass_dendrogram.pdf")

# ---- fig7: root scores coloured by TRUE glass group -----------------------
root = ex.tree_.model_
Xn = np.asarray(Xt)
if hasattr(root, "transform"):
    T = np.asarray(root.transform(Xn))
else:
    T = np.asarray(scale_data(Xn, root.x_loc_, root.x_sca_)) @ np.asarray(root.x_weights_)
thr = ex.tree_.t1_threshold_
fig7 = go.Figure()
for j, (kk, name) in enumerate(GROUP_NAMES.items()):
    sel = gt == kk
    fig7.add_trace(go.Scatter(
        x=T[sel, 0], y=T[sel, 1] if T.shape[1] >= 2 else np.zeros(int(sel.sum())),
        mode="markers", name=name,
        marker=dict(size=9, opacity=0.85, color=PALETTE[j],
                    line=dict(width=0.5, color="white"))))
fig7.add_vline(x=thr, line=dict(color="grey", dash="dash"))
fig7.update_layout(width=660, height=470, template="simple_white",
                   xaxis_title="t1 (root model)",
                   yaxis_title="t2 (root model)" if T.shape[1] >= 2 else "",
                   legend=dict(title="glass type"),
                   margin=dict(l=60, r=20, t=20, b=50))
fig7.write_image(os.path.join(FIG_DIR, "fig7_glass_score_scatter.pdf"))
print("wrote fig7_glass_score_scatter.pdf")

# ---- fig8: per-leaf predicted-vs-observed, Na2O | Fe2O3 -------------------
Xva = np.asarray(Xv)
Yva = np.asarray(YvS, float)
yp = np.asarray(ex.predict(Xva))
leaf_ids = ex.apply(Xva)
fig8 = make_subplots(rows=1, cols=2, subplot_titles=COLS,
                     horizontal_spacing=0.12)
for ci, cname in enumerate(COLS):
    for lid in range(ex.n_leaves_):
        sel = leaf_ids == lid
        if not sel.any():
            continue
        fig8.add_trace(go.Scatter(
            x=Yva[sel, ci], y=yp[sel, ci], mode="markers",
            marker=dict(color=PALETTE[lid % len(PALETTE)], size=9, opacity=0.85,
                        line=dict(width=0.5, color="white")),
            name=f"L{lid} (n={int(sel.sum())})",
            legendgroup=f"L{lid}", showlegend=(ci == 0)),
            row=1, col=ci + 1)
    lo = float(min(Yva[:, ci].min(), yp[:, ci].min()))
    hi = float(max(Yva[:, ci].max(), yp[:, ci].max()))
    fig8.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                              line=dict(color="grey", dash="dash"),
                              showlegend=False, hoverinfo="skip"),
                   row=1, col=ci + 1)
    fig8.update_xaxes(title_text=f"observed {cname} (wt-%)", row=1, col=ci + 1)
    fig8.update_yaxes(title_text=f"predicted {cname} (wt-%)", row=1, col=ci + 1)
fig8.update_layout(width=960, height=440, template="simple_white",
                   legend=dict(title="leaf"),
                   margin=dict(l=60, r=20, t=40, b=55))
fig8.write_image(os.path.join(FIG_DIR, "fig8_glass_pred_vs_obs.pdf"))
print("wrote fig8_glass_pred_vs_obs.pdf")

print("done.")
