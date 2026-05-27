"""Sparse-tbtree probe on the archaeological glass data.

Question: does soft-thresholding sparsity in the per-node twoblock model
(a) preserve the regime recovery and prediction of the dense tbtree and
(b) select a small, chemically interpretable set of spectral channels?

For each response scope (A = Na2O & Fe2O3; B = all 13 oxides) we compare
the flat twoblock reference, the dense exhaustive tbtree and sparse
exhaustive tbtrees at fixed eta_x, all with n_components_x CV-selected
from {1,2,3}. Reports regime recovery (ARI/NMI/purity vs the 4 known
glass types), per-oxide test RMSEP, and -- for the sparse trees -- the
per-node count of retained channels mapped to characteristic X-ray lines.

Prints incrementally; safe to run in the background.
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
np.seterr(all="ignore")
import pandas as ps
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, adjusted_rand_score, normalized_mutual_info_score
from twoblock import twoblock, tbtree

def out(*a):
    print(*a); sys.stdout.flush()

GROUP_NAMES = {1: "sodic", 2: "potassic", 3: "potasso-calcic", 4: "calcic"}
# characteristic EPXMA lines on the V1..V1920 grid (~10.45 eV/channel)
LINES = {"Si Ka": 167, "Pb M": 230, "K Ka": 317, "Ca Ka": 353,
         "Fe Ka": 613, "Fe Kb": 676, "Pb La": 1010, "Pb Lb": 1207}
ZTH = 1e-7   # |weight| above the 1e-8 zero-sentinel == genuinely retained

# ---- data ----
X = ps.read_csv("data/glass_spectra.csv", index_col=0)
Y = ps.read_csv("data/glass_compounds.csv", index_col=0)
grp = ps.read_csv("data/glass_groups.csv")["x"].to_numpy()
cl = ps.read_csv("data/glass_combined_index.csv")["Class"].to_numpy()
keep = cl != 0
X, Y, g = X[keep].reset_index(drop=True), Y[keep].reset_index(drop=True), grp[keep]
CHAN = np.array([int(c[1:]) for c in X.columns])   # V-number per column
OXIDES = list(Y.columns)
itr, ite = train_test_split(np.arange(len(X)), test_size=.30, random_state=42, stratify=g)
gt, gv = g[itr], g[ite]
Xt, Xv = X.iloc[itr].reset_index(drop=True), X.iloc[ite].reset_index(drop=True)


def rmsep(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    return np.sqrt(((yt - yp) ** 2).mean(0))


def cv_pick_k(Xtr, Ytr, n_y, grid=range(1, 9)):
    Xa, Ya = np.asarray(Xtr, float), np.asarray(Ytr, float)
    kf = KFold(5, shuffle=True, random_state=0)
    best_k, best = None, np.inf
    for k in grid:
        e = [((Ya[va] - twoblock(n_components_x=k, n_components_y=n_y, centre="mean",
              scale="std", verbose=False).fit(Xa[tr], Ya[tr]).predict(Xa[va])) ** 2).mean()
              for tr, va in kf.split(Xa)]
        if np.mean(e) < best:
            best, best_k = np.mean(e), k
    return best_k


def regime_stats(tree):
    lab = np.empty(len(gt), int)
    for lf in tree.leaves_:
        lab[lf.members_] = lf.leaf_id_
    ct = ps.crosstab(ps.Series(gt), ps.Series(lab))
    purity = ct.values.max(0).sum() / ct.values.sum()
    return (adjusted_rand_score(gt, lab),
            normalized_mutual_info_score(gt, lab), purity)


def map_elements(vnums):
    """Tally retained channels by nearest characteristic line (+/-20 ch)."""
    tags = {}
    for v in vnums:
        nm, d = min(((nm, abs(v - c)) for nm, c in LINES.items()), key=lambda t: t[1])
        if d <= 20:
            tags[nm] = tags.get(nm, 0) + 1
    return tags


def node_sparsity(tree):
    rows = []
    def walk(node, path):
        if node.model_ is not None and hasattr(node.model_, "x_weights_"):
            W = np.abs(np.asarray(node.model_.x_weights_))
            sel = (W > ZTH).any(1)
            vs = CHAN[sel]
            eta = node.cv_overrides_.get("eta_x", float("nan"))
            rows.append((path, "leaf" if node.is_leaf_ else "split",
                         int(sel.sum()), eta,
                         (int(vs.min()), int(vs.max())) if sel.any() else None,
                         map_elements(vs)))
        if node.left_:  walk(node.left_, path + "L")
        if node.right_: walk(node.right_, path + "R")
    walk(tree.tree_, "root")
    return rows


def make_tree(n_y, sparse=False, eta_x=0.9):
    return tbtree(base="twoblock", n_components_x=5, n_components_y=n_y, max_depth=2,
                  n_min=5, A=.3, B=.3, search="exhaustive", centre="mean", scale="std",
                  cv=5, cv_tol=0.01, n_components_x_grid=[1, 2, 3],
                  sparse=sparse, eta_x=eta_x, eta_y=0.0, cv_sparsity=False, verbose=False)


def run_scope(name, cols, etas):
    n_y = len(cols)
    YtS, YvS = Yt_full[cols], Yv_full[cols]
    out(f"\n{'='*72}\nSCOPE {name}: {cols if len(cols)<=3 else f'all {len(cols)} oxides'}\n{'='*72}")
    k = cv_pick_k(Xt, YtS, n_y)
    flat = twoblock(n_components_x=k, n_components_y=n_y, centre="mean", scale="std",
                    verbose=False).fit(Xt, YtS)
    models = {f"flat (k={k})": ("flat", flat)}
    dense = make_tree(n_y).fit(Xt, YtS)
    models["dense tbtree"] = ("tree", dense)
    for e in etas:
        models[f"sparse tbtree eta={e}"] = ("tree", make_tree(n_y, True, e).fit(Xt, YtS))

    # regime recovery + size
    out("\n-- regime recovery & size --")
    for nm, (kind, mdl) in models.items():
        if kind == "tree":
            ari, nmi, pur = regime_stats(mdl)
            out(f"  {nm:24s} depth={mdl.depth_} leaves={mdl.n_leaves_}  ARI={ari:.3f} NMI={nmi:.3f} purity={pur:.3f}")
        else:
            out(f"  {nm:24s} (single global model)")

    # prediction
    out("\n-- test RMSEP (wt-%) --")
    preds = {}
    for nm, (kind, mdl) in models.items():
        preds[nm] = np.asarray(mdl.predict(np.asarray(Xv)))
    tab = ps.DataFrame({nm: rmsep(YvS, preds[nm]) for nm in models}, index=cols).T
    out(tab.round(4).to_string())

    # per-node channel selection for the sparse trees
    for nm, (kind, mdl) in models.items():
        if kind == "tree" and "sparse" in nm:
            out(f"\n-- {nm}: per-node retained channels --")
            for path, role, nsel, eta, vr, tags in node_sparsity(mdl):
                tagstr = ", ".join(f"{t}:{c}" for t, c in sorted(tags.items(), key=lambda x: -x[1]))
                out(f"   {path:6s} {role:5s} eta={eta if eta==eta else '-'}  retained={nsel:4d}/1920  V{vr}  [{tagstr}]")
    return models


# split Y once
Yt_full = Y.iloc[itr].reset_index(drop=True)
Yv_full = Y.iloc[ite].reset_index(drop=True)

run_scope("A", ["Na2O", "Fe2O3"], etas=[0.9])
run_scope("B", OXIDES, etas=[0.9])
out("\nDONE.")
