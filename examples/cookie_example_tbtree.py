# -*- coding: utf-8 -*-
"""
End-to-end demo of `tbtree` on the cookie NIR dataset.

Run from the repository root:

    python examples/cookie_example_tbtree.py
"""

import numpy as np
import pandas as ps

from twoblock import tbtree, twoblock


def main():
    Xt = ps.read_csv("data/cookie_nir_train.csv", index_col=0).T
    Yt = ps.read_csv("data/cookie_lab_train.csv", index_col=0).T
    Xv = ps.read_csv("data/cookie_nir_test.csv", index_col=0).T
    Yv = ps.read_csv("data/cookie_lab_test.csv", index_col=0).T

    common_kwargs = dict(
        base="twoblock",
        n_components_x=3,
        max_depth=3,
        n_min=4,
        A=0.3,
        B=0.3,
        scale="None",
        verbose=False,
    )

    tree = tbtree(search="exhaustive", **common_kwargs).fit(Xt, Yt)
    tree_km = tbtree(search="kmeans", **common_kwargs).fit(Xt, Yt)

    print(
        f"\n  exhaustive : n_leaves = {tree.n_leaves_}   "
        f"depth = {tree.depth_}"
    )
    print(
        f"  kmeans     : n_leaves = {tree_km.n_leaves_}   "
        f"depth = {tree_km.depth_}\n"
    )

    yp = tree.predict(Xv)
    yp_km = tree_km.predict(Xv)
    rmsep_global = np.sqrt(((Yv.values - yp) ** 2).mean(axis=0))
    rmsep_km = np.sqrt(((Yv.values - yp_km) ** 2).mean(axis=0))
    print("  per-Y RMSEP (exhaustive):", np.round(rmsep_global, 4))
    print("  per-Y RMSEP (kmeans)    :", np.round(rmsep_km, 4))

    flat = twoblock(n_components_x=3, scale="None", verbose=False).fit(Xt, Yt)
    yp_flat = flat.predict(Xv)
    rmsep_flat = np.sqrt(((Yv.values - yp_flat) ** 2).mean(axis=0))
    print("  per-Y RMSEP (flat)      :", np.round(rmsep_flat, 4))

    for label, tr, ypv in [
        ("exhaustive", tree, yp),
        ("kmeans", tree_km, yp_km),
    ]:
        leaf_ids = tr.apply(Xv)
        print(f"\n  per-leaf RMSEP — {label}:")
        for lid in range(tr.n_leaves_):
            sel = leaf_ids == lid
            if sel.sum() == 0:
                continue
            rmsep = np.sqrt(((Yv.values[sel] - ypv[sel]) ** 2).mean(axis=0))
            n_train_leaf = len(tr.leaves_[lid].members_)
            print(
                f"    leaf {lid}: n_test={int(sel.sum()):3d}  "
                f"n_train={n_train_leaf:3d}  RMSEP={np.round(rmsep, 4)}"
            )


if __name__ == "__main__":
    main()
