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

    tree = tbtree(
        base="twoblock",
        n_components_x=3,
        max_depth=3,
        n_min=4,
        A=0.3,
        B=0.3,
        scale="None",
        verbose=True,
    ).fit(Xt, Yt)

    print(f"\n  n_leaves = {tree.n_leaves_}   depth = {tree.depth_}\n")

    yp = tree.predict(Xv)
    rmsep_global = np.sqrt(((Yv.values - yp) ** 2).mean(axis=0))
    print("  per-Y RMSEP (tbtree) :", np.round(rmsep_global, 4))

    flat = twoblock(n_components_x=3, scale="None", verbose=False).fit(Xt, Yt)
    yp_flat = flat.predict(Xv)
    rmsep_flat = np.sqrt(((Yv.values - yp_flat) ** 2).mean(axis=0))
    print("  per-Y RMSEP (flat)   :", np.round(rmsep_flat, 4))

    leaf_ids = tree.apply(Xv)
    print("\n  per-leaf RMSEP:")
    for lid in range(tree.n_leaves_):
        sel = leaf_ids == lid
        if sel.sum() == 0:
            continue
        rmsep = np.sqrt(((Yv.values[sel] - yp[sel]) ** 2).mean(axis=0))
        n_train_leaf = len(tree.leaves_[lid].members_)
        print(
            f"    leaf {lid}: n_test={int(sel.sum()):3d}  "
            f"n_train={n_train_leaf:3d}  RMSEP={np.round(rmsep, 4)}"
        )


if __name__ == "__main__":
    main()
