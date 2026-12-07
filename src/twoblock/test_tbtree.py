# -*- coding: utf-8 -*-
"""
Tests for the `tbtree` class.

Author: Sven Serneels
"""

import unittest

import numpy as np
import pandas as ps

from .rtb import rtb
from .tbtree import (
    _TBNode,
    _search_cut_exhaustive,
    _search_cut_kmeans,
    _search_cut_polynomial,
    tbtree,
)
from .twoblock import twoblock


class TestTBTree(unittest.TestCase):
    """Test methods in the tbtree class."""

    @classmethod
    def setUpClass(cls):
        print("...setupClass")

    @classmethod
    def tearDownClass(cls):
        print("...teardownClass")

    @classmethod
    def setUp(self):
        self.Yt = ps.read_csv("./data/cookie_lab_train.csv", index_col=0).T
        self.Xt = ps.read_csv("./data/cookie_nir_train.csv", index_col=0).T
        self.Yv = ps.read_csv("./data/cookie_lab_test.csv", index_col=0).T
        self.Xv = ps.read_csv("./data/cookie_nir_test.csv", index_col=0).T
        self.n_train = self.Xt.shape[0]
        self.p = self.Xt.shape[1]
        self.q = self.Yt.shape[1]

    @classmethod
    def tearDown(self):
        del self.Xt
        del self.Yt
        del self.Xv
        del self.Yv
        del self.p
        del self.q
        del self.n_train

    def test_fit_shapes(self):
        """Tree builds, leaves partition the training rows, depth is honoured."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3, scale="None", verbose=False
        ).fit(self.Xt, self.Yt)

        self.assertIsInstance(tree.tree_, _TBNode)
        self.assertGreaterEqual(tree.n_leaves_, 2)
        self.assertLessEqual(tree.depth_, 2)

        members_concat = np.concatenate([leaf.members_ for leaf in tree.leaves_])
        self.assertEqual(sorted(members_concat.tolist()), list(range(self.n_train)))
        self.assertEqual(len(set(members_concat.tolist())), self.n_train)

    def test_predict_shapes(self):
        """predict / apply / transform return the expected shapes and ranges."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3, scale="None", verbose=False
        ).fit(self.Xt, self.Yt)

        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)

        leaf_ids = tree.apply(self.Xv)
        self.assertEqual(leaf_ids.shape, (self.Xv.shape[0],))
        self.assertTrue(((leaf_ids >= 0) & (leaf_ids < tree.n_leaves_)).all())

        t_leaf = tree.transform(self.Xv)
        self.assertEqual(t_leaf.shape, (self.Xv.shape[0],))

    def test_constraints_honoured(self):
        """max_depth and n_min constraints hold across a small grid."""
        for max_depth in (1, 3):
            for n_min in (3, 6):
                tree = tbtree(
                    n_components_x=2,
                    max_depth=max_depth,
                    n_min=n_min,
                    scale="None",
                    verbose=False,
                ).fit(self.Xt, self.Yt)
                self.assertLessEqual(tree.depth_, max_depth)
                smallest = min(len(leaf.members_) for leaf in tree.leaves_)
                self.assertGreaterEqual(smallest, n_min)

    def test_leaf_beats_root_rmse(self):
        """Tree's training-set RMSE is lower than a flat twoblock baseline."""
        tree = tbtree(
            n_components_x=3, max_depth=3, n_min=4, scale="None", verbose=False
        ).fit(self.Xt, self.Yt)

        yp_tree = tree.predict(self.Xt)
        rmse_tree = np.sqrt(((self.Yt.values - yp_tree) ** 2).mean())

        flat = twoblock(n_components_x=3, scale="None", verbose=False).fit(
            self.Xt, self.Yt
        )
        yp_flat = flat.predict(self.Xt)
        rmse_flat = np.sqrt(((self.Yt.values - yp_flat) ** 2).mean())

        self.assertLess(rmse_tree, rmse_flat)

    def test_base_swap_rtb(self):
        """`base='rtb'` produces a tree of `rtb` leaf models."""
        tree = tbtree(
            base="rtb",
            n_components_x=2,
            max_depth=2,
            n_min=3,
            scale="mad",
            centre="median",
            base_kwargs={"fun": "Hampel"},
            verbose=False,
        ).fit(self.Xt, self.Yt)

        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        for leaf in tree.leaves_:
            if leaf.model_ is not None:
                self.assertIsInstance(leaf.model_, rtb)

    def test_search_methods_agree(self):
        """Polynomial and exhaustive searches return similar enough cuts."""
        rng = np.random.RandomState(0)
        N = 80
        t1 = rng.randn(N)
        Y = rng.randn(N, 2)

        k_e, thr_e, cost_e = _search_cut_exhaustive(t1, Y, 0.3, 0.3, 5)
        k_p, thr_p, cost_p = _search_cut_polynomial(t1, Y, 0.3, 0.3, 5)
        self.assertIsNotNone(k_e)
        self.assertIsNotNone(k_p)
        # Polynomial is a heuristic; cost can be slightly worse, never NaN.
        self.assertLessEqual(cost_p, cost_e * 1.05)

    def test_cv_components(self):
        """`cv=3` selects a per-node n_components and stores it on each node."""
        tree = tbtree(
            n_components_x=3, max_depth=2, n_min=4,
            cv=3,
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)

        # at least one node has CV-selected params recorded
        nodes_with_cv = [
            leaf for leaf in tree.leaves_ if leaf.cv_overrides_
        ]
        self.assertGreater(len(nodes_with_cv), 0)
        for leaf in tree.leaves_:
            if not leaf.cv_overrides_:
                continue
            n_x = leaf.cv_overrides_["n_components_x"]
            self.assertIn(n_x, [1, 2, 3])

        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_cv_sparsity(self):
        """`cv_sparsity=True` searches over a small eta grid and fits cleanly."""
        tree = tbtree(
            n_components_x=2, max_depth=1, n_min=4,
            sparse=True, eta_x=.5, eta_y=.5,
            cv=3, cv_sparsity=True,
            eta_x_grid=[0.1, 0.5],
            scale="std", verbose=False,
        ).fit(self.Xt, self.Yt)

        for leaf in tree.leaves_:
            if leaf.cv_overrides_:
                self.assertIn(leaf.cv_overrides_["eta_x"], [0.1, 0.5])

    def test_cv_termination_default_prunes(self):
        """Default ``cv_tol=0.01`` produces a tree no larger than ``cv_tol=-1``
        (which lets every split through)."""
        common = dict(
            n_components_x=2, max_depth=3, n_min=4,
            cv=3, scale="None", verbose=False,
        )
        tree_default = tbtree(**common).fit(self.Xt, self.Yt)
        tree_open = tbtree(cv_tol=-1.0, **common).fit(self.Xt, self.Yt)

        self.assertLessEqual(tree_default.n_leaves_, tree_open.n_leaves_)
        for tree in (tree_default, tree_open):
            yp = tree.predict(self.Xv)
            self.assertEqual(yp.shape, self.Yv.shape)
            self.assertTrue(np.isfinite(yp).all())

    def test_cv_termination_off_when_cv_none(self):
        """``cv=None`` keeps the gate inactive — tree shape is independent of
        ``cv_tol``."""
        common = dict(
            n_components_x=2, max_depth=2, n_min=4,
            cv=None, scale="None", verbose=False,
        )
        tree_low = tbtree(cv_tol=0.01, **common).fit(self.Xt, self.Yt)
        tree_high = tbtree(cv_tol=0.99, **common).fit(self.Xt, self.Yt)
        self.assertEqual(tree_low.n_leaves_, tree_high.n_leaves_)
        self.assertEqual(tree_low.depth_, tree_high.depth_)

    def test_cv_score_populated(self):
        """Every node fitted with ``cv`` set carries a ``cv_score_``: finite
        when CV could run on its rows, NaN when the node was too small."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=4,
            cv=3, scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)

        # Walk the whole tree, not just leaves.
        def _walk(node):
            yield node
            if node.left_ is not None:
                yield from _walk(node.left_)
            if node.right_ is not None:
                yield from _walk(node.right_)

        nodes = list(_walk(tree.tree_))
        # The root must have a finite CV score — it has the full training set.
        self.assertTrue(np.isfinite(tree.tree_.cv_score_))
        # Every cv_score_ is either finite or NaN (never inf).
        for n in nodes:
            self.assertFalse(np.isposinf(n.cv_score_))
            self.assertFalse(np.isneginf(n.cv_score_))

    def test_search_kmeans_fits(self):
        """`search='kmeans'` builds a tree on multivariate Y and predicts."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3,
            search="kmeans", scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)

        self.assertIsInstance(tree.tree_, _TBNode)
        self.assertGreaterEqual(tree.n_leaves_, 1)
        self.assertLessEqual(tree.depth_, 2)

        members_concat = np.concatenate([leaf.members_ for leaf in tree.leaves_])
        self.assertEqual(sorted(members_concat.tolist()), list(range(self.n_train)))

        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_search_kmeans_rejects_univariate_y(self):
        """`search='kmeans'` raises on a single-column Y."""
        Y_uni = self.Yt.iloc[:, [0]]
        with self.assertRaises(ValueError):
            tbtree(
                n_components_x=2, max_depth=2, n_min=3,
                search="kmeans", scale="None", verbose=False,
            ).fit(self.Xt, Y_uni)

    def test_search_cut_kmeans_basic(self):
        """`_search_cut_kmeans` returns a valid cut on a separable toy plane."""
        rng = np.random.RandomState(0)
        N = 80
        # Two well-separated blobs in (t1, u1).
        t1 = np.concatenate([rng.randn(N // 2) - 2.0, rng.randn(N // 2) + 2.0])
        u1 = np.concatenate([rng.randn(N // 2) - 1.0, rng.randn(N // 2) + 1.0])
        Y = np.column_stack([u1, rng.randn(N)])

        k, thr, cost = _search_cut_kmeans(t1, u1, Y, 0.3, 0.3, 5)
        self.assertIsNotNone(k)
        self.assertGreaterEqual(k, 5)
        self.assertLessEqual(k, N - 5)
        self.assertTrue(np.isfinite(cost))
        # Threshold should land between the two blob means.
        self.assertGreater(thr, -2.0)
        self.assertLess(thr, 2.0)

    def test_kmeans_plane_t1_t2_fits(self):
        """`search='kmeans'` with `kmeans_plane='t1_t2'` fits and predicts."""
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
            search="kmeans", kmeans_plane="t1_t2",
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_kmeans_plane_u1_u2_fits(self):
        """`search='kmeans'` with `kmeans_plane='u1_u2'` fits and predicts."""
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
            search="kmeans", kmeans_plane="u1_u2",
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_kmeans_plane_t1_t2_requires_two_x_components(self):
        with self.assertRaises(ValueError):
            tbtree(
                n_components_x=1, max_depth=2, n_min=3,
                search="kmeans", kmeans_plane="t1_t2",
                scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)

    def test_kmeans_plane_u1_u2_requires_two_y_components(self):
        with self.assertRaises(ValueError):
            tbtree(
                n_components_x=2, n_components_y=1, max_depth=2, n_min=3,
                search="kmeans", kmeans_plane="u1_u2",
                scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)

    def test_kmeans_plane_invalid_raises(self):
        with self.assertRaises(ValueError):
            tbtree(
                n_components_x=2, max_depth=2, n_min=3,
                search="kmeans", kmeans_plane="bogus",
                scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)

    def test_impurity_kurtosis_u_fits(self):
        """`impurity='kurtosis_u'` builds a finite tree and predicts."""
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
            impurity="kurtosis_u", n_u_components=2,
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        self.assertGreaterEqual(tree.n_leaves_, 1)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_impurity_kurtosis_u_picks_bimodal_split(self):
        """On a clean bimodal-mixture toy, ``kurtosis_u`` recovers the
        true regime as the root cut."""
        rng = np.random.default_rng(0)
        n = 120
        mask = (np.arange(n) < n // 2).astype(float)
        X = np.column_stack([
            mask * 3 + 0.5 * rng.normal(size=n),
            rng.normal(size=n),
        ])
        Y = np.column_stack([
            mask * 4 + 0.2 * rng.normal(size=n),
            -mask * 2 + 0.2 * rng.normal(size=n),
        ])
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=1, n_min=10,
            impurity="kurtosis_u", n_u_components=2,
            scale="None", verbose=False,
        ).fit(X, Y)
        # At depth 1 with a clean bimodal mixture, the split should give
        # two leaves each dominated by one regime (purity > 0.95).
        self.assertEqual(tree.n_leaves_, 2)
        labels = tree.apply(X)
        purities = []
        for lab in np.unique(labels):
            sel = labels == lab
            purities.append(max((mask[sel] == 0).sum(), (mask[sel] == 1).sum())
                            / sel.sum())
        self.assertGreater(min(purities), 0.95)

    def test_impurity_slope_fits(self):
        """`impurity='slope'` builds a finite tree on cookie data."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3,
            impurity="slope", gamma=0.5,
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        self.assertGreaterEqual(tree.n_leaves_, 1)
        self.assertLessEqual(tree.n_leaves_, 4)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_impurity_invalid_raises(self):
        """Unknown ``impurity`` value is rejected at fit-time."""
        with self.assertRaises(ValueError):
            tbtree(
                n_components_x=2, max_depth=2, n_min=3,
                impurity="bogus", scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)

    def test_impurity_variance_u_fits(self):
        """`impurity='variance_u'` builds a finite tree and predicts."""
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
            impurity="variance_u", n_u_components=1,
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        self.assertGreaterEqual(tree.n_leaves_, 1)
        self.assertLessEqual(tree.n_leaves_, 4)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_impurity_variance_u_search_modes(self):
        """``impurity='variance_u'`` runs through every search mode."""
        for search in ("exhaustive", "polynomial", "kmeans"):
            tree = tbtree(
                n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
                impurity="variance_u", n_u_components=1, search=search,
                scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)
            yp = tree.predict(self.Xv)
            self.assertEqual(yp.shape, self.Yv.shape)
            self.assertTrue(np.isfinite(yp).all())

    def test_impurity_variance_u_reduces_to_variance_when_q1(self):
        """With univariate Y, ``variance_u`` reduces to ``variance``: same
        tree structure (leaves, depth) and bit-identical predictions."""
        Yt1 = self.Yt.iloc[:, [0]]
        Yv1 = self.Yv.iloc[:, [0]]
        kw = dict(
            n_components_x=2, n_components_y=1, max_depth=2, n_min=3,
            scale="None", verbose=False,
        )
        tree_u = tbtree(impurity="variance_u", n_u_components=1, **kw).fit(
            self.Xt, Yt1
        )
        tree_y = tbtree(impurity="variance", **kw).fit(self.Xt, Yt1)
        self.assertEqual(tree_u.n_leaves_, tree_y.n_leaves_)
        self.assertEqual(tree_u.depth_, tree_y.depth_)
        yp_u = tree_u.predict(Yv1.shape[0] and self.Xv)
        yp_y = tree_y.predict(self.Xv)
        # u_1 = Y q_1 with q_1 = +-1 in 1-D ⇒ Var(u_1) = Var(Y), so the
        # impurity cost is identical at every candidate cut and the trees
        # match bit-for-bit.
        np.testing.assert_allclose(yp_u, yp_y, atol=1e-12)

    def test_impurity_variance_u_clamps_n_u_components(self):
        """``n_u_components`` is clamped to the number of available u
        columns; requesting more than ``n_components_y`` does not error."""
        tree = tbtree(
            n_components_x=2, n_components_y=2, max_depth=2, n_min=3,
            impurity="variance_u", n_u_components=99,
            scale="None", verbose=False,
        ).fit(self.Xt, self.Yt)
        yp = tree.predict(self.Xv)
        self.assertTrue(np.isfinite(yp).all())

    def test_impurity_slope_search_modes(self):
        """``impurity='slope'`` runs through every search mode and predicts
        in their shape contracts."""
        for search in ("exhaustive", "polynomial", "kmeans"):
            tree = tbtree(
                n_components_x=2, max_depth=2, n_min=3,
                impurity="slope", gamma=0.0, search=search,
                scale="None", verbose=False,
            ).fit(self.Xt, self.Yt)
            yp = tree.predict(self.Xv)
            self.assertEqual(yp.shape, self.Yv.shape)
            self.assertTrue(np.isfinite(yp).all())

    def test_AB_sweep_sane(self):
        """A and B sweeps fit, produce finite predictions and 1-4 leaves."""
        for A, B in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.3, 0.3)]:
            tree = tbtree(
                n_components_x=2,
                max_depth=2,
                n_min=3,
                A=A,
                B=B,
                scale="None",
                verbose=False,
            ).fit(self.Xt, self.Yt)
            self.assertGreaterEqual(tree.n_leaves_, 1)
            self.assertLessEqual(tree.n_leaves_, 4)
            yp = tree.predict(self.Xv)
            self.assertTrue(np.isfinite(yp).all())

    def test_objective_coskew_fits(self):
        """Per-node coskewness objectives build a working tree."""
        for objective in ("coskew", "cov+coskew"):
            tree = tbtree(
                n_components_x=2, max_depth=2, n_min=3, scale="std",
                objective=objective, verbose=False,
            ).fit(self.Xt, self.Yt)
            self.assertGreaterEqual(tree.n_leaves_, 1)
            yp = tree.predict(self.Xv)
            self.assertEqual(yp.shape, self.Yv.shape)
            self.assertTrue(np.isfinite(yp).all())

    def test_objective_coskew_kmeans_plane(self):
        """Coskew objective composes with the (t1, u1) k-means split."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3, scale="std",
            objective="coskew", search="kmeans", kmeans_plane="t1_u1",
            verbose=False,
        ).fit(self.Xt, self.Yt)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())

    def test_objective_requires_twoblock_base(self):
        """Coskew objectives are rejected for the robust bases."""
        tree = tbtree(base="rtb", objective="coskew", verbose=False)
        with self.assertRaises(ValueError):
            tree.fit(self.Xt, self.Yt)

    def test_objective_cov_unchanged(self):
        """objective='cov' (default) reproduces the pre-coskew tree."""
        kw = dict(n_components_x=2, max_depth=2, n_min=3, scale="None",
                  verbose=False)
        t_default = tbtree(**kw).fit(self.Xt, self.Yt)
        t_cov = tbtree(objective="cov", **kw).fit(self.Xt, self.Yt)
        np.testing.assert_array_equal(
            t_default.predict(self.Xv), t_cov.predict(self.Xv)
        )

    def test_leaf_objective_none_is_coupled(self):
        """leaf_objective=None leaves the coupled behaviour bit-identical."""
        kw = dict(n_components_x=2, max_depth=2, n_min=3, scale="std",
                  objective="coskew", n_hopm_starts=3, verbose=False)
        coupled = tbtree(**kw).fit(self.Xt, self.Yt)
        explicit = tbtree(leaf_objective=None, **kw).fit(self.Xt, self.Yt)
        np.testing.assert_array_equal(
            coupled.predict(self.Xv), explicit.predict(self.Xv)
        )

    def test_decoupled_split_and_leaf_objectives(self):
        """Coskew split + cov leaves: tree fits, leaves carry the leaf
        objective, routing is inherited from the split objective."""
        for split in ("coskew", "cov+coskew"):
            tree = tbtree(
                n_components_x=2, max_depth=2, n_min=3, scale="std",
                split_objective=split, leaf_objective="cov",
                n_hopm_starts=3, verbose=False,
            ).fit(self.Xt, self.Yt)
            # every fitted leaf model is a plain covariance twoblock
            for lf in tree.leaves_:
                if lf.model_ is not None:
                    self.assertEqual(lf.model_.objective, "cov")
            yp = tree.predict(self.Xv)
            self.assertEqual(yp.shape, self.Yv.shape)
            self.assertTrue(np.isfinite(yp).all())

    def test_leaf_objective_requires_twoblock_base(self):
        """Decoupled leaf objective is rejected for the robust bases."""
        tree = tbtree(base="rtb", leaf_objective="cov", verbose=False)
        with self.assertRaises(ValueError):
            tree.fit(self.Xt, self.Yt)

    def test_standardize_forwarded_and_fits(self):
        """standardize reaches every per-node base estimator and the
        standardized coskew tree fits and predicts."""
        tree = tbtree(
            n_components_x=2, max_depth=2, n_min=3, scale="std",
            objective="coskew", standardize=True, verbose=False,
        )
        self.assertTrue(tree._make_base().standardize)
        self.assertFalse(tbtree(verbose=False)._make_base().standardize)
        tree.fit(self.Xt, self.Yt)
        self.assertGreaterEqual(tree.n_leaves_, 1)
        yp = tree.predict(self.Xv)
        self.assertEqual(yp.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(yp).all())


    def test_presets_construct_and_override(self):
        """Presets set the paper configuration; overrides take precedence."""
        from .tbtree import PRESETS
        self.assertIs(tbtree.PRESETS, PRESETS)
        for name, cfg in PRESETS.items():
            t = tbtree.from_preset(name, n_components_x=3)
            params = t.get_params()
            for key, val in cfg.items():
                self.assertEqual(params[key], val, f"{name}: {key}")
            self.assertEqual(params["n_components_x"], 3)
        t = tbtree.from_preset("prediction", n_min=10, cv=None)
        self.assertEqual(t.n_min, 10)
        self.assertIsNone(t.cv)
        with self.assertRaises(ValueError):
            tbtree.from_preset("no_such_preset")

    def test_preset_prediction_matches_paper_config(self):
        """'prediction' equals the explicit Table 2 configuration."""
        explicit = tbtree(
            base="twoblock", n_components_x=5, n_components_y=2,
            max_depth=4, n_min=40, A=0.3, B=0.3, scale="std", cv=5,
            cv_tol=0.01, objective_gamma=0.5, verbose=False,
            split_objective="cov+coskew", leaf_objective="cov")
        preset = tbtree.from_preset("prediction", n_components_x=5,
                                    n_components_y=2)
        self.assertEqual(preset._resolved_split_objective(),
                         explicit._resolved_split_objective())
        self.assertEqual(preset._resolved_leaf_objective(),
                         explicit._resolved_leaf_objective())
        df = ps.read_csv("./data/energy_efficiency.csv")
        X = df.iloc[:400, :8].to_numpy(dtype="float64")
        Y = df[["heating_load", "cooling_load"]].iloc[:400].to_numpy(
            dtype="float64")
        Xn = df.iloc[400:500, :8].to_numpy(dtype="float64")
        np.testing.assert_allclose(preset.fit(X, Y).predict(Xn),
                                   explicit.fit(X, Y).predict(Xn))

    def test_presets_fit(self):
        """Every preset fits and predicts on the energy-efficiency data."""
        df = ps.read_csv("./data/energy_efficiency.csv")
        X = df.iloc[:400, :8].to_numpy(dtype="float64")
        Y = df[["heating_load", "cooling_load"]].iloc[:400].to_numpy(
            dtype="float64")
        for name in tbtree.PRESETS:
            t = tbtree.from_preset(name, n_components_x=3,
                                   n_components_y=2).fit(X, Y)
            self.assertGreaterEqual(t.n_leaves_, 1)
            self.assertTrue(np.isfinite(t.predict(X[:20])).all())


if __name__ == "__main__":
    unittest.main()
