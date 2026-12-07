# -*- coding: utf-8 -*-
"""
Created on Wed Aug 7 18:17:46 2020

@author: Sven Serneels
"""

import unittest
from .twoblock import twoblock, coskew_hopm
import pandas as ps
import numpy as np
from sklearn.metrics import r2_score


class TestTwoBlock(unittest.TestCase):
    """Test  methods in the twoblock class"""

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

    def test_assert(self):

        tb = twoblock(n_components_x=7, n_components_y=200, scale="None")
        self.assertRaises(AssertionError, tb.fit, self.Xt, self.Yt)

        tb = twoblock(n_components_x=700, n_components_y=2, scale="None")
        self.assertRaises(AssertionError, tb.fit, self.Xt, self.Yt)

    def test_fit(self):
        """Tests fit function"""

        tb = twoblock(n_components_x=7, n_components_y=2, scale="None")
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))  # coefficients

        ypttb = tb.predict(self.Xv)

        self.assertEqual(
            ypttb.shape,
            self.Yv.shape,
        )  # predictions

        r2tbt = [
            r2_score(self.Yv.iloc[:, i], ypttb[:, i]) for i in range(self.q)
        ]

        self.assertGreaterEqual(r2tbt, [0.8 for i in range(self.q)])

    def test_fit_sparse(self):
        """Tests fit function with sparse=True"""

        tb = twoblock(
            n_components_x=7, n_components_y=2,
            eta_x=.8, scale="std", sparse=True
        )
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))

        # Sparse model should zero out some weights per component
        self.assertTrue(
            np.any(np.abs(tb.x_weights_) <= tb.zero_value),
            "Sparse X weights should have near-zero entries"
        )

        # Verify sparse-specific attributes exist
        self.assertTrue(hasattr(tb, "x_indret_"))
        self.assertTrue(hasattr(tb, "y_indret_"))

        ypttb = tb.predict(self.Xv)

        self.assertEqual(ypttb.shape, self.Yv.shape)

        r2tbt = [
            r2_score(self.Yv.iloc[:, i], ypttb[:, i]) for i in range(self.q)
        ]
        self.assertGreaterEqual(r2tbt, [0.5 for i in range(self.q)])

    def test_fit_sparse_eta_y(self):
        """Tests sparse fit with both eta_x and eta_y"""

        tb = twoblock(
            n_components_x=7, n_components_y=2,
            eta_x=.5, eta_y=.5, scale="std", sparse=True
        )
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))

        # X block should have sparsity
        self.assertTrue(
            np.any(np.abs(tb.x_weights_) <= tb.zero_value),
            "Sparse X weights should have near-zero entries"
        )

        ypttb = tb.predict(self.Xv)
        self.assertEqual(ypttb.shape, self.Yv.shape)

    def test_fit_sparse_constant_column(self):
        """Sparse fit must stay numerically stable when X carries a
        near-constant (near-zero-variance) column.

        Regression test: with a non-zero eliminated-weight sentinel, the
        std-autoscaling rescaling (multiply by 1/std) turned a flat column
        into a coefficient of order 1e9, which exploded predictions. With
        the sentinel set to exactly 0 the dead column drops out cleanly.
        """
        Xt = self.Xt.copy()
        Xv = self.Xv.copy()
        # Force the first column to be essentially constant (std ~ 1e-15).
        Xt.iloc[:, 0] = 5.0
        Xt.iloc[0, 0] = 5.0 + 1e-15
        Xv.iloc[:, 0] = 5.0

        tb = twoblock(
            n_components_x=5, n_components_y=2,
            eta_x=.9, scale="std", sparse=True
        )
        tb.fit(Xt, self.Yt)

        self.assertTrue(np.all(np.isfinite(tb.coef_)))
        self.assertLess(np.abs(tb.coef_).max(), 1e3)

        yp = tb.predict(Xv)
        self.assertTrue(np.all(np.isfinite(yp)))
        self.assertEqual(yp.shape, self.Yv.shape)

    def test_fit_constant_column_stays_finite(self):
        """A zero-scale (constant) column in X or Y must not produce
        inf/nan coefficients, loadings, or predictions.

        Before the zero-scale guards: a constant X column gave sX=0 ->
        1/sX=inf in the coef rescaling; a constant Y column centred to
        all-zeros -> its score vector collapsed -> loadings divided by
        ||scores||^2 == 0. Both now degrade gracefully (the X column is
        centred-but-unscaled; the degenerate component yields zero
        loadings)."""
        rng = np.random.default_rng(0)
        n = 60
        X = rng.normal(size=(n, 8))
        X[:, 3] = 5.0                       # constant X column
        B = rng.normal(size=(8, 3))
        Y = X @ B + 0.1 * rng.normal(size=(n, 3))
        Y[:, 1] = 2.0                       # constant Y column

        for scale in ("std", "mad", "None"):
            tb = twoblock(
                n_components_x=3, n_components_y=2,
                centre="mean", scale=scale, verbose=False,
            )
            tb.fit(X, Y)
            self.assertTrue(np.isfinite(tb.coef_).all(),
                            f"coef_ not finite at scale={scale}")
            self.assertTrue(np.isfinite(tb.x_loadings_).all(),
                            f"x_loadings_ not finite at scale={scale}")
            self.assertTrue(np.isfinite(tb.y_loadings_).all(),
                            f"y_loadings_ not finite at scale={scale}")
            self.assertTrue(np.isfinite(tb.predict(X)).all(),
                            f"predict() not finite at scale={scale}")

    def test_fit_coskew(self):
        """Coskewness objective fits and predicts with sane output."""

        tb = twoblock(
            n_components_x=7, n_components_y=2,
            scale="std", objective="coskew", verbose=False,
        )
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))
        self.assertTrue(np.isfinite(tb.coef_).all())
        self.assertTrue(np.isfinite(tb.x_weights_).all())
        self.assertTrue(np.isfinite(tb.x_expvar_).all())

        # Weight columns come out of the HOPM with unit norm
        wnorms = np.linalg.norm(tb.x_weights_, axis=0)
        np.testing.assert_allclose(wnorms, np.ones(7), rtol=1e-8)

        ypttb = tb.predict(self.Xv)
        self.assertEqual(ypttb.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(ypttb).all())

    def test_fit_combined(self):
        """Combined cov+coskew objective fits and predicts."""

        tb = twoblock(
            n_components_x=7, n_components_y=2,
            scale="std", objective="cov+coskew", gamma=.5, verbose=False,
        )
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))
        self.assertTrue(np.isfinite(tb.coef_).all())

        ypttb = tb.predict(self.Xv)
        self.assertEqual(ypttb.shape, self.Yv.shape)
        self.assertTrue(np.isfinite(ypttb).all())

    def test_fit_combined_gamma0_matches_cov(self):
        """gamma=0 takes the exact covariance SVD path (bit-exact)."""

        tb_cov = twoblock(
            n_components_x=7, n_components_y=2, scale="std",
            objective="cov", verbose=False,
        )
        tb_cov.fit(self.Xt, self.Yt)

        tb_g0 = twoblock(
            n_components_x=7, n_components_y=2, scale="std",
            objective="cov+coskew", gamma=0.0, verbose=False,
        )
        tb_g0.fit(self.Xt, self.Yt)

        np.testing.assert_array_equal(tb_cov.coef_, tb_g0.coef_)
        np.testing.assert_array_equal(tb_cov.x_weights_, tb_g0.x_weights_)

    def test_fit_combined_gamma1_matches_coskew(self):
        """gamma=1 equals the pure coskewness objective."""

        tb_cs = twoblock(
            n_components_x=5, n_components_y=2, scale="std",
            objective="coskew", verbose=False,
        )
        tb_cs.fit(self.Xt, self.Yt)

        tb_g1 = twoblock(
            n_components_x=5, n_components_y=2, scale="std",
            objective="cov+coskew", gamma=1.0, verbose=False,
        )
        tb_g1.fit(self.Xt, self.Yt)

        np.testing.assert_allclose(tb_cs.coef_, tb_g1.coef_, rtol=1e-10)

    def test_fit_coskew_sparse(self):
        """Soft-thresholding sparsity works with the coskew objective."""

        tb = twoblock(
            n_components_x=7, n_components_y=2,
            eta_x=.8, scale="std", sparse=True,
            objective="coskew", verbose=False,
        )
        tb.fit(self.Xt, self.Yt)

        self.assertEqual(tb.coef_.shape, (self.p, self.q))
        self.assertTrue(np.isfinite(tb.coef_).all())
        self.assertTrue(
            np.any(np.abs(tb.x_weights_) <= tb.zero_value),
            "Sparse coskew X weights should have near-zero entries"
        )
        self.assertTrue(hasattr(tb, "x_indret_"))
        self.assertTrue(hasattr(tb, "y_indret_"))

        ypttb = tb.predict(self.Xv)
        self.assertEqual(ypttb.shape, self.Yv.shape)

    def test_coskew_deterministic(self):
        """Two independent fits agree exactly (no RNG, pinned signs)."""

        for objective, gamma in [("coskew", .5), ("cov+coskew", .5)]:
            tb1 = twoblock(
                n_components_x=5, n_components_y=2, scale="std",
                objective=objective, gamma=gamma, verbose=False,
            )
            tb1.fit(self.Xt, self.Yt)
            tb2 = twoblock(
                n_components_x=5, n_components_y=2, scale="std",
                objective=objective, gamma=gamma, verbose=False,
            )
            tb2.fit(self.Xt, self.Yt)

            np.testing.assert_array_equal(tb1.coef_, tb2.coef_)
            np.testing.assert_array_equal(tb1.x_weights_, tb2.x_weights_)

    def test_coskew_invalid_params(self):
        """Unknown objective or out-of-range gamma raise at fit time."""

        tb = twoblock(n_components_x=2, objective="kurtosis", verbose=False)
        self.assertRaises(AssertionError, tb.fit, self.Xt, self.Yt)

        tb = twoblock(
            n_components_x=2, objective="cov+coskew", gamma=1.5,
            verbose=False,
        )
        self.assertRaises(AssertionError, tb.fit, self.Xt, self.Yt)

    def test_coskew_multistart_escapes_local_max(self):
        """The default multi-start beats the single SVD warm start on a
        landscape with a covariance-attractive local maximum.

        Column 1 (w_lin) carries the dominant covariance signal plus a
        mild coskewness of its own, so the SVD-warm-started ascent
        (n_hopm_starts=1) converges into its basin. Column 0 (z,
        antithetic, hence covariance-silent) is the global coskewness
        maximizer; the coordinate starts of the default multi-start
        find it."""
        rng = np.random.default_rng(7)
        n = 1200
        half = n // 2
        g = rng.standard_normal(half)
        z = np.concatenate([g, -g])
        w_lin = rng.standard_normal(n)
        X = np.column_stack([z, w_lin, rng.standard_normal((n, 3))])
        Y = np.column_stack([
            w_lin + 0.3 * (w_lin ** 2 - 1)
            + 0.05 * rng.standard_normal(n),
            (z ** 2 - 1) + 0.05 * rng.standard_normal(n),
        ])

        def attained_coskew(X, Y, w):
            """max_b E[(Xs w)^2 (Ys b)] over unit b, on scaled data."""
            Xs = (X - X.mean(0)) / X.std(0)
            Ys = (Y - Y.mean(0)) / Y.std(0)
            t = Xs @ (w / np.linalg.norm(w))
            return np.linalg.norm(Ys.T @ (t * t) / len(t))

        f = {}
        w = {}
        for k in (1, 5):
            tb = twoblock(
                n_components_x=1, n_components_y=1, scale="std",
                objective="coskew", n_hopm_starts=k, verbose=False,
            )
            tb.fit(X, Y)
            wi = tb.x_weights_[:, 0]
            w[k] = np.abs(wi) / np.linalg.norm(wi)
            f[k] = attained_coskew(X, Y, wi)

        # single start is trapped by the covariance decoy
        self.assertGreater(w[1][1], 0.9)
        # multi-start recovers the global coskewness direction ...
        self.assertGreater(w[5][0], 0.9)
        # ... with a strictly better objective
        self.assertGreater(f[5], f[1] + 0.1)

    def test_coskew_recovers_planted_skew_direction(self):
        """'coskew' finds a direction that covariance is blind to.

        z is sampled antithetically (z paired with -z), so the sample
        covariance of z with y = (z^2 - 1) + 0.1*x2 vanishes up to the
        small additive noise: cov(z, z^2) = mean(z^3) = 0 exactly by
        construction. The covariance objective therefore locks onto the
        weak linear decoy x2, while E[z^2 y] = E[z^4] - E[z^2] = 2
        makes the coskewness objective recover the z direction."""
        rng = np.random.default_rng(42)
        half = 500
        g = rng.standard_normal(half)
        z = np.concatenate([g, -g])
        n = 2 * half
        x2 = rng.standard_normal(n)
        noise = rng.standard_normal((n, 4))
        X = np.column_stack([z, x2, noise])
        y = (z ** 2 - 1) + 0.1 * x2 + 0.05 * rng.standard_normal(n)
        Y = y.reshape(-1, 1)

        w = {}
        for objective in ("cov", "coskew"):
            tb = twoblock(
                n_components_x=1, n_components_y=1, scale="std",
                objective=objective, verbose=False,
            )
            tb.fit(X, Y)
            wi = tb.x_weights_[:, 0]
            w[objective] = wi / np.linalg.norm(wi)

        self.assertGreater(np.abs(w["coskew"][0]), 0.9)
        self.assertLess(np.abs(w["cov"][0]), 0.5)


class TestCoskewHOPM(unittest.TestCase):
    """Test the standalone rank-1 coskewness decomposition."""

    @classmethod
    def setUp(self):
        rng = np.random.default_rng(42)
        half = 500
        g = rng.standard_normal(half)
        # Antithetic sampling: cov(z, z**2) vanishes exactly, so the
        # planted direction is invisible to a second-moment criterion.
        z = np.concatenate([g, -g])
        n = 2 * half
        x2 = rng.standard_normal(n)
        self.X = np.column_stack([z, x2, rng.standard_normal((n, 4))])
        y = (z ** 2 - 1) + 0.1 * x2 + 0.05 * rng.standard_normal(n)
        self.Y = y.reshape(-1, 1)

    def test_recovers_planted_skew_direction(self):
        """Coskewness finds the planted direction covariance cannot see."""
        w, v, f = coskew_hopm(self.X, self.Y)
        self.assertEqual(w.shape, (self.X.shape[1],))
        self.assertEqual(v.shape, (self.Y.shape[1],))
        self.assertAlmostEqual(float(np.linalg.norm(w)), 1.0, places=8)
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=8)
        self.assertGreater(np.abs(w[0]), 0.9)
        self.assertGreater(f, 0.0)

    def test_matches_estimator_first_component(self):
        """The standalone solver agrees with twoblock's first component."""
        w, _, _ = coskew_hopm(self.X, self.Y)
        tb = twoblock(n_components_x=1, n_components_y=1, scale="std",
                      objective="coskew", verbose=False).fit(self.X, self.Y)
        w_tb = tb.x_weights_[:, 0]
        w_tb = w_tb / np.linalg.norm(w_tb)
        np.testing.assert_allclose(np.abs(w), np.abs(w_tb), atol=1e-6)

    def test_gamma_zero_is_the_covariance_svd(self):
        """gamma = 0 reduces to the covariance objective exactly."""
        w, _, _ = coskew_hopm(self.X, self.Y, gamma=0.0)
        tb = twoblock(n_components_x=1, n_components_y=1, scale="std",
                      objective="cov", verbose=False).fit(self.X, self.Y)
        w_tb = tb.x_weights_[:, 0]
        w_tb = w_tb / np.linalg.norm(w_tb)
        np.testing.assert_allclose(np.abs(w), np.abs(w_tb), atol=1e-8)
        # ...and picks the decoy rather than the planted direction.
        self.assertLess(np.abs(w[0]), 0.5)

    def test_deterministic_and_accepts_dataframes(self):
        """Repeated calls agree; pandas input matches numpy input."""
        w1, v1, f1 = coskew_hopm(self.X, self.Y, gamma=0.5)
        w2, v2, f2 = coskew_hopm(ps.DataFrame(self.X), ps.DataFrame(self.Y),
                                 gamma=0.5)
        np.testing.assert_allclose(w1, w2, atol=1e-12)
        np.testing.assert_allclose(v1, v2, atol=1e-12)
        self.assertAlmostEqual(f1, f2, places=12)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            coskew_hopm(self.X, self.Y[:10])
        with self.assertRaises(ValueError):
            coskew_hopm(self.X, self.Y, gamma=1.5)
        with self.assertRaises(ValueError):
            coskew_hopm(self.X, self.Y, n_starts=0)


def _cos(a, b):
    return float(
        np.abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    )


class TestStandardizedCoskew(unittest.TestCase):
    """Score-standardized (whitened) coskewness objective.

    Population theory on a two-regime mean-shift mixture with common
    within-regime covariance Sw: the raw unit-norm criterion maximizes
    at the shift direction delta_x, while the standardized criterion
    maximizes at the Fisher/LDA direction Sigma^{-1} delta_x. The
    designs below make those two targets clearly non-collinear.
    """

    @classmethod
    def setUp(self):
        rng = np.random.default_rng(3)
        n, p, q, pi = 20000, 4, 2, 0.75
        self.dx = np.array([1.5, 0.0, 0.0, 0.0])
        self.dy = np.array([1.0, 0.4])
        # Strong within-regime correlation between coordinates 1 and 2:
        # Sigma^{-1} dx then points into (1, -0.95, ...) while the raw
        # shift stays on coordinate 1, so the two targets are far apart.
        Sw = np.array([[1.0, 0.95, 0.0, 0.0],
                       [0.95, 1.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0]])
        L = np.linalg.cholesky(Sw)
        lab = rng.random(n) < pi
        X = rng.standard_normal((n, p)) @ L.T
        X += np.where(lab[:, None], (1 - pi) * self.dx, -pi * self.dx)
        Y = 0.5 * rng.standard_normal((n, q))
        Y += np.where(lab[:, None], (1 - pi) * self.dy, -pi * self.dy)
        self.X, self.Y, self.Sw, self.pi = X, Y, Sw, pi
        # Total X covariance = within + between (population)
        Sx = Sw + pi * (1 - pi) * np.outer(self.dx, self.dx)
        self.fisher = np.linalg.solve(Sx, self.dx)

    def test_raw_and_standardized_targets(self):
        """Raw -> shift direction; standardized -> Fisher direction."""
        # The two population targets must genuinely differ for this
        # test to discriminate.
        self.assertLess(_cos(self.dx, self.fisher), 0.75)
        w_raw, _, _ = coskew_hopm(self.X, self.Y, scale="None")
        w_std, _, f_std = coskew_hopm(self.X, self.Y, scale="None",
                                      standardize=True)
        self.assertGreater(_cos(w_raw, self.dx), 0.9)
        self.assertGreater(_cos(w_std, self.fisher), 0.9)
        self.assertLess(_cos(w_std, self.dx), 0.85)
        self.assertGreater(f_std, 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(w_std)), 1.0, places=8)

    def test_standardize_is_scale_invariant(self):
        """Rescaling a column maps the direction by the inverse scale."""
        d = np.ones(self.X.shape[1])
        d[1] = 1000.0
        w0, _, f0 = coskew_hopm(self.X, self.Y, scale="None",
                                standardize=True)
        w1, _, f1 = coskew_hopm(self.X * d, self.Y, scale="None",
                                standardize=True)
        # X D with weights w1 gives the scores of X with weights D w1:
        # the standardized criterion must recover the same direction.
        self.assertGreater(_cos(d * w1, w0), 0.999)
        # ...and the attained (scale-invariant) objective is unchanged.
        self.assertAlmostEqual(f0, f1, places=6)

    def test_estimator_standardize_fits_and_predicts(self):
        """twoblock(standardize=True) fits, differs from the raw fit."""
        tb_std = twoblock(n_components_x=2, n_components_y=1,
                          scale="None", objective="coskew",
                          standardize=True, verbose=False)
        tb_std.fit(self.X, self.Y)
        self.assertTrue(np.isfinite(tb_std.coef_).all())
        self.assertTrue(np.isfinite(tb_std.predict(self.X)).all())
        wn = np.linalg.norm(tb_std.x_weights_, axis=0)
        np.testing.assert_allclose(wn, np.ones(2), rtol=1e-8)

        tb_raw = twoblock(n_components_x=2, n_components_y=1,
                          scale="None", objective="coskew",
                          verbose=False)
        tb_raw.fit(self.X, self.Y)
        self.assertLess(
            _cos(tb_std.x_weights_[:, 0], tb_raw.x_weights_[:, 0]), 0.95
        )

    def test_standardize_needs_gamma(self):
        with self.assertRaises(ValueError):
            coskew_hopm(self.X, self.Y, gamma=0.0, standardize=True)


if __name__ == "__main__":
    unittest.main()
