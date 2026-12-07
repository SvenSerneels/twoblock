# -*- coding: utf-8 -*-
"""
Unit tests for the crtb (Cellwise Robust Twoblock) class.

@author: Sven Serneels
"""

import unittest

import numpy as np
import pandas as ps

from .crtb import crtb
from .rtb import rtb


def _gas_turbine_contaminated():
    """Fixed gas-turbine subset with planted row and cell outliers."""
    gt = ps.read_csv("./data/gas_turbine.csv")
    gt = gt[gt["year"] == 2011].iloc[:300]
    X = gt[["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY",
            "CDP"]].to_numpy(dtype="float64")
    Y = gt[["CO", "NOX"]].to_numpy(dtype="float64")
    rng = np.random.default_rng(7)
    sd = X[:200].std(axis=0)
    rows = rng.choice(200, size=10, replace=False)
    X[rows] += 6 * sd
    cells = [(int(i), int(j)) for i, j in zip(rng.choice(200, 20),
                                              rng.choice(9, 20))]
    for i, j in cells:
        X[i, j] += 8 * sd[j]
    return X[:200], Y[:200], X[200:], Y[200:], rows, cells


class TestCRTB(unittest.TestCase):
    """Test methods in the crtb class"""

    @classmethod
    def setUpClass(cls):
        (cls.Xt, cls.Yt, cls.Xv, cls.Yv,
         cls.out_rows, cls.out_cells) = _gas_turbine_contaminated()
        cls.n, cls.p = cls.Xt.shape
        cls.q = cls.Yt.shape[1]

    def _fit(self, **kwargs):
        args = dict(n_components_x=3, n_components_y=2, verbose=False)
        args.update(kwargs)
        return crtb(**args).fit(self.Xt, self.Yt)

    def test_is_rtb(self):
        self.assertTrue(issubclass(crtb, rtb))

    def test_fit_shapes(self):
        c = self._fit()
        self.assertEqual(c.coef_.shape, (self.p, self.q))
        self.assertEqual(c.x_scores_.shape, (self.n, 3))
        self.assertEqual(c.y_scores_.shape, (self.n, 2))
        self.assertEqual(c.caseweights_.shape, (self.n,))
        self.assertEqual(c.x_cellweights_.shape, (self.n, self.p))
        self.assertEqual(c.y_cellweights_.shape, (self.n, self.q))
        self.assertEqual(c.x_cellwise_outliers_.shape, (self.n, self.p))
        self.assertEqual(c.y_cellwise_outliers_.shape, (self.n, self.q))

    def test_predict(self):
        c = self._fit()
        yp = c.predict(self.Xv)
        self.assertEqual(yp.shape, (self.Xv.shape[0], self.q))
        self.assertTrue(np.isfinite(yp).all())

    def test_weights_in_unit_interval(self):
        c = self._fit()
        for w in (c.caseweights_, c.x_cellweights_, c.y_cellweights_):
            self.assertTrue(np.all((w >= 0) & (w <= 1)))

    def test_flags_planted_outliers(self):
        """Planted outlying rows and cells are downweighted or flagged."""
        c = self._fit(centre="l1median", scale="scaleTau2")
        clean = np.setdiff1d(np.arange(self.n), self.out_rows)
        self.assertLess(np.median(c.caseweights_[self.out_rows]),
                        np.median(c.caseweights_[clean]))
        hit = np.mean([c.x_cellweights_[i, j] < 1
                       or c.caseweights_[i] < 1 for i, j in self.out_cells])
        self.assertGreater(hit, 0.5)

    def test_sparse(self):
        c = self._fit(sparse=True, eta_x=0.3, eta_y=0.)
        self.assertLessEqual(len(c.x_indret_), self.p)
        self.assertTrue(np.isfinite(c.predict(self.Xv)).all())

    def test_start_cellwise_false(self):
        c = self._fit(start_cellwise=False)
        self.assertTrue(np.isfinite(c.coef_).all())

    def test_centre_l1median_fast(self):
        c_fast = self._fit(centre="l1median_fast", scale="scaleTau2")
        c_slsqp = self._fit(centre="l1median", scale="scaleTau2")
        np.testing.assert_allclose(c_fast.coef_, c_slsqp.coef_,
                                   rtol=1e-5, atol=1e-8)

    def test_impute_training_data(self):
        c = self._fit()
        Xi, Yi = c.impute(self.Xt, self.Yt)
        self.assertEqual(Xi.shape, self.Xt.shape)
        self.assertEqual(Yi.shape, self.Yt.shape)
        self.assertTrue(np.isfinite(Xi).all() and np.isfinite(Yi).all())
        # Only flagged cells change.
        unchanged = ~c.x_cellwise_outliers_
        np.testing.assert_allclose(Xi[unchanged], self.Xt[unchanged])

    def test_dataframe_input(self):
        cols = [f"x{j}" for j in range(self.p)]
        c = crtb(n_components_x=3, n_components_y=2, verbose=False).fit(
            ps.DataFrame(self.Xt, columns=cols),
            ps.DataFrame(self.Yt, columns=["CO", "NOX"]))
        self.assertTrue(np.isfinite(c.coef_).all())


if __name__ == "__main__":
    unittest.main()
