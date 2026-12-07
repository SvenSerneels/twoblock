# Changelog

## 1.1.0

Release accompanying the second revision of the tbtree paper.

### Added

- `twoblock(standardize=True)` and `coskew_hopm(..., standardize=True)`:
  score-standardized (scale-invariant) coskewness objectives, solved on
  regularized-whitened blocks. Also available in `tbtree`.
- `tbtree.from_preset()` with the configurations used in the tbtree paper:
  `'regime_discovery'`, `'regime_discovery_kmeans'` and `'prediction'`.
- `centre='l1median_fast'`: the spatial median by the modified Weiszfeld
  algorithm (Vardi & Zhang, 2000). Same estimator as `'l1median'`, much
  faster on wide blocks. Available in `twoblock`, `rtb`, `crtb` and
  `VersatileScaler`.
- Documentation site (Sphinx, <https://svenserneels.github.io/twoblock>), with user guides for every estimator and a
  tbtree guide that maps the paper's results to the scripts in `examples/`.
- Scripts reproducing the tbtree paper: `impurity_options_study.py`,
  `energy_dendrogram_R2.py`, `slump_counts_R2.py`. All paper scripts now
  use repository-relative paths.
- Tests for `crtb`, and regression tests that check `twoblock`, `rtb` and
  `crtb` against the outputs and constructor signatures of release 1.0.0.

### Changed

- `tbtree` docstring: the k-means split is described exactly (threshold
  placement, routing, rejection rule), and the claim that the slope
  criterion improves regime recovery is removed.
- The fixed constants of the tbtree split criteria are named module
  constants. Their values are unchanged.

### Unchanged

- `rtb` and `crtb` give the same results as in 1.0.0, and all 1.0.0
  constructor arguments keep their position and default. New arguments
  are appended after them.
- `tbtree` constructor defaults are unchanged.

### Python support

- Tested on Python 3.9 to 3.15.
- This is the last release that supports Python 3.9, which has reached
  end of life. The next release requires Python 3.10 or later.

## 1.0.0

- `tbtree`, the coskewness objectives and `coskew_hopm`; relicensed under
  the Prosperity Public License 3.0.0.
