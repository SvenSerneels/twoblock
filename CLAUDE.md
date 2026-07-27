# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`twoblock` is a scikit-learn compatible Python library implementing simultaneous two-block dimension reduction for multivariate X and Y data blocks. It provides:
- Dense twoblock (Cook, Forzani & Liu, 2023)
- Sparse twoblock with soft-thresholding variable selection (Serneels, 2025)
- Robust twoblock (`rtb`) with iterative M-estimation reweighting (Serneels, 2025)
- Cellwise robust twoblock (`crtb`) with per-cell outlier weighting (Serneels, 2026)
- Twoblock clustering tree (`tbtree`) — a top-down regression tree fitting a local twoblock model at each node/leaf, with a coskewness-based twoblock decomposition via a matrix-free higher-order power method exported as `coskew_hopm` (Serneels, 2026)
- SPADIMO (`spadimo`) for identifying outlier-contributing variables
- CRM (`crm`) for cellwise robust M-regression (Filzmoser et al., 2020)
- Optional GPU acceleration via CuPy

## Build & Install

```bash
pip install -e .                    # editable install
pip install -r requirements.txt     # install dependencies (numpy, scipy, scikit-learn, pandas)
pip install -e ".[gpu]"             # with optional CuPy GPU support
```

## Running Tests

Tests use pytest and require the `data/` directory with CSV files. Run from project root:

```bash
python -m pytest                              # all tests (includes GPU if available)
python -m pytest -m "not gpu"                 # skip GPU tests (used in CI)
python -m pytest src/twoblock/test_twoblock.py  # specific test file
python -m pytest src/twoblock/test_twoblock.py::TestTwoblock::test_fit  # single test
```

## Linting

```bash
flake8 . --select=E9,F63,F7,F82 --show-source    # syntax errors only (CI gate)
flake8 . --max-complexity=10 --max-line-length=127  # full lint
```

## Architecture

- **`src/twoblock/`** - single-package layout under `src/`
  - `twoblock.py` - main `twoblock` class (extends sklearn's `BaseEstimator`, `TransformerMixin`, `RegressorMixin`, `MultiOutputMixin`). Implements `fit(X, Y)` and `predict(Xn)`. The fit method runs two sequential deflation loops (one for X components, one for Y components) with optional sparsity via soft-thresholding controlled by `eta_x`/`eta_y`. `objective` selects the direction criterion: `'cov'` (SVD of the cross-covariance), `'coskew'`, or `'cov+coskew'` — the last two solved by a matrix-free higher-order power method (HOPM), exposed standalone as the module-level `coskew_hopm(X, Y, gamma, ...)`.
  - `rtb.py` - robust twoblock class with iterative M-estimation reweighting; supports Hampel, Fair, and Huber downweighting functions
  - `crtb.py` - cellwise robust twoblock class extending `rtb` with per-cell outlier weighting via SPADIMO
  - `tbtree.py` - `tbtree` clustering-tree class (top-down recursive induction, fitting a local twoblock model per node/leaf) plus the private `_TBNode` dataclass and module-level cut-search helpers `_search_cut_exhaustive`, `_search_cut_polynomial`, `_search_cut_kmeans`. `split_objective`/`leaf_objective` decouple the growth/routing objective from the leaf prediction models. `_cv_select_params` runs per-node CV; `_fit_node` holds the pruning gate.
  - `plots.py` - Plotly diagnostic builders (array-first: `scree`, `score_scatter`, `loadings_bar`, `coefficients_bar`, `y_pred_vs_obs`, `caseweight_hist`, `cellweight_heatmap`, `spadimo_contributions`) plus the tbtree-aware `tbtree_dendrogram`, `tbtree_score_scatter`, `tbtree_leaf_pred_vs_obs`
  - `spadimo.py` - SPADIMO (SPArse DIrections of Maximal Outlyingness) class for identifying which variables contribute to an observation being an outlier; supports multiple robust scale estimators (Qn, MAD, scaleTau2) and GPU acceleration
  - `crm.py` - CRM (Cellwise Robust M-regression) class for regression robust to cellwise outliers; uses IRLS with SPADIMO for cellwise outlier detection, supports MM and LTS initial estimates
  - `prepro.py` - `VersatileScaler` class for flexible centering/scaling (mean/median/l1median, std/mad/scaleTau2)
  - `utils.py` - input validation helpers (`_check_input`, `_predict_check_input`) and M-estimation weighting functions (Fair, Huber, Hampel)
  - `_preproc_utilities.py` - robust centering/scaling functions (mean, median, l1median, MAD, Qn, scaleTau2, kstepLTS, `scale_data`)
  - `_gpu_utils.py` - CuPy/NumPy array module abstraction for GPU acceleration
  - `__init__.py` - exports `twoblock`, `coskew_hopm`, `rtb`, `crtb`, `tbtree`, `spadimo`, and `crm`; defines `__version__` and `__license__`

## Key Conventions

- pandas is imported as `ps` (not the usual `pd`) throughout the codebase
- Class names `twoblock`, `rtb`, `crtb`, and `tbtree` are lowercase (matching module names)
- Fitted attributes use trailing underscore convention (sklearn style): `coef_`, `x_weights_`, etc.
- CI runs on Python 3.9, 3.10, 3.11, 3.12; main branch is `master`
- License is the Prosperity Public License 3.0.0 (noncommercial, source-available; not OSI-approved). `__version__` is bumped by the `python-publish.yml` GitHub workflow on dispatch, not by hand.
