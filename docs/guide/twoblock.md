# twoblock and coskew_hopm

{class}`~twoblock.twoblock.twoblock` reduces X and Y simultaneously: it extracts
`n_components_x` X-weights and `n_components_y` Y-weights by two deflation
loops and regresses Y on the X-scores [Cook, Forzani & Liu 2023]. The sparse
variant soft-thresholds the weights, so that only part of the variables
enter each component [Serneels 2025].

```python
from twoblock import twoblock
from sklearn.model_selection import GridSearchCV

# Dense twoblock
tb = twoblock(n_components_x=5, n_components_y=2, scale="std")
tb.fit(X_train, Y_train)
Y_pred = tb.predict(X_test)

# Sparse twoblock (variable selection via soft-thresholding)
tb_sparse = twoblock(n_components_x=5, n_components_y=2,
                     sparse=True, eta_x=0.7, eta_y=0, scale="std")
tb_sparse.fit(X_train, Y_train)

# Cross-validation with scikit-learn
gcv = GridSearchCV(twoblock(),
                   {"n_components_x": range(1, 10),
                    "n_components_y": range(1, 3),
                    "scale": ["std", "None"]},
                   scoring="r2", cv=5)
gcv.fit(X_train, Y_train)
```

## Objectives

`objective` selects the criterion that defines each pair of weights:

- `'cov'` (default): the covariance of the scores, cov(Xw, Yv). This is the
  published twoblock method, computed by the SVD of the cross-covariance.
- `'coskew'`: the coskewness of the scores, E[(Xw)² (Yv)] for the X block
  and E[(Xw)(Yv)²] for the Y block. It picks up directions along which the
  data form skewed or multimodal groups, which covariance cannot see.
- `'cov+coskew'`: the combination (1 − γ)·cov + γ·coskew, with `gamma`.

The coskewness criteria are solved by a matrix-free higher-order power
method that never forms the third-order comoment tensor. The ascent is only
locally convergent, so it is run from `n_hopm_starts` deterministic starting
points and the best result is kept.

Coskewness is scale dependent. Either autoscale (`scale='std'`) or set
`standardize=True`, which maximizes the scale-invariant criterion
E[t²u] / (Var(t) √Var(u)). Under a two-regime mean-shift model with a
common within-regime covariance, the standardized criterion recovers the
Fisher discriminant direction Σ⁻¹δ instead of the mean shift δ. It needs
enough rows to estimate the whitening, and is less robust when regimes have
different covariance structures, so it is not the default.

## Standalone decomposition

{func}`~twoblock.twoblock.coskew_hopm` returns the rank-1 coskewness weights
without fitting a regression:

```python
from twoblock import coskew_hopm

# maximizes (1-gamma)*E[t*u] + gamma*E[t^2*u] over unit-norm weights
w, v, f = coskew_hopm(X, Y, gamma=1.0, scale="std")
# gamma=0 reduces to the covariance objective (the SVD of X'Y/n)
```

## Centring and scaling

`centre` accepts `'mean'` (default), `'median'`, `'l1median'` and
`'l1median_fast'`; `scale` accepts `'std'`, `'mad'`, `'scaleTau2'` and
`'None'` (default). See {class}`~twoblock.prepro.VersatileScaler`.
