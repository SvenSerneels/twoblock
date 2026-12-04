# twoblock

`twoblock` is a scikit-learn compatible Python package for simultaneous
dimension reduction of a predictor block **X** and a multivariate response
block **Y**, together with robust, cellwise robust and tree-based extensions.

| Estimator | What it does |
|---|---|
| {class}`~twoblock.twoblock.twoblock` | Dense and sparse twoblock dimension reduction, with covariance, coskewness or combined objectives |
| {func}`~twoblock.twoblock.coskew_hopm` | Standalone rank-1 coskewness decomposition by a matrix-free higher-order power method |
| {class}`~twoblock.rtb.rtb` | Robust twoblock: iterative M-estimation reweighting against outlying rows |
| {class}`~twoblock.crtb.crtb` | Cellwise robust twoblock: per-cell weighting of contaminated cells |
| {class}`~twoblock.tbtree.tbtree` | Twoblock clustering tree: an interpretable regression tree with a local twoblock model in every node and leaf |
| {class}`~twoblock.spadimo.spadimo` | Sparse directions of maximal outlyingness: which variables make an observation outlying |
| {class}`~twoblock.crm.crm` | Cellwise robust M-regression for a univariate response |

```bash
pip install twoblock
```

```python
from twoblock import twoblock, tbtree

tb = twoblock(n_components_x=5, n_components_y=2, scale="std").fit(X, Y)

tree = tbtree.from_preset("prediction", n_components_x=5,
                          n_components_y=2).fit(X, Y)
```

```{toctree}
:maxdepth: 1
:caption: Getting started

installation
```

```{toctree}
:maxdepth: 1
:caption: User guide

guide/twoblock
guide/rtb
guide/crtb
guide/tbtree
guide/spadimo
guide/crm
guide/plots
```

```{toctree}
:maxdepth: 1
:caption: Examples

examples
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
references
changelog
license
```
