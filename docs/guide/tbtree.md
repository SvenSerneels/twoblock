# tbtree: twoblock clustering trees

{class}`~twoblock.tbtree.tbtree` is a shallow, deterministic regression tree for a
multivariate response. Every node fits a local twoblock model on its rows,
and every leaf carries a local multivariate linear model that can be read
like any twoblock fit. The tree is designed to recover piecewise linear
regimes, while remaining competitive as a predictor [Serneels 2026c].

```python
from twoblock import tbtree

tree = tbtree.from_preset("prediction", n_components_x=5,
                          n_components_y=2).fit(X, Y)
Y_pred = tree.predict(X_new)

tree.n_leaves_     # number of leaves
tree.depth_        # depth (the root is depth 0)
tree.leaves_       # leaf nodes, each with its local twoblock model in .model_
tree.apply(X)      # leaf index of each row
```

## How a tree is grown

At each node the tree:

1. fits a twoblock model on the node's rows (the *split model*);
2. sorts the rows by their first X-score $t_1$ and chooses a cut on $t_1$
   that minimizes the cost function below;
3. optionally checks the split with the cross-validation gate;
4. sends the rows left or right of the threshold to two children, and
   repeats until `max_depth`, `n_min` or the gate stops it.

New rows are routed by the same rule: project onto the node's split
direction and compare $t_1$ with the stored threshold. Routing therefore
needs X only.

The cost of a cut with children of sizes $N_1$ and $N_2$ is

$$
\text{cost} = B\left(\frac{N_1-N_2}{N}\right)^2
 + (1-B)\left[A\,\frac{V_{y,1}+V_{y,2}}{V_y}
 + (1-A)\,\frac{V_{t,1}+V_{t,2}}{V_t}\right],
$$

a balance penalty, a response-homogeneity term and a $t_1$-homogeneity
term, with $A = B = 0.3$ by default. This is the criterion of the PLS-trees
of Eriksson, Trygg and Wold (2009) with twoblock in place of PLS.

## Split and leaf objectives

The objective of the node models sets the direction $t_1$ along which the
tree cuts:

- `'cov'` (default): the covariance objective of twoblock.
- `'coskew'`: the coskewness objective. Under a two-regime mean-shift model
  with a common within-regime covariance, its population maximizer points
  along the mean shift between the regimes, even when that direction
  carries little covariance.
- `'cov+coskew'`: the combination (1 − γ)·cov + γ·coskew. The coskewness of
  the maximizer is nondecreasing and its covariance nonincreasing in γ; in
  the examples of the paper, performance was approximately flat over a wide
  range of γ, and γ = 0.5 was used.

By default (`split_objective=None`, `leaf_objective=None`) every node uses
`objective` for both splitting and prediction. Setting `split_objective`
and `leaf_objective` separately decouples them, for example a combined
split with covariance leaf models:

```python
tree = tbtree(n_components_x=5, n_components_y=2, scale="std",
              split_objective="cov+coskew", split_objective_gamma=0.5,
              leaf_objective="cov")
```

`standardize=True` uses the scale-invariant coskewness criterion described
in the {doc}`twoblock guide <twoblock>`; it applies to all node models.
Coskewness is scale dependent, so use `scale='std'` or `standardize=True`
with the coskewness objectives.

## Cut search and impurity options

`search` sets how the cut is found:

- `'exhaustive'` (default): every admissible cut on the sorted $t_1$.
- `'polynomial'`: a faster heuristic search.
- `'kmeans'`: two-cluster k-means in a standardized two-dimensional score
  plane (`kmeans_plane`, default `'t1_u1'`), with `n_init=10` and seed 0.
  The threshold on $t_1$ is the midpoint of the two cluster means, moved to
  the nearest midpoint between adjacent order statistics. The children,
  the routing of new rows and `apply` all use this threshold, not the
  cluster labels. The split is rejected (the node becomes a leaf) when the
  two cluster means differ by less than 0.05 node standard deviations of
  $t_1$, or when a child would have fewer than `n_min` rows.

`impurity` sets the response term of the cost (for the exhaustive and
polynomial searches):

| `impurity` | Response term |
|---|---|
| `'variance'` (default) | Within-child variance of Y, summed over responses (Eriksson's criterion) |
| `'variance_u'` | Within-child variance of the first `n_u_components` Y-scores of the node model |
| `'slope'` | Within-child residual sum of squares of Y regressed on the node's X-scores, optionally with a coefficient-divergence reward of weight `gamma` (default 0). A fixed ridge of 1e-8 is added for numerical stability only. |
| `'kurtosis_u'` | Within-child kurtosis of the first Y-score, rewarded rather than penalized. The motivation is heuristic: regime-pure children tend to have peaked, unimodal score distributions. |

The fixed constants (the ridge, the k-means settings and the 0.05
rejection threshold) are not tuning parameters; they are defined at the
top of `tbtree.py`. Supplementary Section S1 of the paper compares the
options on the two simulation scenarios and the energy-efficiency data. No
option dominates. The default gives the highest or near-highest $R^2$ in
the simulations. The k-means split gives the best regime recovery (ARI) and
the smallest trees, at some cost in $R^2$.

## The cross-validation gate

With `cv` set, each candidate split is accepted only if the
cross-validated error of the two children, weighted by their sizes, is
lower than that of the parent by at least `cv_tol` relative to the
parent's error. The same
cross-validation selects per-node component counts and sparsity from
`n_components_x_grid`, `n_components_y_grid`, `eta_x_grid` and
`eta_y_grid` when they are given.

The split itself, its direction and its threshold, is chosen once from all
rows of the node before the gate is consulted; only the node models are
refitted within the folds. The child score is therefore out-of-sample with
respect to the models but not with respect to the partition, and it is
optimistic. Read the gate as a parsimony screen that removes splits whose
benefit is negligible even under this favorable accounting, not as an
unbiased estimate of the gain from splitting.

## Presets

{meth}`tbtree.from_preset <twoblock.tbtree.tbtree.from_preset>` builds the
configurations used in the paper. The constructor defaults are unchanged
from earlier releases; presets are the recommended starting point.

| Preset | Configuration | Used in the paper for |
|---|---|---|
| `'regime_discovery'` | covariance objective, `'variance'` impurity, exhaustive search, `max_depth=4`, `n_min=15`, `scale='std'` | the simulations of Section 6 |
| `'regime_discovery_kmeans'` | as above with `search='kmeans'` in the (t1, u1) plane | the k-means split of Section 6 and Supplementary Table S1 |
| `'prediction'` | `'cov+coskew'` split with γ = 0.5, `'cov'` leaves, `cv=5`, `cv_tol=0.01`, `A=B=0.3`, `max_depth=4`, `n_min=40`, `scale='std'` | the combined-split tree of Table 2 and Figure 4 |

Component counts are data dependent and are always passed by the user.
Any other argument can be overridden too, for instance `n_min` for data
sets much smaller or larger than those of the paper:

```python
tree = tbtree.from_preset("regime_discovery", n_components_x=2,
                          n_components_y=2, n_min=30)
tree.get_params()   # the full configuration
```

## Reading a fitted tree

Each node in `tree.leaves_` (and in the tree rooted at `tree.tree_`)
holds its rows (`members_`), its model (`model_`, a fitted twoblock
estimator with `coef_`, `x_weights_`, `x_loadings_` and so on), the split
direction and threshold of internal nodes (`split_dir_`, `t1_threshold_`)
and, with the gate active, the selected parameters (`cv_overrides_`).

The tree-aware plot builders need `pip install "twoblock[plots]"`:

```python
from twoblock.plots import (tbtree_dendrogram, tbtree_score_scatter,
                            tbtree_leaf_pred_vs_obs)

tbtree_dendrogram(tree).show()
tbtree_score_scatter(tree, X).show()
tbtree_leaf_pred_vs_obs(tree, X, Y, response_idx=0).show()
```

## Reproducing the paper

The scripts in `examples/` regenerate the results of the paper. Data are
read from `data/`; outputs are written to `examples/output/`, or to the
folder named by the environment variable `TWOBLOCK_OUT`.

| Script | Result |
|---|---|
| `sim6_20seeds.py` | Section 6 simulations (20 seeds), Table 1 and Figure 3 |
| `energy_repeated_splits.py` | Table 2: 20 repeated 80/20 splits of the energy-efficiency data |
| `energy_dendrogram_R2.py` | Figure 4: the combined-split tree on the Table 2 hold-out split |
| `gt_rolling_origin.py` | Gas-turbine rolling-origin evaluation (Table 3) |
| `coskew_planted_figure.py` | The planted-skew figure |
| `simulation_pi_n_study.py` | Mixture proportion and sample size (Supplementary Section S3) |
| `gamma_sweep_study.py` | Sensitivity to γ (Supplementary Section S4) |
| `cvtol_sweep_study.py` | Sensitivity to the gate threshold `cv_tol` |
| `compare_standardize_benchmarks.py` | Raw versus standardized coskewness on the three examples |
| `impurity_options_study.py` | Comparison of split options (Supplementary Tables S1 and S2) |
| `slump_counts_R2.py` | Parameter counts for the concrete-slump comparison (Supplementary Section S7) |

The notebooks `simulation_tbtree.ipynb`,
`energy_efficiency_example_tbtree.ipynb` and
`gas_turbine_example_tbtree.ipynb` walk through the three examples; see
{doc}`../examples`.
