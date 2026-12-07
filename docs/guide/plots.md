# plots: diagnostic figures

`twoblock.plots` provides `plotly` builders that take plain arrays (for
example `est.x_scores_`, `est.coef_`, `est.caseweights_`) and return a
`plotly.graph_objects.Figure`. Because they work on arrays, they also work
with scikit-learn's `PLSRegression`. Three builders take a fitted `tbtree`
directly: `tbtree_dendrogram`, `tbtree_score_scatter` and
`tbtree_leaf_pred_vs_obs`.

```bash
pip install "twoblock[plots]"
```

```python
from twoblock import crtb
from twoblock.plots import (score_scatter, loadings_bar, coefficients_bar,
                            y_pred_vs_obs, caseweight_hist,
                            cellweight_heatmap)

c = crtb(n_components_x=3, n_components_y=1).fit(X, Y)

score_scatter(c.x_scores_, comp_x=0, comp_y=1,
              case_weights=c.caseweights_).show()
loadings_bar(c.x_loadings_, component=0, feature_names=X.columns).show()
coefficients_bar(c.coef_, feature_names=X.columns).show()
y_pred_vs_obs(Y, c.predict(X)).show()
caseweight_hist(c.caseweights_).show()
cellweight_heatmap(c.x_cellweights_, feature_names=X.columns).show()
```

See the {doc}`tbtree guide <tbtree>` for the tree-aware builders.
