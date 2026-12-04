# crtb: cellwise robust twoblock

{class}`~twoblock.crtb.crtb` extends {class}`~twoblock.rtb.rtb` with weights for
individual cells. In each reweighting iteration, SPADIMO identifies which
variables make a flagged row outlying; those cells are downweighted while
the rest of the row keeps contributing through its case weight
[Serneels 2026b].

```python
from twoblock import crtb
import numpy as np

# Default: fast column-wise MAD pre-filter for starting values
c = crtb(n_components_x=5, n_components_y=2,
         centre="l1median", scale="scaleTau2",
         start_cellwise="prefilter")
c.fit(X_train, Y_train)
Y_pred = c.predict(X_test)

# DDC-based cellwise starting values (requires robpy)
c_ddc = crtb(n_components_x=5, n_components_y=2,
             centre="l1median", scale="scaleTau2",
             start_cellwise="DDC", crit_cellwise=0.99)

# Row- and cell-level diagnostics
print(c.caseweights_)
print(np.sum(c.x_cellwise_outliers_), np.sum(c.y_cellwise_outliers_))

# Sparse CRTB: variable selection plus cellwise robustness
c_sparse = crtb(n_components_x=5, n_components_y=2,
                sparse=True, eta_x=0.5, eta_y=0,
                centre="l1median", scale="scaleTau2").fit(X_train, Y_train)

# Replace outlying cells by their model reconstruction
X_imputed, Y_imputed = c.impute(X_train, Y_train)
```

Key parameters, in addition to those inherited from `rtb`:

- `start_cellwise`: cellwise starting values, `'prefilter'` (default),
  `'DDC'` or `False`.
- `crit_cellwise`: chi-squared quantile used to flag cells and rows for
  SPADIMO (default 0.99).
- `spadieta`: sparsity sequence passed to SPADIMO.

Key attributes, in addition to those of `rtb`:

- `x_cellwise_outliers_`, `y_cellwise_outliers_`: boolean cell-outlier maps.
- `x_cellweights_`, `y_cellweights_`: cell weights (0 = flagged, 1 = clean).
- `ddc_x_outliers_`, `ddc_y_outliers_`: DDC outlier maps when
  `start_cellwise='DDC'`.
