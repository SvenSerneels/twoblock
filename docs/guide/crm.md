# crm: cellwise robust M-regression

{class}`~twoblock.crm.crm` fits a regression of a univariate response that is
robust against vertical outliers, leverage points and individual
contaminated cells. It returns a map of cellwise outliers and an imputed
data set [Filzmoser et al. 2020].

```python
import numpy as np
from twoblock import crm

model = crm(center="median", scale="Qn", fun="Hampel").fit(X, y)
y_pred = model.predict(X_new)

print(np.sum(model.cellwise_outliers_))
print(model.get_casewise_outliers())
X_imputed = model.X_imputed_
print(model.get_cellwise_outliers(row=0))
model.summary()

# Cellwise robust starting values via DDC (requires robpy)
model_ddc = crm(start_cellwise=True, center="median", scale="Qn").fit(X, y)
```

Key parameters: `start_cellwise`, `center` (`'median'`, `'mean'`,
`'l1median'`), `scale` (`'Qn'`, `'mad'`, `'scaleTau2'`), `regtype` (initial
regression, `'MM'` or `'LTS'`), `fun` (`'Hampel'`, `'Huber'`, `'Fair'`),
`crit_cellwise` (default 0.99), `maxiter` and `tolerance`.
