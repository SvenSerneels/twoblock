# spadimo: which variables make an observation outlying

{class}`~twoblock.spadimo.spadimo` (SPArse DIrections of Maximal Outlyingness)
takes case weights from a robust estimator and finds the sparse set of
variables that make a given observation outlying [Debruyne et al. 2019].

```python
import numpy as np
from twoblock import rtb, spadimo

r = rtb(n_components_x=5, n_components_y=2,
        centre="l1median", scale="mad").fit(X, Y)
outliers = np.where(r.caseweights_ < 0.5)[0]

sp = spadimo(scale="Qn", stop_early=True)
sp.fit(X, r.caseweights_, obs=outliers[0])

print(sp.outlvars_)                 # flagged variables
print(sp.outlyingness_before_, sp.outlyingness_after_)
sp.summary()
```

With a DataFrame, `sp.get_outlying_variables(names=True)` returns the
variable names.

Key parameters: `scale` (`'Qn'`, `'mad'`, `'scaleTau2'`), `etas` (sparsity
sequence), `stop_early` (stop at the first eta at which the observation is
no longer outlying) and `csq_critv` (chi-squared quantile of the
outlyingness threshold, default 0.975).
