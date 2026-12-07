# rtb: robust twoblock

{class}`~twoblock.rtb.rtb` makes twoblock resistant to outlying rows by
iteratively reweighted M-estimation: rows with large distances in the
X- and Y-score spaces are downweighted by a Hampel, Huber or Fair weight
function, and the twoblock model is refitted until the weights settle
[Serneels 2026a].

```python
from twoblock import rtb

# Dense robust twoblock (Hampel weighting, robust centring/scaling)
r = rtb(n_components_x=5, n_components_y=2,
        centre="l1median", scale="mad",
        fun="Hampel", probp1=0.95, probp2=0.975, probp3=0.999)
r.fit(X_train, Y_train)
Y_pred = r.predict(X_test)

# Sparse robust twoblock
r_sparse = rtb(n_components_x=5, n_components_y=2,
               sparse=True, eta_x=0.5, eta_y=0,
               centre="l1median", scale="mad")
r_sparse.fit(X_train, Y_train)

# Case weights: outliers receive low weights
print(r_sparse.caseweights_)
```

`caseweights_` is the product of the X-side and Y-side weights,
`x_caseweights_` and `y_caseweights_`.

## Centring

`centre` accepts `'mean'`, `'median'` (default), `'l1median'`,
`'l1median_fast'` and `'kstepLTS'`. `'l1median'` and `'l1median_fast'`
compute the same spatial median. `'l1median'` uses a general-purpose
optimizer, which can be slow on wide blocks such as spectra;
`'l1median_fast'` uses the modified Weiszfeld iteration of Vardi and Zhang
(2000) and gives the same fit much faster.

## Tuning

`rtb` is a scikit-learn estimator, so its parameters can be tuned with
`GridSearchCV`:

```python
from sklearn.model_selection import GridSearchCV

gcv = GridSearchCV(rtb(verbose=False),
                   {"n_components_x": range(1, 10),
                    "n_components_y": [1, 2],
                    "probp1": [0.75, 0.95]},
                   scoring="r2", cv=5)
gcv.fit(X_train, Y_train)
```
