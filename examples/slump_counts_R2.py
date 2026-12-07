"""Concrete slump (Supplement S7): tbtree vs RF / MLP / CART with explicit
parameter counts under the main paper's Table 2 convention (reviewer R2 row
S11). Split: the original 78 rows train, the 25 later rows test.
"""
import os
import numpy as np
import pandas as ps
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from twoblock import tbtree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
df = ps.read_csv(os.path.join(DATA, "slump_test.data"))
X = df.iloc[:, 1:8].to_numpy(float)
Y = df.iloc[:, 8:11].to_numpy(float)
Xt, Yt, Xv, Yv = X[:78], Y[:78], X[78:], Y[78:]
p, q = X.shape[1], Y.shape[1]

for ncx in (3, 2):
    tree = tbtree(base="twoblock", n_components_x=ncx, n_components_y=2,
                  max_depth=4, n_min=10, scale="std", cv=5, cv_tol=0.01,
                  verbose=False).fit(Xt, Yt)
    print("tbtree ncx", ncx, "leaves", tree.n_leaves_, "depth", tree.depth_,
          "R2", round(r2_score(Yv, tree.predict(Xv)), 3),
          "params", tree.n_leaves_ * (p + 1) * q)
rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(Xt, Yt)
print("RF R2", round(r2_score(Yv, rf.predict(Xv)), 3), "params",
      sum(t.tree_.n_leaves for t in rf.estimators_) * q)
sc = StandardScaler().fit(Xt)
for hl in ((64, 32, 16), (32, 16, 8)):
    m = MLPRegressor(hidden_layer_sizes=hl, max_iter=5000, random_state=0).fit(
        sc.transform(Xt), Yt)
    print("MLP", hl, "R2", round(r2_score(Yv, m.predict(sc.transform(Xv))), 3),
          "params", sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))
c = DecisionTreeRegressor(random_state=0).fit(Xt, Yt)
print("CART R2", round(r2_score(Yv, c.predict(Xv)), 3), "leaves",
      c.tree_.n_leaves, "depth", c.get_depth())
