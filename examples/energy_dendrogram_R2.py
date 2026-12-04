"""Figure 4 (R2): dendrogram of the combined-split, covariance-leaf tbtree
on the energy-efficiency 80/20 hold-out of Table 2 (reviewer typo row p25/26).
"""
import os
import numpy as np
import pandas as ps
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from twoblock import tbtree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
# Output folder: $TWOBLOCK_OUT if set, else examples/output.
OUT = os.environ.get("TWOBLOCK_OUT", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output"))
os.makedirs(OUT, exist_ok=True)

df = ps.read_csv(f"{DATA}/energy_efficiency.csv")
x_cols = ['relative_compactness', 'surface_area', 'wall_area', 'roof_area',
          'overall_height', 'orientation', 'glazing_area',
          'glazing_area_distribution']
y_cols = ['heating_load', 'cooling_load']
X, Y = df[x_cols], df[y_cols]
rng = np.random.default_rng(0)
idx = rng.permutation(len(X))
n_train = int(0.8 * len(X))
tr, te = idx[:n_train], idx[n_train:]
Xt, Yt = X.iloc[tr].reset_index(drop=True), Y.iloc[tr].reset_index(drop=True)
Xv, Yv = X.iloc[te].reset_index(drop=True), Y.iloc[te].reset_index(drop=True)

tree = tbtree(base="twoblock", n_components_x=5, n_components_y=2,
              max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
              cv=5, cv_tol=0.01, objective_gamma=0.5, verbose=False,
              split_objective="cov+coskew", leaf_objective="cov").fit(Xt, Yt)
r2 = r2_score(Yv, tree.predict(np.asarray(Xv)), multioutput="uniform_average")
print(f"mean test R2 = {r2:.3f}, leaves = {tree.n_leaves_}, "
      f"depth = {tree.depth_}")

mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.bottom": False})
leaves, pos = [], {}


def layout(node):
    if node.is_leaf_:
        pos[id(node)] = (len(leaves), 0.0)
        leaves.append(node)
        return
    layout(node.left_)
    layout(node.right_)
    xl, xr = pos[id(node.left_)][0], pos[id(node.right_)][0]
    pos[id(node)] = (0.5 * (xl + xr), float(node.merge_height_))


layout(tree.tree_)
fig, ax = plt.subplots(figsize=(10, 5.6))


def draw(node):
    if node.is_leaf_:
        return
    x, y = pos[id(node)]
    for ch in (node.left_, node.right_):
        xc, yc = pos[id(ch)]
        ax.plot([xc, xc], [yc, y], color="#333333", lw=1.4)
        draw(ch)
    xl, xr = pos[id(node.left_)][0], pos[id(node.right_)][0]
    ax.plot([xl, xr], [y, y], color="#333333", lw=1.4)


draw(tree.tree_)
cols = plt.cm.tab20(np.linspace(0, 1, 20))
for i, lf in enumerate(leaves):
    c = cols[(2 * i) % 20] if i < 10 else cols[(2 * (i - 10) + 1) % 20]
    ax.scatter([i], [0], s=60, color=c, edgecolor="black", zorder=3)
    ax.text(i, -0.045, f"L{i + 1}\n(n={len(lf.members_)})", ha="center",
            va="top", color=c, fontsize=10)
ax.set_xticks([])
ax.set_xlim(-0.6, len(leaves) - 0.4)
ax.set_ylabel("split cost")
ax.set_title("UCI energy efficiency: tbtree, cov+coskew split, covariance "
             f"leaves ($\\tau_{{\\rm cv}}=0.01$, {tree.n_leaves_} leaves, "
             f"depth {tree.depth_})", fontsize=11.5)
plt.tight_layout()
fig.savefig(f"{OUT}/fig2_energy_dendrogram_R2.pdf")
print("figure written")
