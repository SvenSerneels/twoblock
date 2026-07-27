# -*- coding: utf-8 -*-
"""
Plotly builders for twoblock-family estimators.

Array-first API: each function accepts plain numpy arrays extracted from a
fitted estimator (e.g. ``est.x_expvar_``, ``est.x_scores_``) and returns a
``plotly.graph_objects.Figure``. Keeping the plots decoupled from estimator
internals makes them reusable by sklearn's ``PLSRegression`` as well as by
the paper-figure notebook scripts.

Install with ``pip install twoblock[plots]``.
"""

import numpy as np
import plotly.graph_objects as go


_DEFAULT_HEIGHT = 420


def _as_1d(a):
    a = np.asarray(a)
    return a.ravel()


def _as_2d(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    return a


def _feature_labels(feature_names, p, prefix="X"):
    if feature_names is None:
        return [f"{prefix}{i}" for i in range(p)]
    return [str(n) for n in feature_names]


def _response_labels(response_names, q, prefix="Y"):
    if response_names is None:
        return [f"{prefix}{i}" for i in range(q)]
    return [str(n) for n in response_names]


def scree(expvar, title=None, block="x"):
    """Bar plot of explained variance per component.

    Parameters
    ----------
    expvar : array-like, shape (k,)
        Explained variance per component (e.g. ``est.x_expvar_``).
    title : str, optional
    block : {"x", "y"}
        Only used to label the default title.
    """
    expvar = _as_1d(expvar)
    comps = [f"comp {i + 1}" for i in range(len(expvar))]
    fig = go.Figure(go.Bar(x=comps, y=expvar, marker_color="steelblue"))
    fig.update_layout(
        title=title or f"Scree ({block.upper()} block)",
        xaxis_title="component",
        yaxis_title="explained variance",
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def score_scatter(scores, comp_x=0, comp_y=1, case_weights=None,
                  labels=None, title=None):
    """2D scatter of latent scores, optionally colored by case weights.

    Parameters
    ----------
    scores : array-like, shape (n, k)
    comp_x, comp_y : int
        Component indices (0-based).
    case_weights : array-like of shape (n,), optional
        Values in [0, 1]; weights near 0 signal outliers. Colored via a
        red-to-steelblue scale when provided.
    labels : array-like of shape (n,), optional
        Per-observation hover text.
    """
    scores = np.asarray(scores)
    x = scores[:, comp_x]
    y = scores[:, comp_y]

    marker = dict(size=8, line=dict(width=0.5, color="white"))
    if case_weights is not None:
        w = _as_1d(case_weights)
        marker.update(
            color=w,
            colorscale="RdBu",
            cmin=0.0,
            cmax=1.0,
            showscale=True,
            colorbar=dict(title="case weight"),
        )
    else:
        marker["color"] = "steelblue"

    hover = labels if labels is not None else np.arange(len(x))
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers", marker=marker,
        text=[str(h) for h in hover],
        hovertemplate="%{text}<br>t%{xaxis.title.text}=%{x:.3f}"
                      "<br>t%{yaxis.title.text}=%{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=title or f"Scores t{comp_x + 1} vs t{comp_y + 1}",
        xaxis_title=f"t{comp_x + 1}",
        yaxis_title=f"t{comp_y + 1}",
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def loadings_bar(loadings, component=0, feature_names=None, title=None):
    """Horizontal bar chart of loadings for one component.

    Parameters
    ----------
    loadings : array-like, shape (p, k)
    component : int
        Which component column to plot.
    feature_names : sequence of str, optional
    """
    loadings = _as_2d(loadings)
    v = loadings[:, component]
    names = _feature_labels(feature_names, len(v), prefix="X")

    order = np.argsort(np.abs(v))
    v_sorted = v[order]
    names_sorted = [names[i] for i in order]

    fig = go.Figure(go.Bar(
        x=v_sorted, y=names_sorted, orientation="h",
        marker_color=["crimson" if val < 0 else "steelblue" for val in v_sorted],
    ))
    fig.update_layout(
        title=title or f"Loadings (component {component + 1})",
        xaxis_title="loading",
        yaxis_title="variable",
        height=max(_DEFAULT_HEIGHT, 18 * len(v) + 80),
        template="simple_white",
    )
    return fig


def coefficients_bar(coef, feature_names=None, response_names=None, title=None):
    """Horizontal bar chart of regression coefficients.

    Accepts 1D ``(p,)`` (univariate response, e.g. ``crm``) or 2D ``(p, q)``
    (multivariate response, twoblock convention). sklearn's
    ``PLSRegression.coef_`` has shape ``(q, p)`` — transpose before passing.
    """
    coef = _as_2d(coef)
    p, q = coef.shape
    fnames = _feature_labels(feature_names, p, prefix="X")
    rnames = _response_labels(response_names, q, prefix="Y")

    fig = go.Figure()
    for j in range(q):
        fig.add_trace(go.Bar(
            x=coef[:, j], y=fnames, orientation="h", name=rnames[j],
        ))
    fig.update_layout(
        barmode="group",
        title=title or "Regression coefficients",
        xaxis_title="coefficient",
        yaxis_title="variable",
        height=max(_DEFAULT_HEIGHT, 18 * p + 80),
        template="simple_white",
        showlegend=q > 1,
    )
    return fig


def y_pred_vs_obs(y_true, y_pred, response_names=None, title=None):
    """Predicted vs observed scatter per response, with the y=x reference line."""
    y_true = _as_2d(y_true)
    y_pred = _as_2d(y_pred)
    q = y_true.shape[1]
    rnames = _response_labels(response_names, q, prefix="Y")

    fig = go.Figure()
    for j in range(q):
        fig.add_trace(go.Scatter(
            x=y_true[:, j], y=y_pred[:, j], mode="markers",
            name=rnames[j], marker=dict(size=7, opacity=0.7),
        ))
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="y = x",
        line=dict(color="grey", dash="dash"), showlegend=False,
    ))
    fig.update_layout(
        title=title or "Predicted vs observed",
        xaxis_title="observed",
        yaxis_title="predicted",
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def caseweight_hist(case_weights, title=None):
    """Histogram of case weights. Values near 0 signal row-wise outliers."""
    w = _as_1d(case_weights)
    fig = go.Figure(go.Histogram(x=w, nbinsx=30, marker_color="steelblue"))
    fig.update_layout(
        title=title or "Case-weight distribution",
        xaxis_title="case weight",
        yaxis_title="count",
        xaxis=dict(range=[0, 1.02]),
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def cellweight_heatmap(cellweights, feature_names=None, sample_labels=None,
                       title=None):
    """Heatmap of cellwise weights. Cells near 0 are flagged cellwise outliers.

    Parameters
    ----------
    cellweights : array-like, shape (n, p)
    """
    W = np.asarray(cellweights)
    n, p = W.shape
    cols = _feature_labels(feature_names, p, prefix="X")
    rows = (list(map(str, sample_labels)) if sample_labels is not None
            else [str(i) for i in range(n)])

    fig = go.Figure(go.Heatmap(
        z=W, x=cols, y=rows,
        colorscale="RdBu", zmin=0.0, zmax=1.0,
        colorbar=dict(title="cell weight"),
    ))
    fig.update_layout(
        title=title or "Cellwise weights",
        xaxis_title="variable",
        yaxis_title="observation",
        height=max(_DEFAULT_HEIGHT, min(900, 16 * n + 100)),
        template="simple_white",
    )
    return fig


def spadimo_contributions(contributions, feature_names=None,
                          flagged_indices=None, title=None):
    """Horizontal bar of per-variable contributions to an observation's outlyingness.

    ``flagged_indices`` (from ``spadimo.outlvars_``) are drawn in crimson;
    non-flagged variables in steelblue.
    """
    c = _as_1d(contributions)
    names = _feature_labels(feature_names, len(c), prefix="X")

    flagged = set(int(i) for i in flagged_indices) if flagged_indices is not None else set()
    colors = ["crimson" if i in flagged else "steelblue" for i in range(len(c))]

    order = np.argsort(c)
    c_sorted = c[order]
    names_sorted = [names[i] for i in order]
    colors_sorted = [colors[i] for i in order]

    fig = go.Figure(go.Bar(
        x=c_sorted, y=names_sorted, orientation="h",
        marker_color=colors_sorted,
    ))
    fig.update_layout(
        title=title or "SPADIMO: per-variable contributions",
        xaxis_title="contribution",
        yaxis_title="variable",
        height=max(_DEFAULT_HEIGHT, 18 * len(c) + 80),
        template="simple_white",
    )
    return fig


# ---------------------------------------------------------------------------
# tbtree visualisations
# ---------------------------------------------------------------------------

def _tbtree_layout(tree):
    """Assign x-coordinates for a SIMCA-style dendrogram.

    Leaves get unit-spaced x-positions in left-to-right order; internal nodes
    sit at the midpoint of their two children. y-coordinates are
    ``merge_height_`` for internal nodes and 0 for leaves.
    """
    pos = {}                                    # id(node) -> (x, y)

    def _walk(node, leaf_counter):
        if node.is_leaf_:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            pos[id(node)] = (x, 0.0)
            return x
        xl = _walk(node.left_, leaf_counter)
        xr = _walk(node.right_, leaf_counter)
        x = 0.5 * (xl + xr)
        pos[id(node)] = (x, float(node.merge_height_))
        return x

    _walk(tree.tree_, [0])
    return pos


def tbtree_dendrogram(tree, title=None):
    """Dendrogram of a fitted ``tbtree``.

    Internal nodes draw at ``y = merge_height_`` (which equals the split
    cost); leaves at ``y = 0``. Hover text shows training-set membership.

    Parameters
    ----------
    tree : fitted ``tbtree`` instance.
    title : str, optional.
    """
    pos = _tbtree_layout(tree)

    line_x, line_y = [], []
    leaf_x, leaf_y, leaf_text = [], [], []
    node_x, node_y, node_text = [], [], []

    def _walk(node):
        x, y = pos[id(node)]
        if node.is_leaf_:
            leaf_x.append(x)
            leaf_y.append(y)
            leaf_text.append(
                f"leaf {node.leaf_id_}<br>n_train = {len(node.members_)}"
            )
            return
        xl, yl = pos[id(node.left_)]
        xr, yr = pos[id(node.right_)]
        # left vertical
        line_x.extend([xl, xl, None])
        line_y.extend([yl, y,  None])
        # horizontal connector
        line_x.extend([xl, xr, None])
        line_y.extend([y,  y,  None])
        # right vertical
        line_x.extend([xr, xr, None])
        line_y.extend([yr, y,  None])
        node_x.append(x)
        node_y.append(y)
        node_text.append(
            f"depth = {node.depth_}<br>"
            f"n = {len(node.members_)}<br>"
            f"cost = {node.cost_:.4f}<br>"
            f"t1 cut = {node.t1_threshold_:.4f}"
        )
        _walk(node.left_)
        _walk(node.right_)

    _walk(tree.tree_)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines",
        line=dict(color="steelblue", width=2),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=leaf_x, y=leaf_y, mode="markers+text",
        marker=dict(color="steelblue", size=10),
        text=[f"L{i}" for i in range(len(leaf_x))],
        textposition="bottom center",
        hovertext=leaf_text, hoverinfo="text",
        name="leaf",
    ))
    if node_x:
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers",
            marker=dict(color="crimson", size=8, symbol="square"),
            hovertext=node_text, hoverinfo="text",
            name="split",
        ))

    fig.update_layout(
        title=title or "tbtree dendrogram",
        xaxis=dict(title="leaves (left-to-right)", showticklabels=False),
        yaxis_title="merge height (split cost)",
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def tbtree_score_scatter(tree, X=None, comp_x=0, comp_y=1, title=None):
    """Root-model latent-score scatter coloured by leaf assignment.

    Useful for inspecting how the tree partitions the score space (paper
    Figs. 5 / 7). When ``X`` is omitted, plots the training rows.

    Parameters
    ----------
    tree : fitted ``tbtree`` instance.
    X : optional array-like of shape (n_new, p). Rows are routed by
        ``tree.apply(X)`` and projected onto the *root* model's scores.
    comp_x, comp_y : int. Component indices on the root model.
    """
    root = tree.tree_.model_
    if root is None or not hasattr(root, "x_weights_"):
        raise ValueError("Root model is unavailable; cannot plot score scatter.")

    if X is None:
        Xn = tree._X_train
        leaf_ids = np.empty(Xn.shape[0], dtype=np.int64)
        for leaf in tree.leaves_:
            leaf_ids[leaf.members_] = leaf.leaf_id_
    else:
        Xn = np.asarray(X)
        leaf_ids = tree.apply(Xn)

    if hasattr(root, "transform"):
        T = np.asarray(root.transform(Xn))
    else:
        from ._preproc_utilities import scale_data
        T = np.asarray(scale_data(Xn, root.x_loc_, root.x_sca_)) @ \
            np.asarray(root.x_weights_)

    one_dim = T.shape[1] == 1
    if T.shape[1] <= max(comp_x, comp_y) and not one_dim:
        raise ValueError(
            f"Root model has only {T.shape[1]} components; "
            f"cannot plot comp_x={comp_x}, comp_y={comp_y}."
        )

    fig = go.Figure()
    palette = [
        "steelblue", "crimson", "seagreen", "darkorange", "purple",
        "teal", "goldenrod", "slategray", "deeppink", "olive",
        "navy", "tomato", "darkgreen", "saddlebrown", "darkmagenta",
    ]
    rng = np.random.default_rng(0)
    for lid in range(tree.n_leaves_):
        sel = leaf_ids == lid
        if not sel.any():
            continue
        n_train = len(tree.leaves_[lid].members_)
        if one_dim:
            xv = T[sel, 0]
            yv = lid + 0.15 * rng.standard_normal(int(sel.sum()))
        else:
            xv = T[sel, comp_x]
            yv = T[sel, comp_y]
        fig.add_trace(go.Scatter(
            x=xv, y=yv, mode="markers",
            marker=dict(color=palette[lid % len(palette)], size=8, opacity=0.8),
            name=f"L{lid} (n_train={n_train})",
        ))

    fig.update_layout(
        title=title or "Root-model scores coloured by leaf",
        xaxis_title=f"t{comp_x + 1}",
        yaxis_title=("leaf id (jittered)" if one_dim
                     else f"t{comp_y + 1}"),
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig


def tbtree_leaf_pred_vs_obs(tree, X, Y, response_idx=0, response_names=None,
                            title=None):
    """Per-leaf observed-vs-predicted scatter for one Y column.

    One trace per leaf, all plotted together against a shared y=x reference
    line. Reproduces the spirit of paper Figs. 6/7 in a single panel.

    Parameters
    ----------
    tree : fitted ``tbtree`` instance.
    X, Y : array-like; held-out (or training) rows to evaluate the leaves on.
    response_idx : int, default 0. Which Y column to plot.
    response_names : list of str, optional.
    """
    Xn = np.asarray(X)
    Yn = _as_2d(np.asarray(Y))
    if response_idx >= Yn.shape[1]:
        raise ValueError(
            f"response_idx={response_idx} out of range for Y with "
            f"{Yn.shape[1]} columns."
        )
    yp = np.asarray(tree.predict(Xn))
    leaf_ids = tree.apply(Xn)

    rname = _response_labels(response_names, Yn.shape[1])[response_idx]

    fig = go.Figure()
    palette = [
        "steelblue", "crimson", "seagreen", "darkorange", "purple",
        "teal", "goldenrod", "slategray", "deeppink", "olive",
        "navy", "tomato", "darkgreen", "saddlebrown", "darkmagenta",
    ]
    for lid in range(tree.n_leaves_):
        sel = leaf_ids == lid
        if not sel.any():
            continue
        fig.add_trace(go.Scatter(
            x=Yn[sel, response_idx], y=yp[sel, response_idx], mode="markers",
            marker=dict(color=palette[lid % len(palette)], size=8, opacity=0.8),
            name=f"L{lid} (n={int(sel.sum())})",
        ))

    lo = float(min(Yn[:, response_idx].min(), yp[:, response_idx].min()))
    hi = float(max(Yn[:, response_idx].max(), yp[:, response_idx].max()))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines",
        line=dict(color="grey", dash="dash"),
        showlegend=False, hoverinfo="skip",
    ))

    fig.update_layout(
        title=title or f"Per-leaf predicted vs observed: {rname}",
        xaxis_title=f"observed {rname}",
        yaxis_title=f"predicted {rname}",
        height=_DEFAULT_HEIGHT,
        template="simple_white",
    )
    return fig
