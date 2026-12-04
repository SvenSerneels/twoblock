# -*- coding: utf-8 -*-
"""
TBTREE: top-down hierarchical clustering tree built on `twoblock`.

Analogue of PLS-Trees (Eriksson, Trygg & Wold, J. Chemometrics 23:569-580,
2009; doi:10.1002/cem.1254) where every node fits a `twoblock` (or `rtb` /
`crtb`) model on the node's (X, Y) subset and splits the cluster along the
sorted first X-score `t1` at the cut that minimises a weighted combination of
Y-variance, t-variance and a balance penalty.

Author: Sven Serneels, Snow Stallion AI
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as ps
from sklearn.base import BaseEstimator, MultiOutputMixin, RegressorMixin
from sklearn.utils.metaestimators import _BaseComposition

from ._preproc_utilities import scale_data
from .crtb import crtb
from .rtb import rtb
from .twoblock import twoblock
from .utils import _check_input, _predict_check_input

_BASE_REGISTRY = {"twoblock": twoblock, "rtb": rtb, "crtb": crtb}

# Fixed constants of the split criteria (not tuning parameters; stated in
# the tbtree paper, Section 5.2 and Supplementary Section S1).
# Ridge added to the child cross-product matrices of impurity='slope', for
# numerical stability only.
_SLOPE_RIDGE = 1e-8
# search='kmeans': k-means restarts and seed, and the minimum separation of
# the two cluster means along t1, in node standard deviations of t1, below
# which the split is rejected and the node becomes a leaf.
_KMEANS_N_INIT = 10
_KMEANS_RANDOM_STATE = 0
_KMEANS_T1_SEPARATION_EPS = 0.05

# Configurations used in the tbtree paper, exposed through
# tbtree.from_preset(). Component counts are data dependent and are not
# part of a preset; pass n_components_x / n_components_y as overrides.
PRESETS = {
    # Section 6 simulations: covariance objective, Eriksson variance
    # impurity, exhaustive cut search.
    "regime_discovery": dict(
        base="twoblock", max_depth=4, n_min=15, scale="std",
        objective="cov", search="exhaustive", impurity="variance",
        verbose=False,
    ),
    # As above with the k-means split in the (t1, u1) plane: highest
    # regime recovery (ARI) and smallest trees in Supplementary Table S1.
    "regime_discovery_kmeans": dict(
        base="twoblock", max_depth=4, n_min=15, scale="std",
        objective="cov", search="kmeans", kmeans_plane="t1_u1",
        verbose=False,
    ),
    # Table 2 (energy efficiency) combined-split tree: cov+coskew split
    # with gamma = 0.5, covariance leaf models, CV gate at tau_cv = 0.01.
    "prediction": dict(
        base="twoblock", max_depth=4, n_min=40, A=0.3, B=0.3, scale="std",
        split_objective="cov+coskew", split_objective_gamma=0.5,
        leaf_objective="cov", cv=5, cv_tol=0.01, verbose=False,
    ),
}


@dataclass
class _TBNode:
    """One node of a fitted tbtree.

    `cost_` and `merge_height_` are NaN at leaves and at the root before any
    split is committed. `merge_height_` equals `cost_` and is exposed as the
    canonical y-coordinate for a future dendrogram helper.
    """

    depth_: int
    members_: np.ndarray
    model_: Optional[object]
    cost_: float = np.nan
    merge_height_: float = np.nan
    t1_threshold_: float = np.nan
    split_dir_: Optional[np.ndarray] = None
    cv_overrides_: dict = field(default_factory=dict)
    cv_score_: float = np.nan
    left_: Optional["_TBNode"] = None
    right_: Optional["_TBNode"] = None
    is_leaf_: bool = True
    leaf_id_: int = -1


# ---------------------------------------------------------------------------
# Cut-search helpers (module-level, no `self`)
# ---------------------------------------------------------------------------

def _cut_arrays(t1, Y, A, B, n_min):
    """Return (sorted_t, sorted_Y, cost_arr, valid_mask).

    `cost_arr[k]` is the cost of putting the first k sorted observations in
    the left child (k = 1 .. N-1). `valid_mask[k]` is True for admissible cuts
    (respects `n_min`, no tie at the boundary).
    """
    order = np.argsort(t1, kind="mergesort")
    ts = t1[order]
    Ys = Y[order]
    N = len(ts)

    SY = Ys.cumsum(axis=0)
    SY2 = (Ys ** 2).cumsum(axis=0)
    ST = ts.cumsum()
    ST2 = (ts ** 2).cumsum()

    k = np.arange(1, N)
    n1 = k.astype("float64")
    n2 = (N - k).astype("float64")

    mu_y_left = SY[:-1] / n1[:, None]
    mu_y_right = (SY[-1] - SY[:-1]) / n2[:, None]
    var_y_left = np.maximum(SY2[:-1] / n1[:, None] - mu_y_left ** 2, 0.0).sum(axis=1)
    var_y_right = np.maximum(
        (SY2[-1] - SY2[:-1]) / n2[:, None] - mu_y_right ** 2, 0.0
    ).sum(axis=1)

    mu_t_left = ST[:-1] / n1
    mu_t_right = (ST[-1] - ST[:-1]) / n2
    var_t_left = np.maximum(ST2[:-1] / n1 - mu_t_left ** 2, 0.0)
    var_t_right = np.maximum((ST2[-1] - ST2[:-1]) / n2 - mu_t_right ** 2, 0.0)

    V_y = float(np.maximum(SY2[-1] / N - (SY[-1] / N) ** 2, 0.0).sum())
    V_t = float(max(ST2[-1] / N - (ST[-1] / N) ** 2, 0.0))

    bal = ((n1 - n2) ** 2) / ((n1 + n2) ** 2)
    y_term = (var_y_left + var_y_right) / V_y if V_y > 0 else np.zeros_like(bal)
    t_term = (var_t_left + var_t_right) / V_t if V_t > 0 else np.zeros_like(bal)
    cost = B * bal + (1 - B) * (A * y_term + (1 - A) * t_term)

    valid = (k >= n_min) & (k <= N - n_min) & (ts[:-1] != ts[1:])
    return ts, Ys, cost, valid


def _cut_arrays_slope(t1, T_full, Y, A, B, n_min, gamma=0.5,
                      ridge=_SLOPE_RIDGE):
    """Slope-aware cost arrays.

    Replaces the Eriksson Y-variance term with a regression-based slope term
    computed in the parent's score space ``T_full`` (shape ``(N, A_comps)``).
    For every candidate cut ``k``,

        slope_term = (RSS_L + RSS_R) / RSS_root
                     - gamma * ||beta_L - beta_R||_F^2 / ||beta_root||_F^2

    where each ``beta`` is the OLS regression of ``Y`` on ``T_full`` within the
    corresponding child (cheap closed-form via a small ridge). The balance and
    t1-cluster terms are kept identical to ``_cut_arrays`` so ``A`` and ``B``
    retain their meaning.

    Computed in O(N * A_comps^2 * q) via cumulative sufficient stats.
    """
    order = np.argsort(t1, kind="mergesort")
    ts = t1[order]
    Ts = np.asarray(T_full, dtype="float64")[order]
    Ys = np.asarray(Y, dtype="float64")[order]
    N, A_dim = Ts.shape
    q = Ys.shape[1]

    # Per-row outer products → cumulative sums (k = 0 .. N).
    cum_tt = np.zeros((N + 1, A_dim, A_dim))
    cum_tt[1:] = np.cumsum(np.einsum("ij,ik->ijk", Ts, Ts), axis=0)
    cum_ty = np.zeros((N + 1, A_dim, q))
    cum_ty[1:] = np.cumsum(np.einsum("ij,ik->ijk", Ts, Ys), axis=0)
    cum_yy = np.zeros(N + 1)
    cum_yy[1:] = np.cumsum(np.einsum("ij,ij->i", Ys, Ys), axis=0)

    total_tt = cum_tt[-1]
    total_ty = cum_ty[-1]
    total_yy = cum_yy[-1]

    eye_A = np.eye(A_dim)
    try:
        beta_root = np.linalg.solve(total_tt + ridge * eye_A, total_ty)
    except np.linalg.LinAlgError:
        # fall back to the variance criterion if the parent T'T is singular
        return _cut_arrays(t1, Y, A, B, n_min)
    rss_root = float(max(total_yy - np.trace(beta_root.T @ total_ty), 1e-12))
    coef_norm_root = float(max((beta_root ** 2).sum(), 1e-12))

    k_arr = np.arange(1, N)
    n1 = k_arr.astype("float64")
    n2 = (N - k_arr).astype("float64")
    bal = ((n1 - n2) ** 2) / ((n1 + n2) ** 2)

    # t1-cluster term (same definition as in the variance criterion)
    ST = ts.cumsum()
    ST2 = (ts ** 2).cumsum()
    mu_t_left = ST[:-1] / n1
    mu_t_right = (ST[-1] - ST[:-1]) / n2
    var_t_left = np.maximum(ST2[:-1] / n1 - mu_t_left ** 2, 0.0)
    var_t_right = np.maximum((ST2[-1] - ST2[:-1]) / n2 - mu_t_right ** 2, 0.0)
    V_t = float(max(ST2[-1] / N - (ST[-1] / N) ** 2, 0.0))
    t_term = (var_t_left + var_t_right) / V_t if V_t > 0 else np.zeros_like(bal)

    valid = (k_arr >= n_min) & (k_arr <= N - n_min) & (ts[:-1] != ts[1:])
    cost = np.full(N - 1, np.inf)
    if not valid.any():
        return ts, Ys, cost, valid

    idx = np.where(valid)[0]
    tt_L = cum_tt[1:N][idx]
    ty_L = cum_ty[1:N][idx]
    yy_L = cum_yy[1:N][idx]
    tt_R = total_tt[None, :, :] - tt_L
    ty_R = total_ty[None, :, :] - ty_L
    yy_R = total_yy - yy_L

    eye_batch = np.broadcast_to(eye_A, tt_L.shape)
    beta_L = np.linalg.solve(tt_L + ridge * eye_batch, ty_L)
    beta_R = np.linalg.solve(tt_R + ridge * eye_batch, ty_R)

    rss_L = np.maximum(yy_L - np.einsum("kij,kij->k", beta_L, ty_L), 0.0)
    rss_R = np.maximum(yy_R - np.einsum("kij,kij->k", beta_R, ty_R), 0.0)

    # Sample-size weight w_k = N_L N_R / N^2 in [0, 1/4]. Down-weights extreme
    # cuts so noisy small-child OLS estimates can't dominate the divergence
    # term. With this weight the principled (Chow) divergence reduces to pure
    # residual minimisation exactly; the unweighted variant rewarded noisy
    # splits, so this heuristic sits between the two.
    n_left = n1[idx]
    n_right = n2[idx]
    w_k = (n_left * n_right) / float(N * N)

    res_term = (rss_L + rss_R) / rss_root
    div_term = w_k * ((beta_L - beta_R) ** 2).sum(axis=(1, 2)) / coef_norm_root
    y_term = res_term - gamma * div_term

    cost[idx] = (
        B * bal[idx] + (1 - B) * (A * y_term + (1 - A) * t_term[idx])
    )
    return ts, Ys, cost, valid


def _cut_arrays_kurtosis(t1, U_used, A, B, n_min):
    """Cost arrays using **kurtosis** of ``U_used`` in each child.

    Symmetric to ``_cut_arrays`` but replaces the Y-variance term with a
    *negative* size-weighted within-child kurtosis. Minimising cost therefore
    *maximises* the per-child kurtosis summed across the ``K`` columns of
    ``U_used`` — the signal expected when a parent's bimodal latent
    distribution is split into two regime-pure unimodal children.

    Computed in O(N · K) via cumulative sums of u, u², u³, u⁴ (and
    standard algebraic identities for the second and fourth central
    moments). The t1-cluster and balance terms keep their existing
    definitions so ``A`` and ``B`` retain meaning — but note that the
    kurtosis term is not bounded in [0, 1] the way Eriksson's normalised
    variance term is, so the effective scale of ``A`` differs (typically
    much lower kurtosis-A is needed for the same blend).
    """
    order = np.argsort(t1, kind="mergesort")
    ts = t1[order]
    Us = np.asarray(U_used, dtype="float64")[order]
    N, K = Us.shape

    S1 = Us.cumsum(axis=0)
    S2 = (Us ** 2).cumsum(axis=0)
    S3 = (Us ** 3).cumsum(axis=0)
    S4 = (Us ** 4).cumsum(axis=0)
    TS1, TS2, TS3, TS4 = S1[-1], S2[-1], S3[-1], S4[-1]

    k = np.arange(1, N)
    n1 = k.astype("float64")
    n2 = (N - k).astype("float64")

    def _central_moments(s1, s2, s3, s4, n):
        m1 = s1 / n[:, None]
        var = np.maximum(s2 / n[:, None] - m1 ** 2, 1e-12)
        # Fourth central moment from raw moments: m4 = E[X⁴] − 4·μ·E[X³]
        # + 6·μ²·E[X²] − 3·μ⁴.
        cm4 = (s4 / n[:, None]
               - 4 * m1 * s3 / n[:, None]
               + 6 * m1 ** 2 * s2 / n[:, None]
               - 3 * m1 ** 4)
        return var, np.maximum(cm4, 0.0)

    var_L, cm4_L = _central_moments(S1[:-1], S2[:-1], S3[:-1], S4[:-1], n1)
    var_R, cm4_R = _central_moments(
        TS1 - S1[:-1], TS2 - S2[:-1], TS3 - S3[:-1], TS4 - S4[:-1], n2,
    )
    kurt_L = (cm4_L / var_L ** 2).sum(axis=1)
    kurt_R = (cm4_R / var_R ** 2).sum(axis=1)

    # t1-cluster term — identical to ``_cut_arrays``.
    ST = ts.cumsum()
    ST2 = (ts ** 2).cumsum()
    mu_t_L = ST[:-1] / n1
    mu_t_R = (ST[-1] - ST[:-1]) / n2
    var_t_L = np.maximum(ST2[:-1] / n1 - mu_t_L ** 2, 0.0)
    var_t_R = np.maximum((ST2[-1] - ST2[:-1]) / n2 - mu_t_R ** 2, 0.0)
    V_t = float(max(ST2[-1] / N - (ST[-1] / N) ** 2, 0.0))
    t_term = (var_t_L + var_t_R) / V_t if V_t > 0 else np.zeros_like(n1)

    # Size-weighted negative kurtosis: lower cost ⇒ higher within-child
    # kurtosis ⇒ more peaked children.
    kurt_term = -(n1 * kurt_L + n2 * kurt_R) / N

    bal = ((n1 - n2) ** 2) / ((n1 + n2) ** 2)
    cost = B * bal + (1 - B) * (A * kurt_term + (1 - A) * t_term)

    valid = (k >= n_min) & (k <= N - n_min) & (ts[:-1] != ts[1:])
    return ts, Us, cost, valid


def _build_cost_arrays(t1, Y, A, B, n_min, *,
                       impurity="variance", T_full=None, U_used=None, gamma=0.5):
    """Dispatcher across the four impurity criteria.

    - ``variance``  : Eriksson Y-variance (raw Y block).
    - ``variance_u``: Y-latent variance (substitute ``U_used`` for Y).
      Algebraically equivalent to ``variance`` when ``n_u_components == q``
      (orthonormal Q rotation preserves trace); a genuine reduction when
      ``q > n_components_y``.
    - ``slope``     : within-child OLS residuals on the parent's T_full,
      with optional ``gamma`` coefficient-divergence reward.
    - ``kurtosis_u``: per-column kurtosis of ``U_used`` (sign-flipped so
      minimising cost = maximising within-child kurtosis = peaked, unimodal
      children — the "separation between regimes" signal).
    """
    if impurity == "slope" and T_full is not None:
        return _cut_arrays_slope(t1, T_full, Y, A, B, n_min, gamma=gamma)
    if impurity == "kurtosis_u" and U_used is not None:
        return _cut_arrays_kurtosis(t1, U_used, A, B, n_min)
    if impurity == "variance_u" and U_used is not None:
        return _cut_arrays(t1, U_used, A, B, n_min)
    return _cut_arrays(t1, Y, A, B, n_min)


def _search_cut_exhaustive(t1, Y, A, B, n_min, *,
                           impurity="variance", T_full=None, U_used=None,
                           gamma=0.5):
    """Exhaustive single-pass scan over admissible cuts."""
    N = len(t1)
    if N < 2 * n_min:
        return None, None, np.inf

    ts, _Ys, cost, valid = _build_cost_arrays(
        t1, Y, A, B, n_min,
        impurity=impurity, T_full=T_full, U_used=U_used, gamma=gamma,
    )
    masked = np.where(valid, cost, np.inf)
    if not np.isfinite(masked).any():
        return None, None, np.inf

    idx = int(np.argmin(masked))
    best_k = idx + 1                                   # cost array is k-1 indexed
    threshold = 0.5 * (ts[best_k - 1] + ts[best_k])
    return best_k, float(threshold), float(cost[idx])


def _search_cut_polynomial(t1, Y, A, B, n_min, max_iter=12, eps=1e-12, *,
                           impurity="variance", T_full=None, U_used=None,
                           gamma=0.5):
    """Piecewise-quadratic search (paper Sec. 3.1) for the cost minimum.

    Heuristic — guarded by a +-3 local sweep and explicit boundary evaluation.
    Falls back to bisection when the local quadratic is degenerate.
    """
    N = len(t1)
    if N < 2 * n_min:
        return None, None, np.inf

    ts, _Ys, cost_arr, valid = _build_cost_arrays(
        t1, Y, A, B, n_min,
        impurity=impurity, T_full=T_full, U_used=U_used, gamma=gamma,
    )

    def cost_at(k):                                    # k = size of left child
        if k < 1 or k > N - 1 or not valid[k - 1]:
            return np.inf
        return float(cost_arr[k - 1])

    cache: dict = {}

    def cost_cached(k):
        if k not in cache:
            cache[k] = cost_at(k)
        return cache[k]

    k_lo, k_hi = n_min, N - n_min
    if k_lo >= k_hi:
        return None, None, np.inf

    # Step 1-2: seed triple
    triple = sorted({k_lo, (k_lo + k_hi) // 2, k_hi})
    if len(triple) < 3:
        # data so small that the seed points collide; fall back to exhaustive
        return _search_cut_exhaustive(
            t1, Y, A, B, n_min,
            impurity=impurity, T_full=T_full, U_used=U_used, gamma=gamma,
        )

    prev_kstar = -10 ** 9
    for _ in range(max_iter):
        ks = np.array(triple, dtype="float64")
        cs = np.array([cost_cached(int(k)) for k in ks])
        finite = np.isfinite(cs)
        if finite.sum() < 3:
            break
        a, b, c = np.polyfit(ks, cs, 2)
        if abs(a) < eps:
            kstar = int(round(0.5 * (triple[0] + triple[-1])))    # bisection
        else:
            kstar = int(round(-b / (2 * a)))
        kstar = max(k_lo + 1, min(k_hi - 1, kstar))
        cost_cached(kstar)
        if abs(kstar - prev_kstar) <= 1:
            break
        prev_kstar = kstar
        # Replace highest-cost member of the triple with kstar
        candidates = sorted(set(triple) | {kstar})
        candidates_costs = [(k, cost_cached(k)) for k in candidates]
        candidates_costs.sort(key=lambda kc: kc[1])
        triple = sorted({kc[0] for kc in candidates_costs[:3]})
        if len(triple) < 3:
            break

    # Step 7: +/- 3 local sweep
    for k in range(max(k_lo, prev_kstar - 3), min(k_hi, prev_kstar + 3) + 1):
        cost_cached(k)
    # Step 8: explicit boundary cuts
    cost_cached(k_lo)
    cost_cached(k_hi)
    # If polynomial heuristic gave nothing finite (rare under slope impurity
    # with sharp non-quadratic landscapes), fall back to exhaustive.
    if not any(np.isfinite(c) for c in cache.values()):
        return _search_cut_exhaustive(
            t1, Y, A, B, n_min,
            impurity=impurity, T_full=T_full, U_used=U_used, gamma=gamma,
        )

    finite_items = [(k, c) for k, c in cache.items() if np.isfinite(c)]
    if not finite_items:
        return None, None, np.inf
    finite_items.sort(key=lambda kc: kc[1])
    best_k, best_c = finite_items[0]
    threshold = 0.5 * (ts[best_k - 1] + ts[best_k])
    return int(best_k), float(threshold), float(best_c)


def _search_cut_kmeans(
    plane_a, plane_b, Y, A, B, n_min,
    random_state=_KMEANS_RANDOM_STATE,
    t1_separation_eps=_KMEANS_T1_SEPARATION_EPS, *,
    t1_route=None,
    impurity="variance", T_full=None, U_used=None, gamma=0.5,
):
    """k-means (k=2) split in a 2-D score plane, with t1-axis routing.

    Standardises ``(plane_a, plane_b)``, runs KMeans(2), then projects the
    cluster centroids onto the ``t1_route`` axis (the X-side score axis used
    for prediction-time routing) to produce a 1-D threshold. The cost is read
    off the same Eq. 1 ``_cut_arrays`` computation as the other searches so
    dendrogram heights remain comparable.

    ``plane_a, plane_b`` are the two clustering axes. ``t1_route`` is the
    routing axis (defaults to ``plane_a`` for backward compatibility with the
    original ``(t1, u1)`` plane). The three combinations exposed at the
    ``tbtree`` level via ``kmeans_plane``:
      - ``t1_u1`` (default): plane=(t1,u1), route=t1
      - ``t1_t2``:           plane=(t1,t2), route=t1
      - ``u1_u2``:           plane=(u1,u2), route=t1

    Splits whose cluster centroids barely separate *along the routing axis*
    are rejected — they cannot be re-evaluated from X alone at predict time.
    """
    from sklearn.cluster import KMeans

    plane_a = np.asarray(plane_a, dtype="float64")
    plane_b = np.asarray(plane_b, dtype="float64")
    N = len(plane_a)
    if N < 2 * n_min:
        return None, None, np.inf
    if t1_route is None:
        t1_route = plane_a
    t1 = np.asarray(t1_route, dtype="float64")

    pts = np.column_stack([plane_a, plane_b])
    mu = pts.mean(axis=0)
    sd = pts.std(axis=0, ddof=1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    pts_std = (pts - mu) / sd

    km = KMeans(n_clusters=2, n_init=_KMEANS_N_INIT,
                random_state=random_state).fit(pts_std)
    labels = km.labels_
    mask0 = labels == 0
    mask1 = ~mask0
    if not mask0.any() or not mask1.any():
        return None, None, np.inf

    # Project cluster assignments onto the routing axis (per-cluster t1 mean
    # in original units). Reject when the routing-axis separation is below
    # ``t1_separation_eps`` of the routing-axis std — that split is
    # essentially orthogonal to t1 and unroutable from X.
    mean_t1_0 = float(t1[mask0].mean())
    mean_t1_1 = float(t1[mask1].mean())
    t1_sd = max(float(t1.std(ddof=1)), 1e-12)
    if abs(mean_t1_0 - mean_t1_1) / t1_sd < t1_separation_eps:
        return None, None, np.inf

    t1_thr_raw = 0.5 * (mean_t1_0 + mean_t1_1)

    ts, _Ys, cost_arr, valid = _build_cost_arrays(
        t1, Y, A, B, n_min,
        impurity=impurity, T_full=T_full, U_used=U_used, gamma=gamma,
    )
    k = int(np.searchsorted(ts, t1_thr_raw, side="right"))
    if k < n_min or k > N - n_min or not valid[k - 1]:
        return None, None, np.inf

    threshold = 0.5 * (ts[k - 1] + ts[k])
    return int(k), float(threshold), float(cost_arr[k - 1])


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class tbtree(
    _BaseComposition,
    BaseEstimator,
    RegressorMixin,
    MultiOutputMixin,
):
    """Top-down clustering tree built on `twoblock` (or `rtb`/`crtb`).

    Each internal node fits a base estimator on its (X, Y) subset and splits
    the observations along the sorted first X-score `t1` at the cut that
    minimises:

        cost(k) = B * (N1 - N2)^2 / (N1 + N2)^2
                + (1 - B) * [ A * (V_y1 + V_y2) / V_y
                            + (1 - A) * (V_t1 + V_t2) / V_t ]

    Parameters
    -----------
    base : str, one of {'twoblock', 'rtb', 'crtb'}, default 'twoblock'.
        Per-node estimator class. Default is the cheap `twoblock`.
    n_components_x, n_components_y : int.
        Forwarded to every per-node base estimator (same setting used for the
        split direction `t1` and for the leaf prediction model).
    max_depth : int, default 4.
        Maximum tree depth. The root is depth 0.
    n_min : int, default 5.
        Minimum number of observations in any child of a split.
    A, B : float in [0, 1].
        Trade-offs in the cut function. A = 0.3, B = 0.3 by default
        (paper-recommended balanced settings).
    search : {'exhaustive', 'polynomial', 'kmeans'}, default 'exhaustive'.
        Cut search strategy. ``'polynomial'`` is a heuristic speed-up.
        ``'kmeans'`` runs a 2-cluster k-means in a 2-D score plane (chosen
        by ``kmeans_plane``; standardized, ``n_init=10``, seed 0) and
        places a routable threshold on t1 at the midpoint of the two
        cluster means, moved to the nearest midpoint between adjacent
        order statistics. The children, the routing at prediction time and
        ``apply`` all use this threshold, not the cluster labels. The split
        is rejected (the node becomes a leaf) when the cluster means differ
        by less than 0.05 node standard deviations of t1
        (``_KMEANS_T1_SEPARATION_EPS``) or a child would hold fewer than
        ``n_min`` rows.
    kmeans_plane : {'t1_u1', 't1_t2', 'u1_u2'}, default 't1_u1'.
        Which 2-D score plane the ``search='kmeans'`` variant clusters in.
        Routing always uses the first X-score t1 (the only axis available at
        prediction time from X alone). ``'t1_u1'`` is the inner-relation
        plane originally documented for tbtree; ``'t1_t2'`` clusters in the
        first two X-side scores (requires ``n_components_x >= 2``);
        ``'u1_u2'`` clusters in the first two Y-side scores (requires
        ``n_components_y >= 2`` and multivariate Y).
    impurity : {'variance', 'variance_u', 'slope', 'kurtosis_u'}, default
        'variance'.
        ``'variance'`` is the Eriksson Y-variance criterion: the raw
        response block ``Y`` enters the impurity through its per-column
        variance summed across responses.
        ``'variance_u'`` replaces ``Var(Y)`` with
        ``Var(u_1) + ... + Var(u_K)``, where the u-scores are the parent
        fit's Y-side latents (columns of ``model.y_scores_``) and
        ``K = n_u_components``. When ``K == q`` (Y rank), this is
        algebraically equivalent to ``'variance'`` (orthonormal Q rotation
        preserves trace). When ``q > n_components_y``, it is a true
        dimension reduction of Y; ``K`` controls the reduction's rank.
        ``'kurtosis_u'`` is the same machinery but uses *kurtosis* of the
        u-columns instead of variance, with sign-flipped cost so that
        minimising drives *high* within-child kurtosis — i.e. peaked,
        unimodal children, the signature of regime-pure leaves on a
        bimodal-latent parent. This motivation is heuristic. It may help
        when the leaves are expected to be compositionally distinct groups
        (separation-driven) rather than smoothly-varying neighbourhoods of
        a continuous regime.
        ``'slope'`` replaces the Y-variance term with a regression-based
        slope criterion: at each candidate cut, fit OLS of ``Y`` on the
        parent's score matrix in each child, score by within-child residual
        sum-of-squares (and optionally a sample-size-weighted coefficient
        divergence reward, see ``gamma``). The child regressions carry a
        fixed ridge of ``1e-8`` (``_SLOPE_RIDGE``) for numerical stability
        only. In the simulations of the paper it did not improve regime
        recovery over ``'variance'`` (Supplementary Table S1).
    n_u_components : int, default 1.
        Number of Y-side latent components used by ``impurity='variance_u'``.
        Defaults to 1 (the leading canonical pair). Clamped to the number of
        ``y_scores_`` columns actually returned by the base fit. Ignored
        when ``impurity != 'variance_u'``.
    gamma : float, default 0.0.
        Weight of the coefficient-divergence reward in the slope criterion.
        The reward is sample-size weighted — ``(N_L * N_R / N^2) *
        ||beta_L - beta_R||_F^2 / ||beta_root||_F^2`` — so extreme cuts
        whose small children produce noisy OLS estimates do not dominate.
        ``gamma=0`` (the default) reduces ``impurity='slope'`` to pure
        residual-on-T minimisation, the form motivated by the Chow
        decomposition. Larger values are exposed for research use. Called
        kappa in the paper, to avoid a clash with the objective weight.
        Ignored unless ``impurity='slope'``.
    objective : {'cov', 'coskew', 'cov+coskew'}, default 'cov'.
        Criterion the per-node `twoblock` latent directions maximise
        (requires ``base='twoblock'``). ``'cov'`` is the published
        covariance objective. ``'coskew'`` maximises the coskewness of
        the scores, ``'cov+coskew'`` the convex combination weighted by
        ``objective_gamma``. Because a two-regime node is a *mixture*
        — and mixtures are non-normal — third-moment directions can
        separate regimes along ``t1`` that covariance directions blur.
        Coskewness is scale dependent: use ``scale='std'``.
    objective_gamma : float in [0, 1], default 0.5.
        Coskewness weight for ``objective='cov+coskew'``; forwarded to
        the base estimator's ``gamma`` (renamed here because tbtree's
        own ``gamma`` is the slope-divergence weight).
    split_objective : {None, 'cov', 'coskew', 'cov+coskew'}, default None.
        Objective used to grow (and, at prediction time, route) the tree.
        When None it inherits ``objective`` (back-compatible). Set it to
        decouple the *split* criterion from the leaf models — e.g.
        ``split_objective='coskew'`` finds regime-separating cuts.
    split_objective_gamma : float or None, default None.
        Coskewness weight for a ``'cov+coskew'`` split objective; inherits
        ``objective_gamma`` when None.
    leaf_objective : {None, 'cov', 'coskew', 'cov+coskew'}, default None.
        Objective used for the *local leaf prediction models*. When None
        (the default) each leaf reuses the split-objective model it was grown
        with — the original coupled behaviour. When set, every leaf's model is
        refit under this objective *after* the tree is grown, while internal
        (routing) nodes keep the split objective. The intended combination is
        a coskewness/combined ``split_objective`` (regime-separating cuts)
        with ``leaf_objective='cov'`` (plain covariance twoblock leaves that
        minimise prediction error) — regime-aware routing without the
        coskewness prediction penalty. Requires ``base='twoblock'``. Leaf
        components/sparsity reuse each node's existing (CV-)selected settings.
    leaf_objective_gamma : float or None, default None.
        Coskewness weight for a ``'cov+coskew'`` leaf objective; inherits
        ``objective_gamma`` when None.
    n_hopm_starts : int, default 5.
        Multi-start count of the per-node HOPM for the coskewness-based
        objectives; 1 = cheapest single-start.
    centre, scale, sparse, eta_x, eta_y :
        Forwarded to every per-node base estimator.
    base_kwargs : dict or None.
        Extra constructor kwargs for `rtb` / `crtb` (e.g. {'fun': 'Hampel'}).
        Keys that collide with parameters tbtree already passes are dropped
        with a warning.
    cv : None, int, or sklearn splitter, default None.
        If set, each node's component count (and optionally sparsity) is
        selected by k-fold CV on its own subset. ``int`` is interpreted as
        ``KFold(n_splits=cv, shuffle=True, random_state=0)``. ``None`` keeps
        the constructor's fixed ``n_components_x``/``n_components_y``.
    cv_sparsity : bool, default False.
        Only meaningful when ``sparse=True`` and ``cv`` is set. If True,
        ``eta_x`` (and optionally ``eta_y``) are also CV-selected per node.
    n_components_x_grid, n_components_y_grid : iterable or None.
        Candidate component counts for the per-node CV. If None,
        ``n_components_x_grid`` defaults to ``range(1, n_components_x+1)`` and
        ``n_components_y_grid`` defaults to "tied to the selected ``n_x``"
        when ``n_components_y`` is None, else to ``[n_components_y]``.
    eta_x_grid, eta_y_grid : iterable or None.
        Candidate sparsity parameters when ``cv_sparsity=True``. If None and
        ``cv_sparsity`` is on, ``eta_x_grid`` defaults to
        ``[0.0, 0.3, 0.5, 0.7]`` and ``eta_y_grid`` is held at ``eta_y``.
    verbose : bool, default True.
    copy : bool, default True.
    standardize : bool, default False.
        Score standardization for the coskewness-based objectives,
        forwarded to every per-node base estimator (requires
        ``base='twoblock'``). When True each extraction maximizes the
        scale-invariant criterion E[t^2 u] / (Var(t) sqrt(Var(u)))
        (correlation replacing covariance in the combined objective),
        solved on regularized-whitened per-node blocks; the population
        maximizer is then the Fisher/LDA discriminant direction
        Sigma^{-1} delta of the regime mean shift rather than the raw
        shift delta. Applies to split, routing and leaf fits alike.
        Ignored for ``objective='cov'``.

    Attributes
    ----------
    tree_ : `_TBNode`. Root of the fitted tree.
    leaves_ : list of `_TBNode`. Leaves in left-to-right order. Each node's
        ``cv_overrides_`` dict records the CV-selected base parameters used
        at that node (empty dict when ``cv=None``).
    n_leaves_, depth_ : ints.

    References
    ----------
    Eriksson L., Trygg J., Wold S. PLS-Trees, a top-down clustering approach.
    *Journal of Chemometrics*, 23 (2009): 569-580. doi:10.1002/cem.1254
    """

    def __init__(
        self,
        base="twoblock",
        n_components_x=1,
        n_components_y=None,
        max_depth=4,
        n_min=5,
        A=0.3,
        B=0.3,
        search="exhaustive",
        impurity="variance",
        gamma=0.0,
        n_u_components=1,
        kmeans_plane="t1_u1",
        objective="cov",
        objective_gamma=0.5,
        n_hopm_starts=5,
        split_objective=None,
        split_objective_gamma=None,
        leaf_objective=None,
        leaf_objective_gamma=None,
        centre="mean",
        scale="None",
        sparse=False,
        eta_x=.5,
        eta_y=.5,
        base_kwargs=None,
        cv=None,
        cv_sparsity=False,
        cv_tol=0.01,
        n_components_x_grid=None,
        n_components_y_grid=None,
        eta_x_grid=None,
        eta_y_grid=None,
        verbose=True,
        copy=True,
        standardize=False,
    ):
        self.base = base
        self.n_components_x = n_components_x
        self.n_components_y = n_components_y
        self.max_depth = max_depth
        self.n_min = n_min
        self.A = A
        self.B = B
        self.search = search
        self.impurity = impurity
        self.gamma = gamma
        self.n_u_components = n_u_components
        self.kmeans_plane = kmeans_plane
        self.objective = objective
        self.objective_gamma = objective_gamma
        self.n_hopm_starts = n_hopm_starts
        self.split_objective = split_objective
        self.split_objective_gamma = split_objective_gamma
        self.leaf_objective = leaf_objective
        self.leaf_objective_gamma = leaf_objective_gamma
        self.centre = centre
        self.scale = scale
        self.sparse = sparse
        self.eta_x = eta_x
        self.eta_y = eta_y
        self.base_kwargs = base_kwargs
        self.cv = cv
        self.cv_sparsity = cv_sparsity
        self.cv_tol = cv_tol
        self.n_components_x_grid = n_components_x_grid
        self.n_components_y_grid = n_components_y_grid
        self.eta_x_grid = eta_x_grid
        self.eta_y_grid = eta_y_grid
        self.verbose = verbose
        self.copy = copy
        self.standardize = standardize

    # -------------------- presets --------------------

    PRESETS = PRESETS

    @classmethod
    def from_preset(cls, name, **overrides):
        """Construct a tbtree from one of the configurations of the paper.

        Parameters
        ----------
        name : {'regime_discovery', 'regime_discovery_kmeans', 'prediction'}
            ``'regime_discovery'``: covariance objective, Eriksson variance
            impurity, exhaustive cut search (the Section 6 simulations).
            ``'regime_discovery_kmeans'``: the same with the k-means split
            in the (t1, u1) plane, which gave the highest regime recovery
            and the smallest trees in the simulations.
            ``'prediction'``: the combined-split tree of the
            energy-efficiency benchmark (cov+coskew split with gamma = 0.5,
            covariance leaf models, CV gate with ``cv=5``,
            ``cv_tol=0.01``).
        **overrides
            Constructor arguments that replace or extend the preset, e.g.
            ``n_components_x`` and ``n_components_y``, which depend on the
            data and are not part of any preset, or ``n_min`` for data sets
            much smaller or larger than those of the paper.

        Returns
        -------
        tbtree
            Unfitted estimator; ``get_params()`` shows the full
            configuration.

        Examples
        --------
        >>> t = tbtree.from_preset("prediction", n_components_x=5,
        ...                        n_components_y=2)
        """
        if name not in PRESETS:
            raise ValueError(
                f"Unknown preset {name!r}; choose one of {sorted(PRESETS)}")
        return cls(**{**PRESETS[name], **overrides})

    # -------------------- internals --------------------

    def _resolved_split_objective(self):
        """(objective, gamma) used to grow the splits. ``split_objective``
        overrides the back-compat ``objective`` when set."""
        obj = (self.split_objective if self.split_objective is not None
               else self.objective)
        gamma = (self.split_objective_gamma
                 if self.split_objective_gamma is not None
                 else self.objective_gamma)
        return obj, gamma

    def _resolved_leaf_objective(self):
        """(objective, gamma) for the leaf prediction models, or ``(None,
        None)`` when leaves should reuse the split model (legacy coupled
        behaviour). Only active when ``leaf_objective`` is set."""
        if self.leaf_objective is None:
            return None, None
        gamma = (self.leaf_objective_gamma
                 if self.leaf_objective_gamma is not None
                 else self.objective_gamma)
        return self.leaf_objective, gamma

    def _make_base(self, objective=None, gamma=None, **overrides):
        if self.base not in _BASE_REGISTRY:
            raise ValueError(
                f"Unknown base='{self.base}'. Choose from {list(_BASE_REGISTRY)}."
            )
        cls = _BASE_REGISTRY[self.base]
        kwargs = dict(self.base_kwargs or {})
        owned = {
            "n_components_x", "n_components_y", "centre", "scale",
            "sparse", "eta_x", "eta_y", "verbose", "copy",
        }
        if self.base == "twoblock":
            owned |= {"objective", "gamma", "standardize", "n_hopm_starts"}
        collisions = owned.intersection(kwargs)
        if collisions:
            warnings.warn(
                f"base_kwargs contains tbtree-owned keys {sorted(collisions)}; "
                "these will be ignored."
            )
            for c in collisions:
                kwargs.pop(c)
        base_args = dict(
            n_components_x=self.n_components_x,
            n_components_y=self.n_components_y,
            centre=self.centre,
            scale=self.scale,
            sparse=self.sparse,
            eta_x=self.eta_x,
            eta_y=self.eta_y,
            verbose=False,
            copy=True,
        )
        # Which objective this fit uses: the split objective by default, or an
        # explicit override (the leaf refit passes the leaf objective here).
        if objective is None:
            objective, gamma = self._resolved_split_objective()
        if self.base == "twoblock":
            # Note the rename: tbtree's own `gamma` is the slope-divergence
            # weight, so the combined-objective weight travels as
            # `objective_gamma` and lands on twoblock's `gamma`.
            base_args.update(
                objective=objective,
                gamma=gamma,
                standardize=self.standardize,
                n_hopm_starts=self.n_hopm_starts,
            )
        elif objective != "cov":
            raise ValueError(
                f"objective='{objective}' requires base='twoblock'; "
                "the robust bases do not support coskewness objectives yet."
            )
        base_args.update(overrides)
        return cls(**base_args, **kwargs)

    @staticmethod
    def _scrub_nan_coef(model, X_train, Y_train):
        """Replace NaN entries in ``model.coef_``/``model.intercept_`` with
        coefficient 0 / Y-mean intercept. NaNs come from the base estimator's
        rescale step when a column is constant on the training subset — coef
        0 is the correct interpretation for that column.
        """
        coef = np.asarray(model.coef_)
        if not np.isfinite(coef).all():
            coef = np.where(np.isfinite(coef), coef, 0.0)
            model.coef_ = coef
            intercept = np.asarray(model.intercept_)
            if not np.isfinite(intercept).all():
                ymean = Y_train.mean(axis=0).reshape(intercept.shape)
                xmean = X_train.mean(axis=0)
                model.intercept_ = ymean - xmean @ coef
        return model

    def _cv_select_params(self, Xs, Ys, Ys_var_override=None):
        """Select base-estimator params for one node by k-fold CV.

        Returns ``(params, score)`` where ``params`` is a dict suitable for
        ``_make_base(**params)`` — empty if CV cannot run (e.g. node too
        small for the requested n_splits) — and ``score`` is the mean
        per-Y-column-variance-normalised fold MSE for the selected params
        (``np.inf`` if no candidate was scorable).

        ``Ys_var_override`` lets a caller (the CV-termination gate) pass the
        parent's Y-variance so parent and child scores share a denominator
        and remain comparable. Defaults to the node's own Y-variance.
        """
        from sklearn.model_selection import KFold

        n = Xs.shape[0]
        if isinstance(self.cv, int):
            n_splits = max(2, min(self.cv, n // 2))
            if n < n_splits * 2:
                return {}, np.inf
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=0)
        else:
            cv = self.cv

        if self.n_components_x_grid is not None:
            n_x_grid = list(self.n_components_x_grid)
        else:
            n_x_grid = list(range(1, max(1, self.n_components_x) + 1))

        sparse_active = bool(self.sparse) and bool(self.cv_sparsity)
        if sparse_active:
            eta_x_grid = (list(self.eta_x_grid) if self.eta_x_grid is not None
                          else [0.0, 0.3, 0.5, 0.7])
            eta_y_grid = (list(self.eta_y_grid) if self.eta_y_grid is not None
                          else [self.eta_y])
        else:
            eta_x_grid = [self.eta_x]
            eta_y_grid = [self.eta_y]

        user_n_y_grid = (list(self.n_components_y_grid)
                         if self.n_components_y_grid is not None else None)

        # Per-Y-column variance broadcast as denominator so each response
        # contributes equally to the CV score, regardless of its raw scale.
        # The gate passes the parent's variance via ``Ys_var_override`` so
        # parent and child scores share a denominator and are comparable;
        # standalone calls fall back to the node's own variance.
        if Ys_var_override is not None:
            Ys_var = np.maximum(np.asarray(Ys_var_override), 1e-12)
        else:
            Ys_var = np.maximum(Ys.var(axis=0), 1e-12)

        best_score, best_params = np.inf, None
        for n_x in n_x_grid:
            if user_n_y_grid is not None:
                n_y_candidates = user_n_y_grid
            elif self.n_components_y is not None:
                n_y_candidates = [self.n_components_y]
            else:
                n_y_candidates = [n_x]                 # tied to selected n_x
            for n_y in n_y_candidates:
                for ex in eta_x_grid:
                    for ey in eta_y_grid:
                        fold_scores = []
                        for tr, va in cv.split(Xs):
                            if len(tr) - 1 < max(n_x, n_y):
                                continue                # fold too small
                            try:
                                m = self._make_base(
                                    n_components_x=n_x,
                                    n_components_y=n_y,
                                    eta_x=ex, eta_y=ey,
                                )
                                m.fit(Xs[tr], Ys[tr])
                                m = self._scrub_nan_coef(m, Xs[tr], Ys[tr])
                                yp = np.asarray(m.predict(Xs[va]))
                            except (AssertionError, ValueError):
                                continue
                            if not np.isfinite(yp).all():
                                continue                # zero-scale slice
                            per_col_mse = ((Ys[va] - yp) ** 2).mean(axis=0)
                            fold_scores.append(
                                float((per_col_mse / Ys_var).sum())
                            )
                        if len(fold_scores) < 2:
                            # need at least two valid folds for a stable score
                            continue
                        score = float(np.mean(fold_scores))
                        if not np.isfinite(score):
                            continue
                        if score < best_score:
                            best_score = score
                            best_params = dict(
                                n_components_x=n_x,
                                n_components_y=n_y,
                                eta_x=ex, eta_y=ey,
                            )
        return (best_params or {}), best_score

    @staticmethod
    def _node_t1_for_new_X(node, Xn):
        m = node.model_
        if hasattr(m, "transform"):
            T = m.transform(Xn)
            return np.asarray(T)[:, 0]
        Xc = scale_data(Xn, m.x_loc_, m.x_sca_)
        return np.asarray(Xc) @ np.asarray(m.x_weights_)[:, 0]

    def _force_leaf(self, depth, idx, model=None):
        return _TBNode(depth_=depth, members_=idx, model_=model, is_leaf_=True)

    def _fit_node(self, X, Y, idx, depth):
        Xs, Ys = X[idx], Y[idx]

        if len(idx) - 1 < self.n_components_x:
            return self._force_leaf(depth, idx, model=None)

        cv_overrides = {}
        cv_score = np.nan
        if self.cv is not None:
            cv_overrides, cv_score = self._cv_select_params(Xs, Ys)
            if not cv_overrides:
                # CV couldn't find any valid candidate (small node, degenerate
                # folds, etc.). Fall back to the smallest safe model so the
                # node still produces a fitted estimator.
                cv_overrides = dict(n_components_x=1, n_components_y=1,
                                    eta_x=self.eta_x, eta_y=self.eta_y)
                cv_score = np.nan

        try:
            model = self._make_base(**cv_overrides)
            model.fit(Xs, Ys)
        except AssertionError:
            return self._force_leaf(depth, idx, model=None)

        # Defensive: when a column is constant within this node's subset, the
        # base estimator's rescale step divides by 0 and leaves NaN entries
        # in coef_/intercept_. Scrub them so the leaf stays functional.
        model = self._scrub_nan_coef(model, Xs, Ys)

        if self.sparse:
            indret = getattr(model, "x_indret_", None)
            if indret is not None and len(indret) == 0:
                node = self._force_leaf(depth, idx, model=model)
                node.cv_overrides_ = dict(cv_overrides)
                node.cv_score_ = cv_score
                return node

        node = _TBNode(
            depth_=depth, members_=idx, model_=model,
            cv_overrides_=dict(cv_overrides),
            cv_score_=cv_score,
        )

        if depth >= self.max_depth or len(idx) < 2 * self.n_min:
            return node

        if hasattr(model, "transform"):
            t1 = np.asarray(model.transform(Xs))[:, 0]
        else:
            t1 = np.asarray(model.x_scores_)[:, 0]

        T_full = (np.asarray(model.x_scores_)
                  if self.impurity == "slope" else None)
        U_used = None
        if self.impurity in {"variance_u", "kurtosis_u"}:
            U_all = np.asarray(model.y_scores_)
            n_u = max(1, min(self.n_u_components, U_all.shape[1]))
            U_used = U_all[:, :n_u]
        search_kw = dict(
            impurity=self.impurity, T_full=T_full, U_used=U_used,
            gamma=self.gamma,
        )

        if self.search == "exhaustive":
            k, thr, cost = _search_cut_exhaustive(
                t1, Ys, self.A, self.B, self.n_min, **search_kw
            )
        elif self.search == "polynomial":
            k, thr, cost = _search_cut_polynomial(
                t1, Ys, self.A, self.B, self.n_min, **search_kw
            )
        elif self.search == "kmeans":
            X_scores = np.asarray(model.x_scores_)
            Y_scores = np.asarray(model.y_scores_)
            plane = self.kmeans_plane
            t1_route_kw = {}
            if plane == "t1_u1":
                plane_a, plane_b = t1, Y_scores[:, 0]
            elif plane == "t1_t2":
                if X_scores.shape[1] < 2:
                    return node                      # no t2 ⇒ leaf
                plane_a, plane_b = t1, X_scores[:, 1]
            else:                                    # "u1_u2"
                if Y_scores.shape[1] < 2:
                    return node                      # no u2 ⇒ leaf
                plane_a, plane_b = Y_scores[:, 0], Y_scores[:, 1]
                t1_route_kw["t1_route"] = t1
            k, thr, cost = _search_cut_kmeans(
                plane_a, plane_b, Ys, self.A, self.B, self.n_min,
                **t1_route_kw, **search_kw,
            )
        else:
            raise ValueError(f"Unknown search='{self.search}'")

        if k is None:
            return node

        order = np.argsort(t1, kind="mergesort")
        left_local = order[:k]
        right_local = order[k:]

        if (self.cv is not None and np.isfinite(cv_score) and cv_score > 0):
            # Use the parent's Y-variance as the shared denominator so the
            # children's CV scores live on the same scale as cv_score.
            parent_Ys_var = np.maximum(Ys.var(axis=0), 1e-12)
            _, score_left = self._cv_select_params(
                Xs[left_local], Ys[left_local],
                Ys_var_override=parent_Ys_var,
            )
            _, score_right = self._cv_select_params(
                Xs[right_local], Ys[right_local],
                Ys_var_override=parent_Ys_var,
            )
            if np.isfinite(score_left) and np.isfinite(score_right):
                n_l = len(left_local)
                n_r = len(right_local)
                combined = (n_l * score_left + n_r * score_right) / (n_l + n_r)
                rel_gain = (cv_score - combined) / cv_score
                if rel_gain < self.cv_tol:
                    if self.verbose:
                        print(
                            f"  depth {depth}: CV gain {rel_gain:.4f} < "
                            f"cv_tol {self.cv_tol} — refusing split"
                        )
                    return node

        node.is_leaf_ = False
        node.cost_ = cost
        node.merge_height_ = cost
        node.t1_threshold_ = thr
        node.split_dir_ = np.asarray(model.x_weights_)[:, 0].copy()
        node.left_ = self._fit_node(X, Y, idx[left_local], depth + 1)
        node.right_ = self._fit_node(X, Y, idx[right_local], depth + 1)

        if self.verbose:
            cv_msg = ""
            if cv_overrides:
                cv_msg = (
                    f" cv=({cv_overrides.get('n_components_x')},"
                    f"{cv_overrides.get('n_components_y')}"
                    + (
                        f",eta_x={cv_overrides['eta_x']:.2f}"
                        if self.cv_sparsity and self.sparse else ""
                    )
                    + ")"
                )
            print(
                f"depth={depth} n={len(idx)} -> "
                f"({k}, {len(idx) - k}) cost={cost:.4f}{cv_msg}"
            )
        return node

    def _route_one(self, x_row):
        node = self.tree_
        while not node.is_leaf_:
            if node.model_ is None:
                # safety: pseudo-internal node with no model — pick left
                node = node.left_
                continue
            t1 = self._node_t1_for_new_X(node, x_row)[0]
            node = node.left_ if t1 <= node.t1_threshold_ else node.right_
        return node

    # -------------------- public API --------------------

    def fit(self, X, Y):
        if isinstance(X, ps.DataFrame):
            self._x_columns = X.columns
            X = X.to_numpy()
        else:
            self._x_columns = []
        if isinstance(Y, ps.DataFrame):
            self._y_columns = Y.columns
            Y = Y.to_numpy()
        elif isinstance(Y, ps.Series):
            self._y_columns = [Y.name]
            Y = Y.to_numpy()
        else:
            self._y_columns = []

        X = _check_input(X)
        Y = _check_input(Y).astype("float64")
        n, p = X.shape
        if Y.shape[0] != n:
            raise ValueError("Number of cases in X and Y needs to agree")

        if self.search == "kmeans":
            if self.kmeans_plane not in {"t1_u1", "t1_t2", "u1_u2"}:
                raise ValueError(
                    f"Unknown kmeans_plane='{self.kmeans_plane}'. "
                    "Choose from {'t1_u1', 't1_t2', 'u1_u2'}."
                )
            needs_u = self.kmeans_plane in {"t1_u1", "u1_u2"}
            if needs_u and Y.shape[1] < 2:
                raise ValueError(
                    f"search='kmeans' with kmeans_plane='{self.kmeans_plane}' "
                    "requires multivariate Y (Y.shape[1] >= 2); u-scores are "
                    "degenerate when Y has a single column. Use kmeans_plane="
                    "'t1_t2', or search='exhaustive'/'polynomial'."
                )
            if self.kmeans_plane == "u1_u2" and (self.n_components_y or 1) < 2:
                raise ValueError(
                    "kmeans_plane='u1_u2' requires n_components_y >= 2."
                )
            if self.kmeans_plane == "t1_t2" and self.n_components_x < 2:
                raise ValueError(
                    "kmeans_plane='t1_t2' requires n_components_x >= 2."
                )
        if self.impurity not in {"variance", "variance_u", "slope",
                                 "kurtosis_u"}:
            raise ValueError(
                f"Unknown impurity='{self.impurity}'. "
                "Choose from {'variance', 'variance_u', 'slope', "
                "'kurtosis_u'}."
            )
        if self.leaf_objective is not None and self.base != "twoblock":
            raise ValueError(
                "leaf_objective requires base='twoblock'; the robust bases do "
                "not support decoupled leaf objectives yet."
            )

        self._X_train = X.copy() if self.copy else X
        self._Y_train = Y.copy() if self.copy else Y

        self.tree_ = self._fit_node(X, Y, np.arange(n), depth=0)

        self.leaves_ = []

        def _walk(node):
            if node.is_leaf_:
                node.leaf_id_ = len(self.leaves_)
                self.leaves_.append(node)
            else:
                _walk(node.left_)
                _walk(node.right_)
        _walk(self.tree_)

        self.n_leaves_ = len(self.leaves_)
        self.depth_ = max(node.depth_ for node in self.leaves_)

        # Decoupled leaves: the tree above was grown (and is routed) with the
        # split objective; here we replace each leaf's *prediction* model with
        # one fit under the leaf objective. Internal-node models are untouched
        # (routing still uses their split-objective first score).
        leaf_obj, leaf_gamma = self._resolved_leaf_objective()
        if leaf_obj is not None:
            self._refit_leaves(X, Y, leaf_obj, leaf_gamma)
        return self

    def _refit_leaves(self, X, Y, leaf_obj, leaf_gamma):
        """Refit each leaf's local model under ``leaf_obj`` (with weight
        ``leaf_gamma`` for the combined objective), reusing that leaf's
        CV-selected component/sparsity choices. A leaf keeps its original
        split-objective model if the refit is degenerate (fit error, or an
        empty sparse selection)."""
        for lf in self.leaves_:
            if lf.model_ is None or len(lf.members_) - 1 < 1:
                continue
            Xs, Ys = X[lf.members_], Y[lf.members_]
            overrides = dict(lf.cv_overrides_)      # {} when cv is off
            try:
                m = self._make_base(objective=leaf_obj, gamma=leaf_gamma,
                                    **overrides)
                m.fit(Xs, Ys)
            except (AssertionError, ValueError):
                continue
            m = self._scrub_nan_coef(m, Xs, Ys)
            if self.sparse:
                indret = getattr(m, "x_indret_", None)
                if indret is not None and len(indret) == 0:
                    continue
            lf.model_ = m

    def predict(self, Xn):
        n, p, Xn = _predict_check_input(Xn)
        if p != self._X_train.shape[1]:
            raise ValueError(
                "New data must have same number of columns as the ones the "
                "model has been trained with"
            )
        q = self._Y_train.shape[1]
        out = np.empty((n, q), dtype="float64")
        for i in range(n):
            leaf = self._route_one(Xn[i:i + 1])
            if leaf.model_ is None:
                # tiny leaf with no fitted model — emit the training-Y mean
                out[i] = self._Y_train[leaf.members_].mean(axis=0)
            else:
                out[i] = np.asarray(leaf.model_.predict(Xn[i:i + 1]))[0]
        return out

    def apply(self, Xn):
        n, p, Xn = _predict_check_input(Xn)
        out = np.empty(n, dtype=np.int64)
        for i in range(n):
            out[i] = self._route_one(Xn[i:i + 1]).leaf_id_
        return out

    def transform(self, Xn):
        """Per-row leaf t1 score (one scalar per row, computed on the leaf)."""
        n, p, Xn = _predict_check_input(Xn)
        out = np.empty(n, dtype="float64")
        for i in range(n):
            leaf = self._route_one(Xn[i:i + 1])
            if leaf.model_ is None:
                out[i] = np.nan
            else:
                out[i] = self._node_t1_for_new_X(leaf, Xn[i:i + 1])[0]
        return out
