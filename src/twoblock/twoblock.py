# -*- coding: utf-8 -*-
"""
Created on Tue Aug 6 16:39:57 2024

@author: SERNEELS
"""

import numpy as np
from sklearn.base import (
    RegressorMixin,
    BaseEstimator,
    TransformerMixin,
    MultiOutputMixin,
)
from sklearn.utils.metaestimators import _BaseComposition
import copy
import pandas as ps
from .utils import _check_input, _predict_check_input
from .prepro import VersatileScaler
from ._preproc_utilities import _handle_zeros_in_scale
from ._gpu_utils import get_array_module, to_xp, to_numpy

# A latent component whose score vector has (near-)zero squared norm is
# degenerate — e.g. driven by a zero-scale (constant) column that
# centred to all-zeros. Dividing the loadings by that norm would give
# inf/nan; below this threshold we emit zero loadings instead.
_LV_DEGENERATE_EPS = 1e-12

# Inner-iteration controls for the HOPM (higher-order power method)
# routines behind the coskewness objectives. Module constants rather
# than estimator parameters to keep the API small.
_HOPM_INNER_MAX_ITER = 100
_HOPM_INNER_TOL = 1e-10
_HOPM_DEGENERATE_EPS = 1e-14
_HOPM_MAX_HALVINGS = 5

# Relative eigenvalue floor for the regularized whitening behind the
# score-standardized coskewness objectives: singular values below
# _WHITEN_REG * s_max are clipped to that floor, so rank-deficient or
# near-collinear blocks whiten stably instead of amplifying noise.
_WHITEN_REG = 1e-8


def _sign_align(a, xp):
    """Flip a so that its largest-|entry| coordinate is positive."""
    idx = int(xp.argmax(xp.abs(a)))
    if float(a[idx]) < 0:
        a = -a
    return a


def _coskew_objective(t, u, gamma, n, xp):
    """(1-gamma)*E[t*u] + gamma*E[t^2*u] as a python float."""
    return float(
        (1.0 - gamma) * xp.dot(t, u) / n + gamma * xp.dot(t * t, u) / n
    )


def _coskew_power_iteration(Ah, u, z0, n, xp,
                            max_iter=_HOPM_INNER_MAX_ITER,
                            tol=_HOPM_INNER_TOL):
    """
    Dominant-|eigenvalue| eigenpair of A(u) = Ah' diag(u) Ah / n,
    matrix-free (A(u) is never formed). Returns (z, lam) with z unit
    norm and lam the Rayleigh quotient z'A(u)z, possibly negative:
    A(u) is symmetric but indefinite.
    """
    z = z0
    for _ in range(max_iter):
        z_new = xp.dot(Ah.T, u * xp.dot(Ah, z)) / n
        nz = float(xp.linalg.norm(z_new))
        if nz < _HOPM_DEGENERATE_EPS:
            break
        z_new = z_new / nz
        # Sign-invariant convergence test: with a dominant negative
        # eigenvalue the iterate alternates sign every step, so plain
        # ||z_new - z|| would never converge.
        if min(float(xp.linalg.norm(z_new - z)),
               float(xp.linalg.norm(z_new + z))) < tol:
            z = z_new
            break
        z = z_new
    lam = float(xp.dot(u, xp.dot(Ah, z) ** 2)) / n
    return z, lam


def _combined_fixed_point(Ah, u, a0, gamma, n, xp,
                          max_iter=_HOPM_INNER_MAX_ITER,
                          tol=_HOPM_INNER_TOL):
    """
    Maximize (1-gamma)*a'Ah'u/n + gamma*a'A(u)a over ||a|| = 1, with
    A(u) = Ah' diag(u) Ah / n, via the normalized-gradient fixed point
    a <- grad/||grad||, safeguarded by step halving so the objective
    ascends monotonically. Reduces to a power-method step for the
    leading singular pair of Ah'u-type cross products as gamma -> 0.
    """
    z = a0
    f_cur = _coskew_objective(xp.dot(Ah, z), u, gamma, n, xp)
    for _ in range(max_iter):
        t_z = xp.dot(Ah, z)
        grad = xp.dot(Ah.T, u * ((1.0 - gamma) + 2.0 * gamma * t_z)) / n
        ng = float(xp.linalg.norm(grad))
        if ng < _HOPM_DEGENERATE_EPS:
            break
        z_prop = grad / ng
        f_prop = _coskew_objective(xp.dot(Ah, z_prop), u, gamma, n, xp)
        beta = 1.0
        halvings = 0
        while f_prop < f_cur - 1e-15 and halvings < _HOPM_MAX_HALVINGS:
            beta *= 0.5
            z_try = z + beta * (z_prop - z)
            nt = float(xp.linalg.norm(z_try))
            if nt < _HOPM_DEGENERATE_EPS:
                break
            z_prop = z_try / nt
            f_prop = _coskew_objective(xp.dot(Ah, z_prop), u, gamma, n, xp)
            halvings += 1
        if f_prop < f_cur - 1e-15:
            # No ascent direction found: treat z as stationary.
            break
        converged = (
            float(xp.linalg.norm(z_prop - z)) < tol
            or abs(f_prop - f_cur) <= tol * max(1.0, abs(f_cur))
        )
        z = z_prop
        f_cur = f_prop
        if converged:
            break
    return z


def _whiten_block(M, xp, reg=_WHITEN_REG):
    """
    Regularized whitening of a centred block M (n x d).

    Factors M/sqrt(n) = U S V' (economy SVD) and returns (Mw, back)
    where Mw = M V diag(1/s) V' has (near-)identity sample covariance
    on its row space, and back(a) maps a unit-norm direction of the
    whitened problem to the original space, w = V diag(1/s) V' a
    (renormalization is the caller's job). Singular values below
    reg * s_max are clipped to that floor, so the map stays bounded on
    rank-deficient blocks. Memory is O(d * min(n, d)): no d x d matrix
    is formed.
    """
    n = M.shape[0]
    _, s, Vt = xp.linalg.svd(M / np.sqrt(n), full_matrices=False)
    s_max = float(s[0]) if s.shape[0] else 0.0
    if s_max < _HOPM_DEGENERATE_EPS:
        # Zero block: whitening is the identity, directions are moot.
        return M, lambda a: a
    s_inv = 1.0 / xp.maximum(s, reg * s_max)

    def back(a):
        return xp.dot(Vt.T, s_inv * xp.dot(Vt, a))

    return xp.dot(xp.dot(M, Vt.T) * s_inv, Vt), back


def _hopm_from_start(Ah, B0, gamma, a0, xp, max_iter, tol):
    """
    Run the alternating HOPM ascent from the initial direction a0 of
    the primary block. Returns (a, f) with a unit norm and f the
    attained objective (1-gamma)*E[t*u] + gamma*E[t^2*u]. The
    secondary vector b needs no initial value: each sweep opens with
    its closed-form update given the current a.
    """
    n = Ah.shape[0]
    a = a0
    t = xp.dot(Ah, a)
    f_old = None
    for _ in range(max_iter):
        # b-update, closed form: the objective is linear in b, so the
        # maximizer is the normalized gradient. This also keeps the
        # objective non-negative, pinning the sign that is odd in b.
        g_b = xp.dot(B0.T, (1.0 - gamma) * t + gamma * t * t) / n
        nb = float(xp.linalg.norm(g_b))
        if nb < _HOPM_DEGENERATE_EPS:
            break
        b = g_b / nb
        u = xp.dot(B0, b)
        if gamma == 1.0:
            a, lam = _coskew_power_iteration(Ah, u, a, n, xp)
            if lam < 0:
                # Objective odd in b, even in a: flipping b turns the
                # dominant negative eigenvalue into the maximum +|lam|.
                b = -b
                u = -u
        else:
            a = _combined_fixed_point(Ah, u, a, gamma, n, xp)
        t = xp.dot(Ah, a)
        f_new = _coskew_objective(t, u, gamma, n, xp)
        if f_old is not None and \
                abs(f_new - f_old) <= tol * max(1.0, abs(f_old)):
            f_old = f_new
            break
        f_old = f_new
    if f_old is None:
        # Degenerate at the very first b-update (e.g. zero block).
        f_old = 0.0
    return a, f_old


def _hopm_rank1(Ah, B0, gamma, xp, max_iter, tol, n_starts):
    """
    Block-symmetric HOPM rank-1 direction for the primary block Ah.

    Maximizes (1-gamma)*E[t*u] + gamma*E[t^2*u] over unit-norm a, b,
    where t = Ah a (Ah deflated) and u = B0 b (B0 fixed), and returns
    only a; the secondary vector b is discarded, exactly like the
    unused SVD factor in the covariance objective.

    The alternating ascent is only locally convergent, so it is run
    from n_starts deterministic initial directions and the best
    attained objective wins: the leading singular vector of the
    cross-covariance Ah'B0/n (continuous with the gamma = 0 SVD path),
    plus coordinate vectors e_j for the n_starts - 1 variables with
    the highest attainable single-variable objective
    f(e_j) = max_b f(e_j, b) = ||B0'((1-gamma) x_j + gamma x_j^2)||/n.
    n_starts = 1 keeps only the SVD warm start (cheapest).
    """
    n = Ah.shape[0]
    p_a = Ah.shape[1]
    C = xp.dot(Ah.T, B0) / n
    uu, _, _ = xp.linalg.svd(C)
    a0 = _sign_align(uu[:, 0].reshape((p_a,)), xp)
    best_a, best_f = _hopm_from_start(Ah, B0, gamma, a0, xp, max_iter, tol)
    if n_starts > 1:
        G = xp.dot(B0.T, (1.0 - gamma) * Ah + gamma * Ah * Ah) / n
        fstart = to_numpy(xp.sqrt(xp.sum(G * G, axis=0)))
        order = np.argsort(-fstart, kind="stable")[: n_starts - 1]
        for j in order:
            e_j = xp.zeros(p_a, dtype='float64')
            e_j[int(j)] = 1.0
            a_j, f_j = _hopm_from_start(
                Ah, B0, gamma, e_j, xp, max_iter, tol
            )
            if f_j > best_f:
                best_a, best_f = a_j, f_j
    if gamma == 1.0:
        # E[t^2 u] is even in a; pin the sign for reproducibility. For
        # 0 < gamma < 1 the objective is not sign-invariant, so the
        # optimizer's signs are intrinsic and must not be altered.
        best_a = _sign_align(best_a, xp)
    return best_a


def coskew_hopm(X, Y, gamma=1.0, centre="mean", scale="std", n_starts=5,
                max_iter=100, tol=1e-9, standardize=False):
    """
    Rank-1 coskewness decomposition of two data blocks by a matrix-free
    higher-order power method (HOPM).

    Computes the pair of unit-norm weight vectors (w, v) maximizing

        (1 - gamma) * E[t u] + gamma * E[t^2 u],   t = X w,  u = Y v,

    over the centred (and, by default, autoscaled) blocks. The third-order
    comoment tensor is never formed: every iteration touches the data only
    through matrix-vector products, so the cost per sweep is of the same
    order as one covariance (SVD) step.

    This is the standalone, single-component form of the decomposition that
    `twoblock(objective='coskew')` and `twoblock(objective='cov+coskew')`
    apply componentwise with deflation. Use it to inspect a single
    third-moment direction without fitting a full model.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Primary data block.
    Y : array-like of shape (n, q)
        Secondary data block.
    gamma : float in [0, 1], default 1.0
        Coskewness weight. gamma = 1 is the pure coskewness objective;
        gamma = 0 reduces to the covariance objective and reproduces the
        leading singular pair of the cross-covariance matrix.
    centre : str, default 'mean'
        Centring passed to `VersatileScaler` ('mean', 'median', 'l1median').
    scale : str, default 'std'
        Scaling passed to `VersatileScaler`. Coskewness mixes third-order
        moments across variables and is scale dependent, so autoscaling is
        the default here (unlike in `twoblock`, which defaults to 'None').
    n_starts : int, min 1, default 5
        Number of deterministic starting directions. The ascent is only
        locally convergent; it is run from the covariance-SVD warm start
        plus coordinate starts at the n_starts - 1 most promising
        variables, and the best attained objective wins.
    max_iter : int, default 100
        Cap on the alternating (w, v) sweeps.
    tol : float, default 1e-9
        Relative objective-change convergence tolerance.
    standardize : bool, default False
        When True, maximize the scale-invariant, score-standardized
        criterion E[t^2 u] / (Var(t) sqrt(Var(u))) (correlation
        replacing covariance in the combined objective) instead of the
        raw criterion under unit-norm weights: the HOPM runs on
        regularized-whitened copies of both blocks and the directions
        are mapped back. Requires gamma > 0.

    Returns
    -------
    w : ndarray of shape (p,)
        Unit-norm X-block weight vector.
    v : ndarray of shape (q,)
        Unit-norm Y-block weight vector.
    f : float
        Attained objective value at (w, v); the standardized objective
        value when `standardize=True`.

    Examples
    --------
    >>> import numpy as np
    >>> from twoblock import coskew_hopm
    >>> rng = np.random.default_rng(42)
    >>> g = rng.standard_normal(500)
    >>> z = np.concatenate([g, -g])          # cov(z, z**2) = 0 exactly
    >>> X = np.column_stack([z, rng.standard_normal((1000, 3))])
    >>> Y = (z ** 2 - 1).reshape(-1, 1)
    >>> w, v, f = coskew_hopm(X, Y)
    >>> int(np.argmax(np.abs(w)))            # the planted direction
    0

    References
    ----------
    Serneels, S. (2025), the coskewness-based twoblock decomposition.
    """
    X = _check_input(X)
    Y = _check_input(Y)
    n, p = X.shape
    n_y, q = Y.shape
    if n_y != n:
        raise ValueError(
            f"X and Y must have the same number of rows; got {n} and {n_y}."
        )
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must lie in [0, 1]; got {gamma}.")
    if n_starts < 1:
        raise ValueError(f"n_starts must be at least 1; got {n_starts}.")
    if standardize and gamma == 0.0:
        raise ValueError(
            "standardize=True requires gamma > 0; the standardized "
            "covariance objective (CCA) is out of scope here."
        )

    centring = VersatileScaler(center=centre, scale=scale, trimming=0)
    X0 = centring.fit_transform(np.asarray(X).astype("float64"))
    Y0 = centring.fit_transform(np.asarray(Y).astype("float64"))
    xp, _ = get_array_module(False)

    if gamma == 0.0:
        # Pure covariance: the HOPM is unnecessary, the SVD is exact.
        uu, _, vvt = xp.linalg.svd(xp.dot(X0.T, Y0) / n)
        w = uu[:, 0].reshape((p,))
        v = vvt[0, :].reshape((q,))
        f = _coskew_objective(
            xp.dot(X0, w), xp.dot(Y0, v), float(gamma), n, xp
        )
        return to_numpy(w), to_numpy(v), f

    if standardize:
        # Whitened blocks turn the unit-norm HOPM problem into the
        # score-standardized one; directions map back through the
        # whitening transforms and are reported unit norm.
        Xw, back_x = _whiten_block(X0, xp)
        Yw, back_y = _whiten_block(Y0, xp)
        a = _hopm_rank1(Xw, Yw, float(gamma), xp, max_iter, tol,
                        int(n_starts))
        t = xp.dot(Xw, a)
        g_b = xp.dot(Yw.T, (1.0 - gamma) * t + gamma * t * t) / n
        nb = float(xp.linalg.norm(g_b))
        b = g_b / nb if nb >= _HOPM_DEGENERATE_EPS else xp.zeros(q)
        # Attained standardized objective, computed on the whitened
        # (unit-score-variance) problem.
        f = _coskew_objective(t, xp.dot(Yw, b), float(gamma), n, xp)
        w, v = back_x(a), back_y(b)
        nw, nv = float(xp.linalg.norm(w)), float(xp.linalg.norm(v))
        w = w / nw if nw >= _HOPM_DEGENERATE_EPS else a
        v = v / nv if nv >= _HOPM_DEGENERATE_EPS else b
        return to_numpy(w), to_numpy(v), f

    w = _hopm_rank1(X0, Y0, float(gamma), xp, max_iter, tol,
                    int(n_starts))
    # Closed-form partner: the objective is linear in v, so its
    # maximizer is the normalized gradient. This also pins the sign
    # that is odd in v, keeping the attained objective non-negative.
    t = xp.dot(X0, w)
    g_v = xp.dot(Y0.T, (1.0 - gamma) * t + gamma * t * t) / n
    nv = float(xp.linalg.norm(g_v))
    v = g_v / nv if nv >= _HOPM_DEGENERATE_EPS else xp.zeros(q)

    f = _coskew_objective(xp.dot(X0, w), xp.dot(Y0, v), float(gamma), n, xp)
    return to_numpy(w), to_numpy(v), f

# Draft version


class twoblock(
    _BaseComposition,
    BaseEstimator,
    TransformerMixin,
    RegressorMixin,
    MultiOutputMixin,
):
    """
    TWOBLOCK Dense and Sparse Two-Block Simultaneous Dimension Reduction of 
    Multivariate X and Y data blocks

    Parameters
    -----------

    n_components_x : int, min 1. Note that if applied on data,
        n_components_x shall take a value <= min(x_data.shape)

    n_components_y : int, min 1. Note that if applied on data,
        n_components_x shall take a value <= min(x_data.shape)
        If unspecified, set to equal n_components_x

    verbose: Boolean (def true)
                to print intermediate set of columns retained

    centre : str,
                type of centring (`'mean'` [recommended], `'median'` or `'l1median'`),

    scale : str,
             type of scaling ('std','mad' or 'None')
             
    sparse : bool, default False
        If False, the dense twoblock (or 'XY-PLS') method by Cook et al. [1]
        If True, the Sparse twoblock method by Serneels [2], which requires
            specifying the eta_x and eta_y sparsity parameters

    eta_x: float, default 0.5,
        X block sparsity parameter

    eta_y. float, default 0.5
        Y block sparsity parameter (in the paper: kappa)

    objective : str, default 'cov'
        Criterion the latent directions maximize:
        - `'cov'`: covariance of the scores, cov(Xw, Yv) — the published
          twoblock methods [1], [2], computed through the SVD of the
          cross-covariance matrix.
        - `'coskew'`: coskewness of the scores. The X block loop
          maximizes E[(Xw)^2 (Yv)] and the Y block loop mirrors it with
          E[(Xw)(Yv)^2], each solved by a matrix-free higher-order
          power method (HOPM, cf. [3]) — no third-order moment tensor
          is ever formed.
        - `'cov+coskew'`: convex combination
          (1-gamma)*cov + gamma*coskew of the two criteria above.
        Coskewness mixes third-order moments across variables and is
        scale dependent; `scale='std'` is recommended for the
        coskewness-based objectives.

    gamma : float in [0, 1], default 0.5
        Coskewness weight for `objective='cov+coskew'`; gamma = 0
        recovers `'cov'` exactly and gamma = 1 equals `'coskew'`.
        Ignored for the other objectives.

    standardize : bool, default False
        Score standardization for the coskewness-based objectives.
        When True, each weight extraction maximizes the scale-invariant
        criterion E[t^2 u] / (Var(t) sqrt(Var(u))) (and, for
        `'cov+coskew'`, the correlation in place of the covariance
        term), i.e. the raw objective under unit-VARIANCE scores rather
        than unit-NORM weights. Solved by running the same matrix-free
        HOPM on regularized-whitened copies of both blocks and mapping
        the direction back (population effect: the maximizer moves from
        the between-regime mean-shift direction to its Fisher/LDA
        discriminant analogue Sigma^{-1} delta). Whitening clips
        singular values below 1e-8 * s_max, so rank-deficient blocks
        remain stable. Ignored for `objective='cov'`.

    max_hopm_iter : int, default 100
        Cap on the outer alternating (w, v) iterations per latent
        component for the coskewness-based objectives.

    hopm_tol : float, default 1e-9
        Relative objective-change convergence tolerance of the outer
        HOPM alternation.

    n_hopm_starts : int, min 1, default 5
        Number of deterministic starting points per latent component
        for the coskewness-based objectives. The HOPM ascent is only
        locally convergent; by default it is run from the
        covariance-SVD warm start plus coordinate-vector starts at the
        n_hopm_starts - 1 variables with the highest attainable
        single-variable objective, and the best attained objective
        wins. Set to 1 (SVD warm start only) when computation time
        matters.

    copy : (def True): boolean,
             whether to copy data into twoblock object.


    Attributes
    ------------
    Attributes always provided:

        -  `x_weights_`: X block PLS weighting vectors (usually denoted W)
        -  `y_weights_`: Y block PLS weighting vectors (usually denoted V)
        -  `x_loadings_`: X block PLS loading vectors (usually denoted P)
        -  `y_loadings_`: Y block PLS loading vectors (usually denoted Q)
        -  `x_scores_`: X block PLS score vectors (usually denoted T)
        -  `y_scores_`: Y block PLS score vectors (usually denoted U)
        -  `coef_`: vector of regression coefficients
        -  `intercept_`: intercept
        -  `coef_scaled_`: vector of scaled regression coeeficients (when scaling option used)
        -  `intercept_scaled_`: scaled intercept
        -  `residuals_`: vector of regression residuals
        -  `fitted_`: fitted response
        -  `x_loc_`: X block location estimate
        -  `y_loc_`: y location estimate
        -  `x_sca_`: X block scale estimate
        -  `y_sca_`: y scale estimate
        -  `centring_`: scaling object used internally (type: `VersatileScaler`)


    References
    ----------
    [1] (dense)
    Cook, R. Dennis, Liliana Forzani, and Lan Liu.
    "Partial least squares for simultaneous reduction of response and predictor
    vectors in regression." Journal of Multivariate Analysis 196 (2023): 105163.
    
    [2] (sparse)
    S. Serneels. "Sparse Twoblock Dimension Reduction: A Versatile Alternative
    to Sparse PLS2 and CCA." Journal of Chemometrics, 39 (2025): e70051.

    [3] (HOPM, used by the coskewness objectives)
    L. De Lathauwer, B. De Moor, and J. Vandewalle. "On the best rank-1
    and rank-(R1, R2, ..., RN) approximation of higher-order tensors."
    SIAM Journal on Matrix Analysis and Applications 21 (2000): 1324-1342.

    """

    def __init__(
        self,
        n_components_x=1,
        n_components_y=None,
        centre="mean",
        scale="None",
        sparse=False,
        eta_x=.5,
        eta_y=.5,
        objective="cov",
        gamma=.5,
        standardize=False,
        max_hopm_iter=100,
        hopm_tol=1e-9,
        n_hopm_starts=5,
        verbose=True,
        copy=True,
        gpu=False,
        **kwargs
    ):
        self.n_components_x = n_components_x
        self.n_components_y = n_components_y
        self.centre = centre
        self.scale = scale
        self.sparse = sparse
        self.eta_x = eta_x
        self.eta_y = eta_y
        self.objective = objective
        self.gamma = gamma
        self.standardize = standardize
        self.max_hopm_iter = max_hopm_iter
        self.hopm_tol = hopm_tol
        self.n_hopm_starts = n_hopm_starts
        self.verbose = verbose
        self.copy = copy
        self.gpu = gpu

        if 'zero_value' in kwargs:
            self.zero_value = kwargs.pop('zero_value')
        else:
            # Eliminated weights are set to exactly 0: a non-zero sentinel
            # (formerly 1e-8) interacts with std-autoscaling to produce
            # exploding coefficients on near-constant columns, since the
            # rescaling multiplies the sentinel by 1/std (huge for a flat
            # spectral channel). Exact zero removes the variable cleanly.
            self.zero_value = 0.0

    def _rank1_weights(self, Ah, B0, gamma_eff, xp):
        """
        Rank-1 weight vector for the primary (deflated) block Ah
        against the fixed block B0: the leading singular vector of the
        cross-covariance Ah'B0/n for the covariance objective
        (gamma_eff = 0), the HOPM direction otherwise. Both deflation
        loops call this with the block roles swapped.

        With `standardize=True` (coskewness-based objectives only) the
        HOPM runs on regularized-whitened copies of both blocks, which
        solves the scale-invariant, unit-score-variance form of the
        objective; the recovered direction is mapped back to the
        original variable space and renormalized.
        """
        n = Ah.shape[0]
        if gamma_eff == 0.0:
            u, _, _ = xp.linalg.svd(xp.dot(Ah.T, B0) / n)
            return u[:, 0].reshape((Ah.shape[1],))
        if getattr(self, "standardize", False):
            Aw, back_a = _whiten_block(Ah, xp)
            Bw, _ = _whiten_block(B0, xp)
            a = _hopm_rank1(
                Aw, Bw, gamma_eff, xp, self.max_hopm_iter, self.hopm_tol,
                int(self.n_hopm_starts)
            )
            w = back_a(a)
            nw = float(xp.linalg.norm(w))
            if nw < _HOPM_DEGENERATE_EPS:
                return a
            return w / nw
        return _hopm_rank1(
            Ah, B0, gamma_eff, xp, self.max_hopm_iter, self.hopm_tol,
            int(self.n_hopm_starts)
        )

    def fit(self, X, Y):
        """
        Fit a Twoblock model.

        Parameters
        ------------

            X : numpy array or Pandas data frame
                Predictor data.

            Y : numpy array or Pandas data frame
                Response data

        Returns
        -------
        twoblock class object containing the estimated parameters.

        """

        if type(X) == ps.core.frame.DataFrame:
            colx = X.columns
            X = X.to_numpy()
        else:
            colx = []
        (n, p) = X.shape
        if type(Y) in [ps.core.frame.DataFrame, ps.core.series.Series]:
            coly = Y.columns
            Y = Y.to_numpy()
        else:
            coly = []
        X = _check_input(X)
        Y = _check_input(Y)
        ny, q = Y.shape
        if ny != n:
            raise (ValueError("Number of cases in X and Y needs to agree"))

        Y = Y.astype("float64")

        if self.n_components_y is None:
            self.n_components_y = self.n_components_x

        # rank(X'X) == rank(X), but computed on X directly the SVD is
        # O(min(n,p)^2 max(n,p)) instead of O(p^3) — orders of magnitude
        # faster for wide (n << p) data such as spectra.
        assert self.n_components_x <= min(
            np.linalg.matrix_rank(X), n - 1
        ), "Number of components cannot exceed covariance rank or number of cases"

        assert self.n_components_y <= min(
            np.linalg.matrix_rank(Y), n - 1
        ), "Number of components cannot exceed covariance rank or number of cases"

        assert self.objective in ("cov", "coskew", "cov+coskew"), \
            "objective must be one of 'cov', 'coskew', 'cov+coskew'"
        assert 0.0 <= self.gamma <= 1.0, "gamma must lie in [0, 1]"
        assert self.n_hopm_starts >= 1, "n_hopm_starts must be at least 1"
        gamma_eff = {"cov": 0.0, "coskew": 1.0}.get(
            self.objective, float(self.gamma)
        )
        if gamma_eff > 0.0 and self.scale == "None" and self.verbose \
                and not self.standardize:
            print(
                "Note: coskewness-based objectives are scale dependent; "
                "consider scale='std' for comparable variables, or "
                "standardize=True for the scale-invariant criterion."
            )

        if self.copy:
            X0 = copy.deepcopy(X)
            Y0 = copy.deepcopy(Y)
        else:
            X0 = X
            Y0 = Y
        if self.copy:
            self.X = X0
            self.Y = Y0

        X0 = X0.astype("float64")
        centring = VersatileScaler(
            center=self.centre, scale=self.scale, trimming=0
        )
        X0 = centring.fit_transform(X0).astype("float64")
        mX = centring.col_loc_
        # Guard the X-block scale: a zero-scale (constant) column would
        # divide-by-0 in the coef rescaling below. _handle_zeros_in_scale
        # swaps any 0 for 1.0 — the column ends up centred-but-unscaled.
        sX = _handle_zeros_in_scale(centring.col_sca_)
        Y0 = centring.fit_transform(Y0).astype("float64")
        my = centring.col_loc_
        sy = centring.col_sca_

        # Select array backend (numpy or cupy)
        xp, xp_linalg = get_array_module(self.gpu)

        # Transfer centered/scaled data to GPU if needed
        X0g = to_xp(X0, xp)
        Y0g = to_xp(Y0, xp)

        x_scores_ = xp.empty((n, self.n_components_x), dtype='float64')
        y_scores_ = xp.empty((n, self.n_components_y), dtype='float64')
        x_weights_ = xp.empty((p, self.n_components_x), dtype='float64')
        y_weights_ = xp.empty((q, self.n_components_y), dtype='float64')
        x_loadings_ = xp.empty((p, self.n_components_x), dtype='float64')
        y_loadings_ = xp.empty((q, self.n_components_y), dtype='float64')
        x_expvar_ = xp.empty(self.n_components_x, dtype='float64')
        y_expvar_ = xp.empty(self.n_components_y, dtype='float64')

        Xh = X0g.copy()
        Yh = Y0g.copy()
        X0var = xp.var(X0g.ravel())
        Y0var = xp.var(Y0g.ravel())
        Xvare = 0
        Yvare = 0

        if self.sparse:
            oldgoodies_x = xp.array([])
            oldgoodies_y = xp.array([])

        for i in range(self.n_components_x):

            x_weights = self._rank1_weights(Xh, Y0g, gamma_eff, xp)
            if self.sparse:
                wh = x_weights / xp.linalg.norm(x_weights)
                goodies_x = abs(wh) - self.eta_x * float(xp.max(abs(wh)))
                wh = xp.multiply(goodies_x, xp.sign(wh))
                goodies_x = xp.where((goodies_x > 0))[0]
                goodies_x = xp.union1d(oldgoodies_x, goodies_x)
                oldgoodies_x = goodies_x
                if len(goodies_x) == 0:
                    colret = None
                    print(
                        "No X variables retained at"
                        + str(i)
                        + "latent variables"
                        + "and eta_x = "
                        + str(self.eta_x)
                        + ", try lower sparsity"
                    )
                    break
                elimvars_x = xp.setdiff1d(xp.arange(p), goodies_x)
                x_weights[elimvars_x] = self.zero_value
            x_scores = xp.dot(Xh, x_weights)
            x_ss = xp.dot(x_scores, x_scores)
            if float(to_numpy(x_ss)) > _LV_DEGENERATE_EPS:
                x_loadings = xp.dot(Xh.T, x_scores) / x_ss
            else:
                # Degenerate component (e.g. score vector collapsed to ~0
                # because a constant column dominated x_weights). Emit
                # zero loadings rather than inf/nan.
                x_loadings = xp.zeros(p, dtype='float64')
            if self.sparse:
                goodies_x = goodies_x.astype(int)
                x_loadings[elimvars_x] = self.zero_value
                X0var = xp.var(X0g[:, goodies_x].ravel())

            scolo = xp.outer(x_scores, x_loadings)
            Xh -= scolo
            Xvare += float(xp.var(scolo.ravel()))

            x_weights_[:, i] = x_weights
            x_scores_[:, i] = x_scores
            x_loadings_[:, i] = x_loadings
            x_expvar_[i] = Xvare / float(X0var)

        for i in range(self.n_components_y):

            y_weights = self._rank1_weights(Yh, X0g, gamma_eff, xp)

            if self.sparse:
                wh = y_weights / xp.linalg.norm(y_weights)
                goodies_y = abs(wh) - self.eta_y * float(xp.max(abs(wh)))
                wh = xp.multiply(goodies_y, xp.sign(wh))
                goodies_y = xp.where((goodies_y > 0))[0]
                goodies_y = xp.union1d(oldgoodies_y, goodies_y)
                oldgoodies_y = goodies_y
                if len(goodies_y) == 0:
                    colret = None
                    print(
                        "No Y variables retained at"
                        + str(i)
                        + "latent variables"
                        + "and eta_y = "
                        + str(self.eta_y)
                        + ", try lower sparsity"
                    )
                    break
                elimvars_y = xp.setdiff1d(xp.arange(q), goodies_y)
                y_weights[elimvars_y] = self.zero_value

            y_scores = xp.dot(Yh, y_weights)
            y_ss = xp.dot(y_scores, y_scores)
            if float(to_numpy(y_ss)) > _LV_DEGENERATE_EPS:
                y_loadings = xp.dot(Yh.T, y_scores) / y_ss
            else:
                # Degenerate Y component — typically a zero-scale
                # (constant) Y column that centred to all-zeros, so its
                # score vector collapsed. Zero loadings, not inf/nan.
                y_loadings = xp.zeros(q, dtype='float64')

            if self.sparse:
                goodies_y = goodies_y.astype(int)
                y_loadings[elimvars_y] = self.zero_value
                Y0var = xp.var(Y0g[:, goodies_y].ravel())

            scolo = xp.outer(y_scores, y_loadings)
            Yh -= scolo
            Yvare += float(xp.var(scolo.ravel()))

            y_weights_[:, i] = y_weights
            y_scores_[:, i] = y_scores
            y_loadings_[:, i] = y_loadings
            y_expvar_[i] = Yvare / float(Y0var)

        wtx = xp.dot(X0g, x_weights_)
        if self.sparse:
            wti = xp_linalg.pinv(xp.dot(wtx.T, wtx))
        else:
            wti = xp.linalg.inv(xp.dot(wtx.T, wtx))
        swg = xp.dot(wtx.T, xp.dot(Y0g, y_weights_))
        coef_scaled = xp.matmul(
            xp.matmul(x_weights_, wti), xp.dot(swg, y_weights_.T)
        )

        if self.centre == "None" and self.scale == "None":
            B_rescaled = coef_scaled
        else:
            B_rescaled = xp.multiply(
                xp.outer(to_xp(sy, xp), xp.divide(1, to_xp(sX, xp))).T,
                coef_scaled
            )

        # Convert back to numpy for sklearn compatibility
        B_rescaled = to_numpy(B_rescaled)
        self.coef_scaled_ = to_numpy(coef_scaled)
        Yp_rescaled = np.matmul(X, B_rescaled)
        if self.centre == "None":
            intercept = 0
        elif self.centre == "mean":
            intercept = np.mean(Y - Yp_rescaled, axis=0)
        else:
            intercept = np.median(Y - Yp_rescaled, axis=0)

        Yfit = Yp_rescaled + intercept
        R = Y - Yfit

        # Convert all fitted arrays back to numpy
        self.x_scores_ = to_numpy(x_scores_)
        self.y_scores_ = to_numpy(y_scores_)
        self.x_weights_ = to_numpy(x_weights_)
        self.y_weights_ = to_numpy(y_weights_)
        self.x_loadings_ = to_numpy(x_loadings_)
        self.y_loadings_ = to_numpy(y_loadings_)
        self.x_expvar_ = to_numpy(x_expvar_)
        self.y_expvar_ = to_numpy(y_expvar_)

        if self.sparse:
            goodies_x = to_numpy(goodies_x)
            goodies_y = to_numpy(goodies_y)
        else:
            goodies_x = np.arange(p)
            goodies_y = np.arange(q)
        if len(colx) > 0:
            colrx = colx[goodies_x]
        else:
            colrx = goodies_x
        if len(coly) > 0:
            colry = coly[goodies_y]
        else:
            colry = goodies_y
            

        setattr(self, "coef_", B_rescaled)
        setattr(self, "intercept_", intercept)
        setattr(self, "fitted_", Yfit)
        setattr(self, "residuals_", R)
        setattr(self, "x_loc_", mX)
        setattr(self, "y_loc_", my)
        setattr(self, "x_sca_", sX)
        setattr(self, "y_sca_", sy)
        setattr(self, "centring_", centring)
        setattr(self, "x_colret_", colrx)
        setattr(self, "y_colret_", colry)
        setattr(self, "x_indret_", goodies_x)
        setattr(self, "y_indret_", goodies_y)
        
        return self

    def predict(self, Xn):
        """
        Predict cases.

        Parameters
        ------------

            Xn : numpy array or data frame
                Input data.

        """
        n, p, Xn = _predict_check_input(Xn)
        if p != self.X.shape[1]:
            raise (
                ValueError(
                    "New data must have same number of columns as the ones the model has been trained with"
                )
            )
        return np.matmul(Xn, self.coef_) + self.intercept_
