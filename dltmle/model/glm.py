"""Full-batch Newton (IRLS) solver for weighted multinomial logistic
regression with reference class 0.

Used to fit the linear baseline nuisance models to the (essentially
unpenalised) maximum-likelihood estimate.  ``m = 2`` is ordinary logistic
regression; outcome rows may be class probabilities (fractional outcomes),
which gives the quasi-binomial fit needed for Q-learning targets.
"""
import numpy as np


def _softmax_ref(Z):
    """(N, m-1) logits vs class 0 -> (N, m) probabilities."""
    Zf = np.concatenate([np.zeros((Z.shape[0], 1)), Z], axis=1)
    Zf -= Zf.max(axis=1, keepdims=True)
    P = np.exp(Zf)
    return P / P.sum(axis=1, keepdims=True)


def mlogit_loglik(X, Ymat, w, B, ridge=0.0):
    P = _softmax_ref(X @ B)
    return float((w[:, None] * Ymat * np.log(np.clip(P, 1e-300, None))).sum()
                 - 0.5 * ridge * (B ** 2).sum())


def mlogit_score(X, Ymat, w, B, ridge=0.0):
    """Gradient of the weighted log-likelihood, shape (p, m-1)."""
    P = _softmax_ref(X @ B)
    return X.T @ (w[:, None] * (Ymat - P))[:, 1:] - ridge * B


def fit_mlogit(X, Ymat, w=None, B0=None, ridge=1e-8, max_iter=100, tol=1e-10):
    """Weighted multinomial logit by damped Newton.

    Parameters
    ----------
    X : (N, p) design (include an intercept column yourself)
    Ymat : (N, m) outcome class probabilities (one-hot or fractional)
    w : (N,) non-negative weights (default 1)
    B0 : (p, m-1) warm start
    ridge : tiny L2 penalty for numerical stability (keeps the solution
        finite under separation; negligible otherwise)
    tol : convergence when ``max |score| / sum(w) < tol`` or the Newton
        step is below ``1e-12`` in max-norm

    Returns
    -------
    B : (p, m-1), info : dict(n_iter, converged, score_max, loglik)
    """
    X = np.asarray(X, float)
    Ymat = np.asarray(Ymat, float)
    N, p = X.shape
    m = Ymat.shape[1]
    w = np.ones(N) if w is None else np.asarray(w, float)
    keep = w > 0
    X, Ymat, w = X[keep], Ymat[keep], w[keep]
    sw = max(w.sum(), 1e-300)
    B = np.zeros((p, m - 1)) if B0 is None else np.array(B0, float, copy=True)
    k = m - 1
    ll = mlogit_loglik(X, Ymat, w, B, ridge)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        P = _softmax_ref(X @ B)
        G = X.T @ (w[:, None] * (Ymat - P))[:, 1:] - ridge * B         # (p, k)
        if np.abs(G).max() / sw < tol:
            converged = True
            it -= 1
            break
        Pk = P[:, 1:]
        H = np.empty((p * k, p * k))
        for a in range(k):
            for b in range(a, k):
                d = w * Pk[:, a] * ((a == b) - Pk[:, b])
                blk = (X * d[:, None]).T @ X
                H[a * p:(a + 1) * p, b * p:(b + 1) * p] = blk
                H[b * p:(b + 1) * p, a * p:(a + 1) * p] = blk
        H += ridge * np.eye(p * k)
        g = G.T.reshape(-1)                                  # class-major
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        step = step.reshape(k, p).T
        # backtracking line search on the (penalised) log-likelihood
        t = 1.0
        while True:
            B_new = B + t * step
            ll_new = mlogit_loglik(X, Ymat, w, B_new, ridge)
            if ll_new >= ll - 1e-12 * abs(ll) or t < 1e-8:
                break
            t *= 0.5
        B, ll = B_new, ll_new
        if np.abs(t * step).max() < 1e-12:
            converged = True
            break
    score = mlogit_score(X, Ymat, w, B, ridge)
    return B, {"n_iter": int(it), "converged": bool(converged),
               "score_max": float(np.abs(score).max() / sw), "loglik": ll}
