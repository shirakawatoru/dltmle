"""Textbook reference implementations used by the correctness tests.

* :func:`fit_g` — pooled multinomial logit g^A on [1, W, L_t, onehot(A_{t-1})]
  and g^C on [1, W, L_t, onehot(A_t)] (after_treatment order), fitted by
  scipy L-BFGS (independent of the package's Newton solver).
* :func:`ice_ltmle` — ICE-TMLE (iterated conditional expectations) with
  time-specific Q regressions [1, W, L_t, onehot(A_t)] and a time-specific
  fluctuation eps_t, cumulative weights clipped at ``max_weight``.

Adapted from the independent review's ``exp/refltmle.py``; written for
absorbing binary Y, categorical A (J) and C (K, 0 = uncensored).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _irls(X, y, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = expit(X @ b)
        g = X.T @ (y - mu) - 1e-8 * b
        H = (X * (mu * (1 - mu))[:, None]).T @ X + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def mnl(X, y, m):
    """Multinomial logit vs class 0 by L-BFGS; returns a predict function."""
    n, p = X.shape
    Y = np.eye(m)[y]

    def f(theta):
        B = np.concatenate([np.zeros((p, 1)), theta.reshape(p, m - 1)], 1)
        Z = X @ B
        Z -= Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1))
        P = np.exp(Z - lse[:, None])
        return -((Y * Z).sum() - lse.sum()), -(X.T @ (Y - P))[:, 1:].ravel()

    r = minimize(f, np.zeros(p * (m - 1)), jac=True, method="L-BFGS-B",
                 options={"maxiter": 5000, "gtol": 1e-10, "ftol": 1e-15})
    B = np.concatenate([np.zeros((p, 1)), r.x.reshape(p, m - 1)], 1)

    def pred(Xn):
        Z = Xn @ B
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(1, keepdims=True)
    return pred


def _oh(x, m):
    return np.eye(m)[x.astype(int)][:, 1:]


def fit_g(W, L, A, C, Y, J, K):
    """A, C, Y: (n, tau).  Returns pA (n, tau, J), pC (n, tau, K)."""
    n, tau = A.shape
    alive = np.ones((n, tau)); alive[:, 1:] = 1 - np.maximum.accumulate(Y, 1)[:, :-1]
    cens = np.maximum.accumulate(C > 0, axis=1)
    unc = np.ones((n, tau)); unc[:, 1:] = 1 - cens[:, :-1]
    risk = ((alive * unc) > 0).ravel()
    Alag = np.zeros((n, tau)); Alag[:, 1:] = A[:, :-1]

    def feats(a):
        return np.concatenate([np.ones((n * tau, 1)), np.repeat(W, tau, 0),
                               L.reshape(n * tau, -1), _oh(a.ravel(), J)], 1)
    XA, XC = feats(Alag), feats(A)
    pa = mnl(XA[risk], A.ravel()[risk].astype(int), J)
    pc = mnl(XC[risk], C.ravel()[risk].astype(int), K)
    return pa(XA).reshape(n, tau, J), pc(XC).reshape(n, tau, K)


def ice_ltmle(W, L, A, C, Y, gstar, pA, pC, max_weight=100.0):
    """Returns (est, ic)."""
    n, tau, J = gstar.shape
    Ai = A.astype(int)
    Yev = np.maximum.accumulate(Y, 1)
    alive = np.ones((n, tau)); alive[:, 1:] = 1 - Yev[:, :-1]
    cens_ever = np.maximum.accumulate(C > 0, axis=1)
    ratio = (np.take_along_axis(gstar, Ai[..., None], -1)[..., 0]
             / np.take_along_axis(pA, Ai[..., None], -1)[..., 0])
    ratio = ratio * np.where(C > 0, 0.0, 1.0 / pC[..., 0])
    Hc = np.clip(np.cumprod(ratio, axis=1), 0, max_weight)
    ic = np.zeros(n)
    Vnext = None
    for t in reversed(range(tau)):
        ytil = Yev[:, t].copy() if t == tau - 1 else np.where(Yev[:, t] == 1, 1.0, Vnext)
        rows = (alive[:, t] == 1) & (~cens_ever[:, t])

        def X(a):
            return np.column_stack([np.ones(n), W, L[:, t], _oh(a, J)])
        b = _irls(X(Ai[:, t])[rows], ytil[rows])
        lq_obs = np.clip(X(Ai[:, t]) @ b, -15, 15)
        lq_cls = np.stack([np.clip(X(np.full(n, j)) @ b, -15, 15) for j in range(J)], -1)
        H = np.where(rows, Hc[:, t], 0.0)
        r = minimize(lambda e: -np.sum(H * (ytil * np.log(expit(lq_obs + e) + 1e-300)
                                          + (1 - ytil) * np.log(1 - expit(lq_obs + e) + 1e-300))),
                     np.zeros(1), jac=lambda e: np.array([-np.sum(H * (ytil - expit(lq_obs + e)))]),
                     method="BFGS", options={"gtol": 1e-10})
        eps = float(r.x[0])
        V = (expit(lq_cls + eps) * gstar[:, t]).sum(-1)
        ic += H * (ytil - expit(lq_obs + eps))
        Vnext = np.where(alive[:, t] == 1, V, 1.0)
    est = Vnext.mean()
    return est, ic + Vnext - est


def pooled_tmle(W, L, A, C, Y, gstar, pA, pC, max_weight=100.0, fqi_iter=500):
    """Same estimator as dltmle's linear baseline, written independently:
    pooled Q on [1, W, L_t, onehot(A_t), onehot(t)[1:]] fitted by fitted-Q
    iteration, then a single time-common fluctuation eps solving
    sum_{i,t} H_it (Ytil_it(eps) - Q_it(eps)) = 0 with V recomputed under eps.
    Returns (est, ic, eps)."""
    from scipy.optimize import brentq
    n, tau, J = gstar.shape
    Ai = A.astype(int)
    Yev = np.maximum.accumulate(Y, 1)
    alive = np.ones((n, tau)); alive[:, 1:] = 1 - Yev[:, :-1]
    rows = (alive == 1) & (np.maximum.accumulate(C > 0, axis=1) == 0)
    tind = np.broadcast_to(np.eye(tau)[None, :, 1:], (n, tau, tau - 1))
    base = np.concatenate([np.ones((n, tau, 1)), np.repeat(W[:, None], tau, 1), L], -1)

    def X(a):                                   # a: (n, tau) class codes
        return np.concatenate([base, np.eye(J)[a][..., 1:], tind], -1)
    Xo = X(Ai)
    Xc = np.stack([X(np.full((n, tau), j)) for j in range(J)], 2)

    def ytil_of(lq_cls_shift):
        V = (expit(lq_cls_shift) * gstar).sum(-1)
        yt = np.empty((n, tau)); yt[:, -1] = Yev[:, -1]
        yt[:, :-1] = np.where(Yev[:, :-1] == 1, 1.0, V[:, 1:])
        return yt, V

    b = np.zeros(Xo.shape[-1])
    for _ in range(fqi_iter):
        yt, _ = ytil_of(Xc @ b)
        b_new = _irls_frac(Xo[rows], yt[rows], b)
        if np.abs(b_new - b).max() < 1e-11:
            b = b_new
            break
        b = b_new
    ratio = (np.take_along_axis(gstar, Ai[..., None], -1)[..., 0]
             / np.take_along_axis(pA, Ai[..., None], -1)[..., 0])
    ratio = ratio * np.where(C > 0, 0.0, 1.0 / pC[..., 0])
    H = alive * np.clip(np.cumprod(ratio, axis=1), 0, max_weight)
    lq, lc = Xo @ b, Xc @ b

    def score(e):
        yt, _ = ytil_of(lc + e)
        return (H * (yt - expit(lq + e))).sum()
    eps = brentq(score, -30, 30, xtol=1e-14)
    yt, V = ytil_of(lc + eps)
    est = V[:, 0].mean()
    ic = V[:, 0] - est + (H * (yt - expit(lq + eps))).sum(1)
    return est, ic, eps


def _irls_frac(X, y, b0, iters=100):
    b = b0.copy()
    for _ in range(iters):
        mu = expit(X @ b)
        g = X.T @ (y - mu)
        Hm = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(Hm + 1e-10 * np.eye(len(b)), g)
        b += step
        if np.abs(step).max() < 1e-13:
            break
    return b
