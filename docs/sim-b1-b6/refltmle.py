"""Reference (textbook) ICE-LTMLE and IPW for absorbing binary outcome,
categorical treatment J, censoring K (after_treatment order L->A->C->Y).
Logistic regressions via Newton (IRLS), unpenalised."""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize

def _irls(X, y, w=None, iters=50, ridge=1e-8):
    n, p = X.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(p)
    for _ in range(iters):
        eta = X @ b; mu = expit(eta)
        g = X.T @ (w * (y - mu)) - ridge * b
        Hm = (X * (w * mu * (1 - mu))[:, None]).T @ X + ridge * np.eye(p)
        step = np.linalg.solve(Hm, g)
        b += step
        if np.max(np.abs(step)) < 1e-10: break
    return b

def _mnl(X, y, m):
    """multinomial logit vs class 0 via scipy."""
    n, p = X.shape
    Y = np.eye(m)[y]
    def f(theta):
        B = np.concatenate([np.zeros((p, 1)), theta.reshape(p, m - 1)], 1)
        Z = X @ B; Z -= Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1))
        P = np.exp(Z - lse[:, None])
        ll = (Y * Z).sum() - lse.sum()
        grad = X.T @ (Y - P)
        return -ll, -grad[:, 1:].ravel()
    r = minimize(f, np.zeros(p * (m - 1)), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-9})
    B = np.concatenate([np.zeros((p, 1)), r.x.reshape(p, m - 1)], 1)
    def pred(Xn):
        Z = Xn @ B; Z -= Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
    return pred

def oh(x, m):
    return np.eye(m)[x.astype(int)][:, 1:]

def fit_g(W, L, A, C, Y, J, K, true_g=None):
    """pooled multinomial g^A on [1, W, L_t, oh(A_{t-1})], g^C on [1,W,L_t,oh(A_t)].
    returns pA (n,tau,J), pC (n,tau,K)."""
    n, tau = A.shape
    R = np.ones((n, tau)); R[:, 1:] = 1 - Y[:, :-1]
    cens = np.maximum.accumulate(C > 0, axis=1)
    RC = np.ones((n, tau)); RC[:, 1:] = 1 - cens[:, :-1]
    risk = (R * RC) > 0
    Alag = np.zeros((n, tau)); Alag[:, 1:] = A[:, :-1]
    def feats(lag):
        return np.concatenate([np.ones((n * tau, 1)), np.repeat(W, tau, 0), L.reshape(n * tau, -1), oh(lag.ravel(), J)], 1)
    XA = feats(Alag); XC = feats(A)
    m = risk.ravel()
    pa = _mnl(XA[m], A.ravel()[m].astype(int), J)
    pc = _mnl(XC[m], C.ravel()[m].astype(int), K)
    return pa(XA).reshape(n, tau, J), pc(XC).reshape(n, tau, K)

def ltmle(W, L, A, C, Y, gstar, pA, pC, max_weight=100.0, qfeat="markov", target=True):
    """ICE-TMLE, per-time fluctuation eps_t. Returns est, ic, ipw_est"""
    n, tau, J = gstar.shape
    Ai = A.astype(int)
    R = np.ones((n, tau)); R[:, 1:] = 1 - Y[:, :-1]
    cens = (C > 0)
    ratio = np.take_along_axis(gstar, Ai[..., None], -1)[..., 0] / np.take_along_axis(pA, Ai[..., None], -1)[..., 0]
    ratio = ratio * np.where(cens, 0.0, 1.0 / pC[..., 0])
    Hc = np.clip(np.cumprod(ratio, axis=1), 0, max_weight)   # weight for Q_t (through A_t, C_t)
    Vnext = None
    ic = np.zeros(n)
    for t in reversed(range(tau)):
        # outcome for Q_t
        if t == tau - 1:
            ytil = Y[:, t].copy()
        else:
            ytil = np.where(Y[:, t] == 1, 1.0, Vnext)
        fit_rows = (R[:, t] == 1) & (~cens[:, t]) & (np.cumsum(cens, 1)[:, t] == 0)
        def X(a):
            cols = [np.ones(n), W[:, 0], L[:, t, 0]] + list(oh(a, J).T)
            if qfeat == "full":
                for s in range(t):
                    cols += [L[:, s, 0]] + list(oh(A[:, s], J).T)
            return np.stack(cols, 1)
        b = _irls(X(Ai[:, t])[fit_rows], np.clip(ytil[fit_rows], 0, 1))
        lq_obs = np.clip(X(Ai[:, t]) @ b, -15, 15)
        lq_cls = np.stack([np.clip(X(np.full(n, j)) @ b, -15, 15) for j in range(J)], -1)
        eps = 0.0
        if target:
            H = np.where(fit_rows, Hc[:, t], 0.0)
            r = minimize(lambda e: -np.sum(H * (ytil * np.log(expit(lq_obs + e) + 1e-300) + (1 - ytil) * np.log(1 - expit(lq_obs + e) + 1e-300))),
                         0.0, jac=lambda e: np.array([-np.sum(H * (ytil - expit(lq_obs + e)))]), method="BFGS")
            eps = float(r.x[0])
        q_obs = expit(lq_obs + eps)
        V = (expit(lq_cls + eps) * gstar[:, t]).sum(-1)
        H = np.where(fit_rows, Hc[:, t], 0.0)
        ic += H * (ytil - q_obs)
        # V_t defined for subjects at risk at t (R=1, uncensored before t)
        Vnext = np.where(R[:, t] == 1, V, 1.0)
    V0 = Vnext
    est = V0.mean()
    ic = ic + V0 - est
    # IPW (Horvitz-Thompson) at tau-1
    ev = np.where(Y[:, -1] == 1, np.argmax(Y == 1, axis=1), tau - 1)
    w = Hc[np.arange(n), ev]
    ipw = np.mean(w * Y[:, -1])
    # Hajek-type not needed; also IPW of event by time with absorbing Y uses Y at tau-1 weighted by full product? ok
    return est, ic, ipw
