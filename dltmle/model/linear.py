import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .categorical import reference_softmax, onehot_drop_first, check_censoring_timing
from .glm import fit_mlogit, mlogit_loglik
from . import masks


def _copy_coefs(linear: nn.Linear, B: np.ndarray):
    """B (1 + p, m-1) with the intercept in row 0 -> nn.Linear(p, m-1)."""
    with torch.no_grad():
        linear.bias.copy_(torch.tensor(B[0], dtype=linear.bias.dtype))
        linear.weight.copy_(torch.tensor(B[1:].T, dtype=linear.weight.dtype))


def _with_intercept(X):
    return np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)


def _t64(x):
    """float64 CPU tensor copy of an array or tensor."""
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", torch.float64).clone()
    return torch.tensor(np.array(x, float), dtype=torch.float64)


def _np(x):
    return x.detach().double().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, float)


class LinearGModel(nn.Module):
    """Pooled (multinomial) logistic regression baseline for propensities.

    Uses a single shared linear layer across all time steps (pooled over t).
    Treatment enters the features as a one-hot vector without the reference
    class (for J=2 this is the scalar A, i.e. the previous binary model).
    Fitted to the maximum-likelihood estimate by full-batch Newton (IRLS)
    with :meth:`fit_mle`.

    Features
    --------
    - g^A: [W, L_t, onehot(A_{t-1})]  →  P(A_t = j | ...)   (J classes)
    - g^C: [W, L_t, onehot(A_t)]      →  P(C_t = k | ...)   (K categories)
      (``[W, L_t, onehot(A_{t-1})]`` with ``censoring_timing="before_treatment"``)

    Parameters
    ----------
    dim_static : int
    dim_dynamic : int
    n_treatment : int
    n_censoring : int
    censoring_timing : {"after_treatment", "before_treatment"}
    """

    def __init__(self, dim_static: int, dim_dynamic: int,
                 n_treatment: int = 2, n_censoring: int = 2,
                 censoring_timing: str = "after_treatment"):
        super().__init__()
        self.censoring_timing = check_censoring_timing(censoring_timing)
        self.n_treatment = n_treatment
        self.n_censoring = n_censoring
        dim_in = dim_static + dim_dynamic + n_treatment - 1
        self.G_a = nn.Sequential(nn.Linear(dim_in, n_treatment - 1))
        self.G_c = nn.Sequential(nn.Linear(dim_in, n_censoring - 1))
        self.fit_info = None

    def features(self, W, L, A):
        tau = L.shape[1]
        W_exp = W.unsqueeze(1).expand(-1, tau, -1)       # (B, T, dim_static)
        A_oh = onehot_drop_first(A, self.n_treatment).to(L.dtype)
        A_lag = F.pad(A_oh[:, :-1], (0, 0, 1, 0))         # A_{t-1}, zero-pad at t=0
        feat_a = torch.cat([W_exp, L, A_lag], dim=-1)
        if self.censoring_timing == "after_treatment":
            feat_c = torch.cat([W_exp, L, A_oh], dim=-1)
        else:
            feat_c = feat_a
        return feat_a, feat_c

    def forward(
        self,
        W: torch.Tensor,
        L: torch.Tensor,
        A: torch.Tensor,
    ):
        """
        Parameters
        ----------
        W : (B, dim_static)
        L : (B, T, dim_dynamic)
        A : (B, T, 1)  class indices

        Returns
        -------
        p_A : (B, T, J)
        p_C : (B, T, K)
        """
        feat_a, feat_c = self.features(W, L, A)
        return reference_softmax(self.G_a(feat_a)), reference_softmax(self.G_c(feat_c))

    def fit_mle(self, W, L, A, C, Y, max_iter: int = 100, tol: float = 1e-10):
        """Fit g^A and g^C to the MLE on the at-risk person-time (same risk
        sets as the deep model's likelihood).  Arrays: W (n, p), L (n, tau,
        q), A / C / Y (n, tau, 1).  Returns and stores ``fit_info``."""
        W, L, A = (_t64(x) for x in (W, L, A))
        C_, Y_ = _np(C)[..., 0], _np(Y)[..., 0]
        A_i = A[..., 0].long().numpy()
        C_i = C_.astype(int)
        risk = (masks.no_event_before(Y_) * masks.uncens_before(C_)) > 0
        risk_A = risk if self.censoring_timing == "after_treatment" else risk & (C_i == 0)
        feat_a, feat_c = (f.numpy() for f in self.features(W, L, A))
        info = {}
        for name, head, feat, y, m, mask in (
            ("G_a", self.G_a[0], feat_a, A_i, self.n_treatment, risk_A),
            ("G_c", self.G_c[0], feat_c, C_i, self.n_censoring, risk),
        ):
            X = _with_intercept(feat[mask])
            Ymat = np.eye(m)[y[mask]]
            B, inf = fit_mlogit(X, Ymat, max_iter=max_iter, tol=tol)
            _copy_coefs(head, B)
            inf["n_rows"] = int(mask.sum())
            inf["nll_per_row"] = -mlogit_loglik(X, Ymat, np.ones(len(X)), B) / max(len(X), 1)
            info[name] = inf
        self.fit_info = info
        return info


class LinearQModel(nn.Module):
    """Pooled logistic regression baseline for Q-function estimation.

    One shared linear layer across time steps with time-point indicators
    (intercept per t), fitted by fitted-Q iteration: the pseudo-outcomes
    ``V_{t+1}`` are recomputed from the current coefficients and the
    weighted (quasi-binomial) logistic regression is solved to the MLE by
    Newton until the coefficients stop changing (:meth:`fit_fqi`).

    Features
    --------
    - Q: [W, L_t, onehot(A_t), onehot(t) (without t=0)]  →  E[Y | ...]

    Parameters
    ----------
    dim_static : int
    dim_dynamic : int
    n_treatment : int
    tau : int, optional
        Number of time points; adds ``tau - 1`` time indicators.  ``None``
        (default, legacy) means no time features.
    """

    def __init__(self, dim_static: int, dim_dynamic: int, n_treatment: int = 2,
                 tau: int = None):
        super().__init__()
        self.n_treatment = n_treatment
        self.tau = tau
        n_time = (tau - 1) if tau else 0
        dim_in = dim_static + dim_dynamic + n_treatment - 1 + n_time
        self.head = nn.Sequential(nn.Linear(dim_in, 1), nn.Sigmoid())
        self.fit_info = None

    def _time_features(self, B, T, dtype, device):
        if not self.tau:
            return torch.zeros(B, T, 0, dtype=dtype, device=device)
        if T > self.tau:
            raise ValueError(f"LinearQModel was built for tau={self.tau}, got {T} time points")
        eye = torch.eye(self.tau, dtype=dtype, device=device)[:T, 1:]
        return eye.unsqueeze(0).expand(B, -1, -1)

    def features(self, W, L, a_onehot):
        """a_onehot : (B, T, J-1) treatment one-hot without the reference."""
        B, T = L.shape[0], L.shape[1]
        W_exp = W.unsqueeze(1).expand(-1, T, -1)
        return torch.cat([W_exp, L, a_onehot, self._time_features(B, T, L.dtype, L.device)], dim=-1)

    def _class_onehots(self, B, T, dtype, device):
        J = self.n_treatment
        out = []
        for j in range(J):
            oh = torch.zeros(B, T, J - 1, dtype=dtype, device=device)
            if j > 0:
                oh[..., j - 1] = 1
            out.append(oh)
        return out

    def forward(
        self,
        W: torch.Tensor,
        L: torch.Tensor,
        A: torch.Tensor,
    ):
        """
        Parameters
        ----------
        W : (B, dim_static)
        L : (B, T, dim_dynamic)
        A : (B, T, 1)  observed treatment class index

        Returns
        -------
        logit_Q     : (B, T, 1)  logit Q under observed A
        logit_V_cls : (B, T, J)  logit Q under each class (detached)
        """
        B, tau = L.shape[0], L.shape[1]
        J = self.n_treatment

        def _logit(feat):
            p = self.head(feat).clamp(1e-6, 1 - 1e-6)
            return torch.logit(p)

        A_oh = onehot_drop_first(A, J).to(L.dtype)
        logit_Q = _logit(self.features(W, L, A_oh))

        with torch.no_grad():
            cls = [_logit(self.features(W, L, oh))
                   for oh in self._class_onehots(B, tau, L.dtype, L.device)]
            logit_V_cls = torch.cat(cls, dim=-1)       # (B, T, J)

        return logit_Q, logit_V_cls

    def fit_fqi(self, W, L, A, C, Y, gstar, max_iter: int = 200, tol: float = 1e-8,
                newton_max_iter: int = 100):
        """Fitted-Q iteration to the fixed point of the Q-learning equations

            Q_t(H_t, A_t) ≈ Ỹ_t,  Ỹ_t = 1 if Y_t = 1, else V_{t+1} (t < tau-1),
            Ỹ_{tau-1} = Y_{tau-1},  V_t = sum_a g*(a|H_t) Q_t(H_t, a),

        over rows with no event before t and uncensored through C_t (same
        risk set as the deep Q loss).  Each iteration solves the pooled
        weighted logistic regression exactly (Newton).  Returns ``fit_info``.
        """
        W, L, A = (_t64(x) for x in (W, L, A))
        gs = _np(gstar)
        Y_ = masks.ever(_np(Y)[..., 0])
        C_ = _np(C)[..., 0]
        n, tau = Y_.shape
        J = self.n_treatment
        rows = (masks.no_event_before(Y_) * masks.uncens_through(C_)) > 0
        X_obs = self.features(W, L, onehot_drop_first(A, J).to(torch.float64)).numpy()
        X_cls = np.stack([self.features(W, L, oh).numpy()
                          for oh in self._class_onehots(n, tau, torch.float64, "cpu")], axis=2)
        X_obs = np.concatenate([np.ones(X_obs.shape[:-1] + (1,)), X_obs], -1)   # (n, T, 1+p)
        X_cls = np.concatenate([np.ones(X_cls.shape[:-1] + (1,)), X_cls], -1)   # (n, T, J, 1+p)
        Xr = X_obs[rows]

        b = np.zeros(X_obs.shape[-1])
        hist, converged, it = [], False, 0
        for it in range(1, max_iter + 1):
            V = (gs * (1 / (1 + np.exp(-(X_cls @ b))))).sum(-1)               # (n, T)
            ytil = np.empty((n, tau))
            ytil[:, -1] = Y_[:, -1]
            ytil[:, :-1] = np.where(Y_[:, :-1] == 1, 1.0, V[:, 1:])
            y = ytil[rows]
            B, inf = fit_mlogit(Xr, np.stack([1 - y, y], 1), B0=b[:, None],
                                max_iter=newton_max_iter)
            b_new = B[:, 0]
            delta = float(np.abs(b_new - b).max())
            hist.append(-inf["loglik"] / max(len(y), 1))
            b = b_new
            if delta < tol:
                converged = True
                break
        _copy_coefs(self.head[0], b[:, None])
        self.fit_info = {"n_iter": int(it), "converged": bool(converged), "last_delta": delta,
                         "score_max": inf["score_max"], "n_rows": int(rows.sum()),
                         "loss_history": hist}
        return self.fit_info
