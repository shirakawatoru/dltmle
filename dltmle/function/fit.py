import os
import datetime
import warnings

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

import numpy as np
from scipy.special import expit
from tqdm import tqdm

from ..model.dltmle import DeepLTMLE
from ..model.q_model import QModel
from ..model.linear import LinearGModel, LinearQModel
from ..model.categorical import categorical_nll, mix_logits, check_censoring_timing
from ..model import masks
from ..intervention import resolve_intervention
from ..ral import RALEstimate
from ..utils import (
    seed_everything, deterministic_mode, resolve_device,
    get_cosine_schedule_with_warmup,
)


DEFAULT_HPARAMS = {
    "dim_model":     32,
    "num_layers":    2,
    "nhead":         4,
    "dim_feedforward": None,
    "dropout":       0.1,
    "learning_rate": 1e-3,
    "alpha":         1.0,
    "beta":          1.0,
    "ema_decay":     0.99,
    "max_epochs":    50,
    "batch_size":    256,
    "warmup_ratio":  0.05,
    "max_weight":    100.0,
    "init_bias":     False,
}

DEFAULT_LINEAR_HPARAMS = {
    # the linear baseline is fitted to the MLE by full-batch Newton / IRLS
    # (g) and fitted-Q iteration with an exact Newton solve per iteration (Q);
    # SGD-era keys (learning_rate, max_epochs, ...) are accepted and ignored
    "batch_size":      256,      # prediction batch size only
    "max_weight":      100.0,
    "newton_max_iter": 100,
    "newton_tol":      1e-10,
    "fqi_max_iter":    200,
    "fqi_tol":         1e-8,
}

ESTIMATORS = ("dltmle", "linear")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DatasetWLACYa(Dataset):
    """Panel dataset.  ``gstar`` is the (n, tau, J) intervention probability
    array (see :mod:`dltmle.intervention`)."""

    def __init__(self, W, L, A, C, Y, gstar, dtype=torch.float32):
        self.W = torch.tensor(W, dtype=dtype)
        self.L = torch.tensor(L, dtype=dtype)
        self.A = torch.tensor(A, dtype=dtype)
        self.C = torch.tensor(C, dtype=dtype)
        self.Y = torch.tensor(Y, dtype=dtype)
        self.gstar = torch.tensor(gstar, dtype=dtype)

        self.dim_static  = W.shape[1]
        self.dim_dynamic = L.shape[2]
        self.tau         = L.shape[1]

    def __len__(self):
        return self.W.shape[0]

    def __getitem__(self, index):
        return {
            "W": self.W[index],
            "L": self.L[index],
            "A": self.A[index],
            "C": self.C[index],
            "Y": self.Y[index],
            "gstar": self.gstar[index],
        }

    def view(self, h: int, gstar: torch.Tensor) -> "DatasetWLACYa":
        """Zero-copy view truncated to the first ``h`` time points with
        intervention ``gstar`` (n, tau, J) — avoids duplicating the panel
        for every (intervention, horizon) job."""
        v = DatasetWLACYa.__new__(DatasetWLACYa)
        v.W = self.W
        v.L, v.A, v.C, v.Y = (x[:, :h] for x in (self.L, self.A, self.C, self.Y))
        v.gstar = gstar[:, :h]
        v.dim_static, v.dim_dynamic, v.tau = self.dim_static, self.dim_dynamic, h
        return v


class BatchLoader:
    """Minimal in-memory batch loader over a :class:`DatasetWLACYa`.

    Slices whole batches from the stored tensors instead of collating
    individual samples (``torch.utils.data.DataLoader`` with per-item
    ``__getitem__`` dominates runtime for large n).  It consumes the global
    torch RNG exactly like ``DataLoader(shuffle=...)`` with the default
    ``RandomSampler`` (one base-seed draw per epoch, then one sampler-seed
    draw when shuffling), so results are identical to the DataLoader-based
    implementation for a fixed seed.
    """

    def __init__(self, dataset, batch_size: int, shuffle: bool = False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self._keys = ("W", "L", "A", "C", "Y", "gstar")

    def __len__(self):
        n = len(self.dataset)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        torch.empty((), dtype=torch.int64).random_()        # DataLoader base seed
        if self.shuffle:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            gen = torch.Generator()
            gen.manual_seed(seed)
            idx = torch.randperm(n, generator=gen)
        else:
            idx = None
        tensors = {k: getattr(self.dataset, k) for k in self._keys}
        for i in range(0, n, self.batch_size):
            if idx is None:
                yield {k: t[i:i + self.batch_size] for k, t in tensors.items()}
            else:
                b = idx[i:i + self.batch_size]
                yield {k: t[b] for k, t in tensors.items()}


# ---------------------------------------------------------------------------
# Loss helpers  (separate G / Q passes)
# ---------------------------------------------------------------------------

def _at_risk(C, Y):
    """No event before t ``R(t)`` and not censored before t ``R_C(t)``
    (both cummax-based, see :mod:`dltmle.model.masks`)."""
    return masks.no_event_before(Y), masks.uncens_before(C)


def _g_loss_parts(p_A, p_C, batch, censoring_timing: str = "after_treatment"):
    A, C, Y = batch["A"], batch["C"], batch["Y"]
    R, R_C = _at_risk(C, Y)
    # with C_t before A_t, A_t is not observed on the censoring row itself
    R_A = R_C if censoring_timing == "after_treatment" else R_C * (C == 0).to(C.dtype)
    loss_G_a = (R * R_A * categorical_nll(p_A, A)).sum(dim=1).mean()
    loss_G_c = (R * R_C * categorical_nll(p_C, C)).sum(dim=1).mean()
    return loss_G_a, loss_G_c


def _g_loss(p_A, p_C, batch, alpha: float = 1.0, beta: float = 1.0,
            censoring_timing: str = "after_treatment"):
    """Multinomial log-likelihood of treatment (J classes) and censoring
    (K categories) over at-risk, not-yet-censored person-time."""
    loss_G_a, loss_G_c = _g_loss_parts(p_A, p_C, batch, censoring_timing)
    return alpha * loss_G_a + beta * loss_G_c


def _q_loss(logit_Q, logit_V, batch):
    """Q-learning loss: Q(t) ≈ V_set(t+1).

    ``logit_V`` is the target-network value under the intervention,
    ``V(t) = sum_a g*(a|H_t) Q_t(a)`` (see :func:`mix_logits`).
    V_set(t) = 1 if an event occurred before t (absorption), V(t) otherwise.
    V_set(tau) = Y(tau-1) (terminal boundary).

    Rows enter the loss if no event occurred before t and the subject is
    uncensored through C_t (same cummax-based risk sets as :func:`_g_loss`).
    """
    C, Y = batch["C"], batch["Y"]
    bce = nn.BCELoss(reduction="none")

    R = masks.no_event_before(Y)
    uncens = masks.uncens_through(C)
    Y_ever = masks.ever(Y)

    Q = torch.sigmoid(logit_Q)                                # (B, tau, 1)
    V = torch.sigmoid(logit_V.detach())                       # (B, tau, 1)

    V_absorbed = torch.cat([
        V[:, :1],
        torch.where(Y_ever[:, :-1] == 1, torch.ones_like(V[:, 1:]), V[:, 1:]),
    ], dim=1)   # (B, tau, 1)

    V_target = torch.cat([V_absorbed[:, 1:], Y_ever[:, -1:]], dim=1)   # (B, tau, 1)

    return (R * uncens * bce(Q, V_target)).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# Predict helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    results = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        results.append({k: v.cpu() for k, v in out.items()})
        results[-1]["Y"] = batch["Y"].cpu()
        results[-1]["A"] = batch["A"].cpu()
        results[-1]["C"] = batch["C"].cpu()
    return results


# ---------------------------------------------------------------------------
# Core training loop (shared by all estimators)
# ---------------------------------------------------------------------------

def _train_loop(
    g_model,
    q_model,
    loader,
    hparams: dict,
    device,
    log_dir: str = None,
    verbose: bool = True,
):
    """Train ``g_model`` and/or ``q_model`` (either may be ``None``).

    When both are given, the G step and the Q step alternate on the same
    batch (the original joint schedule).  Returns a per-epoch loss history
    (column-oriented dict).
    """
    models = [m for m in (g_model, q_model) if m is not None]
    for m in models:
        m.to(device)

    max_epochs  = hparams["max_epochs"]
    total_steps = len(loader) * max_epochs
    warmup      = int(total_steps * hparams.get("warmup_ratio", 0.05))

    if g_model is not None:
        opt_g = Adam(g_model.parameters(), lr=hparams["learning_rate"])
    if q_model is not None:
        opt_q = Adam(q_model.parameters(), lr=hparams["learning_rate"])
    if g_model is not None:
        sched_g = get_cosine_schedule_with_warmup(opt_g, warmup, total_steps)
    if q_model is not None:
        sched_q = get_cosine_schedule_with_warmup(opt_q, warmup, total_steps)

    alpha = hparams.get("alpha", 1.0)
    beta  = hparams.get("beta",  1.0)
    timing = getattr(g_model, "censoring_timing", "after_treatment")

    writer = None
    if log_dir is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=log_dir)
        except ImportError:
            pass

    history = {"epoch": [], "loss_G_a": [], "loss_G_c": [], "loss_Q": []}

    global_step = 0
    for epoch in tqdm(range(max_epochs), desc="Training", disable=not verbose):
        for m in models:
            m.train()

        sums = torch.zeros(3, device=device)
        n_batches = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            # --- G step ---
            if g_model is not None:
                p_A, p_C = g_model(batch["W"], batch["L"], batch["A"])
                loss_G_a, loss_G_c = _g_loss_parts(p_A, p_C, batch, timing)
                loss_g = alpha * loss_G_a + beta * loss_G_c
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()
                sched_g.step()
                sums[0] += loss_G_a.detach()
                sums[1] += loss_G_c.detach()

            # --- Q step ---
            if q_model is not None:
                logit_Q, logit_V_cls = q_model(batch["W"], batch["L"], batch["A"])
                logit_V = mix_logits(logit_V_cls, batch["gstar"])
                loss_q = _q_loss(logit_Q, logit_V, batch)
                opt_q.zero_grad()
                loss_q.backward()
                opt_q.step()
                sched_q.step()
                sums[2] += loss_q.detach()

                # EMA update (only for transformer-based QModel; linear has no EMA)
                if hasattr(q_model, "update_ema"):
                    q_model.update_ema()

            if writer is not None:
                if g_model is not None:
                    writer.add_scalar("train/loss_G", loss_g.item(), global_step)
                if q_model is not None:
                    writer.add_scalar("train/loss_Q", loss_q.item(), global_step)
            global_step += 1
            n_batches += 1

        means = (sums / max(n_batches, 1)).tolist()
        history["epoch"].append(epoch)
        history["loss_G_a"].append(means[0] if g_model is not None else None)
        history["loss_G_c"].append(means[1] if g_model is not None else None)
        history["loss_Q"].append(means[2] if q_model is not None else None)

    if writer is not None:
        writer.close()

    return history


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _as_panel(W, L, A, C, Y):
    W = np.asarray(W, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    if L.ndim == 2:
        L = L[:, :, None]
    A, C, Y = [x[:, :, None] if x.ndim == 2 else x for x in (A, C, Y)]
    n, tau = L.shape[0], L.shape[1]
    for name, x in (("W", W), ("A", A), ("C", C), ("Y", Y)):
        if x.shape[0] != n:
            raise ValueError(f"{name} has {x.shape[0]} rows, expected n = {n}")
    for name, x in (("A", A), ("C", C), ("Y", Y)):
        if x.shape != (n, tau, 1):
            raise ValueError(f"{name} must have shape (n, tau[, 1]) = {(n, tau, 1)}, got {x.shape}")
    for name, x in (("W", W), ("L", L), ("A", A), ("C", C), ("Y", Y)):
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{name} contains NaN / inf")
    for name, x in (("A", A), ("C", C)):
        if np.any(x < 0) or not np.all(np.equal(np.mod(x, 1), 0)):
            raise ValueError(f"{name} must contain non-negative integer class codes")
    if not np.all(np.isin(Y, (0, 1))):
        raise ValueError("Y must be binary (0/1)")
    _check_absorbing(C[..., 0], Y[..., 0])
    return W, L, A, C, Y


def _check_absorbing(C, Y):
    """Validate the absorbing coding of ``Y`` and ``C`` (n, tau).

    * ``Y`` must be non-decreasing in t (1 from the event interval onwards);
    * ``1(C > 0)`` must be non-decreasing in t (censoring is absorbing);
    * censoring must not occur at or before the event interval (the outcome
      is unobserved from the censoring row on, so ``Y = 1`` on or after a
      censoring row is contradictory).

    Invalid data raise instead of being silently repaired: an event-interval
    -only ``Y`` (1 at the event, 0 afterwards) would otherwise put post-event
    rows back into the risk set and change the estimate.  :func:`~dltmle.
    data.long_to_panel` produces valid panels; for arrays coded with
    event-only indicators use ``np.maximum.accumulate(Y, axis=1)``.
    """
    def _ids(mask):
        return np.flatnonzero(mask)[:5].tolist()

    bad = np.any(np.diff(Y, axis=1) < 0, axis=1)
    if bad.any():
        raise ValueError(
            f"Y must be absorbing (non-decreasing over time: 1 from the event interval "
            f"onwards); {int(bad.sum())} subjects violate this (row indices {_ids(bad)}). "
            "If Y marks only the event interval, pass np.maximum.accumulate(Y, axis=1).")
    cens = C > 0
    bad = np.any(np.diff(cens.astype(np.int8), axis=1) < 0, axis=1)
    if bad.any():
        raise ValueError(
            f"censoring must be absorbing (C > 0 from the censoring interval onwards); "
            f"{int(bad.sum())} subjects violate this (row indices {_ids(bad)}). "
            "If C marks only the censoring interval, carry the code forward.")
    tau = Y.shape[1]
    first_y = np.where(Y.any(axis=1), Y.argmax(axis=1), tau)
    first_c = np.where(cens.any(axis=1), cens.argmax(axis=1), tau)
    bad = (first_c <= first_y) & (first_y < tau)
    if bad.any():
        raise ValueError(
            f"Y = 1 on or after a censoring row (C > 0) for {int(bad.sum())} subjects "
            f"(row indices {_ids(bad)}); the outcome is unobserved once censored — set "
            "Y = 0 from the censoring row on, or C = 0 if the event was observed.")


def _n_classes(x, given, name):
    observed = int(x.max()) + 1 if x.size else 1
    if given is None:
        return max(observed, 2)
    given = int(given)
    if given < 2:
        raise ValueError(f"{name} must be >= 2")
    if observed > given:
        raise ValueError(f"{name}={given} but data contain class {observed - 1}")
    return given


# hparam names used before v0.1 (Lightning implementation); no longer read
_LEGACY_HPARAMS = {
    "dim_emb": "dim_model", "dim_emb_time": "dim_model",
    "dim_emb_type": "dim_model", "hidden_size": "dim_feedforward",
}


def _warn_unknown_hparams(keys, stacklevel=3):
    """Warn about deep-estimator hparam keys that are not used (they would
    otherwise be silently ignored and the defaults used instead)."""
    unknown = [k for k in keys
               if k not in DEFAULT_HPARAMS and k not in ("n_treatment", "n_censoring")]
    if not unknown:
        return
    hints = [f"{k} -> {_LEGACY_HPARAMS[k]}" for k in unknown if k in _LEGACY_HPARAMS]
    msg = f"unknown hparams ignored: {sorted(unknown)}"
    if hints:
        msg += f" (renamed: {', '.join(hints)})"
    msg += f"; known: {sorted(DEFAULT_HPARAMS)}"
    warnings.warn(msg, UserWarning, stacklevel=stacklevel)


def _resolve_hparams(hparams, estimator):
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    if estimator == "dltmle":
        _warn_unknown_hparams(dict(hparams or {}), stacklevel=4)
    base = DEFAULT_HPARAMS if estimator == "dltmle" else DEFAULT_LINEAR_HPARAMS
    out = dict(base)
    out.update(dict(hparams or {}))
    for k in ("n_treatment", "n_censoring"):
        out.pop(k, None)
    return out


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def _propensity_from_g(g_model, W, L, A, C, Y, hp, device, J, K, censoring_timing):
    """Fit diagnostics of g^A / g^C on the full panel."""
    g_model.eval()
    dtype = torch.float32
    bs = hp["batch_size"]
    pa, pc = [], []
    for s in range(0, W.shape[0], bs):
        sl = slice(s, s + bs)
        p_A, p_C = g_model(
            torch.tensor(W[sl], dtype=dtype, device=device),
            torch.tensor(L[sl], dtype=dtype, device=device),
            torch.tensor(A[sl], dtype=dtype, device=device),
        )
        pa.append(p_A.double().cpu().numpy())
        pc.append(p_C.double().cpu().numpy())
    out = _propensity_diagnostics(
        np.concatenate(pa), np.concatenate(pc),
        A[..., 0].astype(int), C[..., 0].astype(int), Y[..., 0], J, K,
        censoring_timing,
    )
    out["score"] = _head_scores(g_model, W, L, A, C, Y, bs, device, censoring_timing)
    return out


def _head_scores(g_model, W, L, A, C, Y, bs, device, censoring_timing):
    """Mean score (gradient of the log-likelihood per at-risk person-time)
    of the output heads of g^A / g^C, max-abs norm.  For the linear model the
    heads are the whole model, so this is ~0 at the MLE; for the deep model
    it checks that the last layer is at a stationary point."""
    heads = {"G_a": g_model.G_a, "G_c": g_model.G_c}
    grads = {k: [torch.zeros_like(p) for p in h.parameters()] for k, h in heads.items()}
    dtype = torch.float32
    n_rows = {"G_a": 0.0, "G_c": 0.0}
    with torch.enable_grad():
        for s in range(0, W.shape[0], bs):
            sl = slice(s, s + bs)
            batch = {k: torch.tensor(x[sl], dtype=dtype, device=device)
                     for k, x in (("W", W), ("L", L), ("A", A), ("C", C), ("Y", Y))}
            p_A, p_C = g_model(batch["W"], batch["L"], batch["A"])
            R, R_C = _at_risk(batch["C"], batch["Y"])
            R_A = R_C if censoring_timing == "after_treatment" else R_C * (batch["C"] == 0).to(dtype)
            for key, p, x, mask in (("G_a", p_A, batch["A"], R * R_A), ("G_c", p_C, batch["C"], R * R_C)):
                nll = (mask * categorical_nll(p, x)).sum()
                gr = torch.autograd.grad(nll, list(heads[key].parameters()), retain_graph=True)
                for acc, g_ in zip(grads[key], gr):
                    acc += g_.detach()
                n_rows[key] += float(mask.sum())
    return {k: float(max(g_.abs().max() for g_ in v)) / max(n_rows[k], 1.0)
            for k, v in grads.items()}


def _decile_calibration(p, y, mask, n_bins=10):
    """Calibration of predicted probabilities ``p`` against 0/1 ``y`` by
    deciles of ``p`` over ``mask`` rows: per bin mean predicted, observed
    frequency, n; plus the largest absolute gap and binomial z-score."""
    p, y = p[mask], y[mask].astype(float)
    if p.size < n_bins:
        return {"bins": [], "max_abs_gap": 0.0, "max_z": 0.0}
    order = np.argsort(p, kind="stable")
    bins = []
    for idx in np.array_split(order, n_bins):
        pm, om = float(p[idx].mean()), float(y[idx].mean())
        sd = np.sqrt(max(pm * (1 - pm), 1e-12) / len(idx))
        bins.append({"p_mean": pm, "observed": om, "n": int(len(idx)), "z": (om - pm) / sd})
    return {"bins": bins,
            "max_abs_gap": float(max(abs(b["observed"] - b["p_mean"]) for b in bins)),
            "max_z": float(max(abs(b["z"]) for b in bins))}


def _propensity_diagnostics(p_A, p_C, A, C, Y, J, K, censoring_timing="after_treatment"):

    n, tau = A.shape
    risk = (masks.no_event_before(Y) * masks.uncens_before(C)) > 0
    risk_A = risk if censoring_timing == "after_treatment" else risk & (C == 0)

    pa_obs = np.take_along_axis(p_A, A[..., None], -1)[..., 0][risk_A]
    pc0 = p_C[..., 0][risk]

    def _q(x, qs=(0.0, 0.001, 0.01, 0.5)):
        return {f"q{q:g}": float(np.quantile(x, q)) for q in qs} if x.size else {}

    return {
        "n_person_time_at_risk": int(risk.sum()),
        "treatment_observed_freq": [float((A[risk_A] == j).mean()) for j in range(J)],
        "treatment_mean_predicted": [float(p_A[..., j][risk_A].mean()) for j in range(J)],
        "censoring_observed_freq": [float((C[risk] == k).mean()) for k in range(K)],
        "censoring_mean_predicted": [float(p_C[..., k][risk].mean()) for k in range(K)],
        "p_treatment_observed_quantiles": _q(pa_obs),
        "p_uncensored_quantiles": _q(pc0),
        "calibration": {
            **{f"treatment_{j}": _decile_calibration(p_A[..., j], A == j, risk_A)
               for j in (range(1, J) if J == 2 else range(J))},
            "uncensored": _decile_calibration(p_C[..., 0], C == 0, risk),
        },
    }


def _quantiles(x, qs=(0.0, 0.01, 0.05, 0.5)):
    return {f"q{q:g}": float(np.quantile(x, q)) for q in qs} if x.size else {}


def _weight_diagnostics(preds, gstar, max_weight):
    """Clever-weight and regime-adherence diagnostics of one job.

    ``w[:, t]`` (t = 0..tau-1) is the cumulative weight through A_t and C_t
    (the weight of Q_t), clipped at ``max_weight``; it is 0 after a regime
    deviation or censoring.  Each subject's weight is read at the end of its
    follow-up (first event, first censoring, or the last time point), so
    carried-forward rows after an event do not inflate the summaries.

    Per time point t, among subjects with no event before t:

    * ``n_entering``: weight through t-1 > 0 (followed the regime and
      uncensored up to t-1) — the subjects whose data identify Q_t;
    * ``n_following``: weight through t > 0 (also followed at t, uncensored);
    * ``p_regime``: quantiles over entering subjects of the probability of
      receiving the regime treatment, ``sum_a g*(a|H_t) g(a|H_t)``
      (structural positivity of the intervention, not of the observed
      treatment);
    * weight summaries of ``w[:, t]`` (ESS = (sum w)^2 / sum w^2).
    """
    cat = lambda k: torch.cat([p[k] for p in preds]).double().numpy()
    w = cat("g")[:, 1:, 0]                                   # (n, tau)
    w_prev = cat("g")[:, :-1, 0]                             # weight through t-1
    Y = masks.ever(cat("Y")[..., 0])
    C = cat("C")[..., 0]
    p_A = cat("p_A")
    gs = gstar.double().numpy() if isinstance(gstar, torch.Tensor) else np.asarray(gstar, float)
    n, tau = w.shape
    alive = masks.no_event_before(Y) > 0
    p_regime = (gs * p_A).sum(-1)

    ended = (Y > 0) | (C > 0)
    end = np.where(ended.any(axis=1), ended.argmax(axis=1), tau - 1)
    w_end = w[np.arange(n), end]
    nz = w_end[w_end > 0]

    def _summ(x):
        x_nz = x[x > 0]
        s2 = (x ** 2).sum()
        return {
            "n_nonzero": int(x_nz.size),
            "mean_nonzero": float(x_nz.mean()) if x_nz.size else 0.0,
            "max": float(x.max()) if x.size else 0.0,
            "q0.99_nonzero": float(np.quantile(x_nz, 0.99)) if x_nz.size else 0.0,
            "frac_clipped": float((x_nz >= max_weight).mean()) if x_nz.size else 0.0,
            "ess": float(x.sum() ** 2 / s2) if s2 > 0 else 0.0,
        }

    per_time = []
    for t in range(tau):
        entering = alive[:, t] & (w_prev[:, t] > 0)
        following = entering & (w[:, t] > 0)
        per_time.append({
            "time_index": t,
            "n_at_risk": int(alive[:, t].sum()),
            "n_entering": int(entering.sum()),
            "n_following": int(following.sum()),
            "p_regime": _quantiles(p_regime[:, t][entering]),
            "frac_p_regime_below_0.01": float((p_regime[:, t][entering] < 0.01).mean())
            if entering.any() else 0.0,
            "weights": _summ(w[:, t][alive[:, t]]),
        })

    unidentified = [d["time_index"] for d in per_time
                    if d["n_entering"] > 0 and d["n_following"] == 0]
    return {
        **_summ(w_end),
        "n_followers": int(nz.size),
        "max_weight": float(max_weight),
        "unidentified_time_indices": unidentified,
        "per_time": per_time,
    }


EMA_STEPS_FACTOR = 5   # warn if total Q steps < EMA_STEPS_FACTOR / (1 - ema_decay)


def _ema_diagnostics(q_model, n_steps):
    """EMA time constant of the Q target network vs the number of Q steps.

    The target head (which defines Q, V and psi) is an exponential moving
    average of the critic with time constant ``1 / (1 - ema_decay)`` steps;
    after ``n_steps`` the weight left on the random initial critic is
    ``ema_decay ** n_steps`` and the target lags the critic by about one
    time constant."""
    decay = getattr(q_model, "ema_decay", None)
    if decay is None:
        return None
    tc = 1.0 / (1.0 - decay) if decay < 1 else float("inf")
    return {"ema_decay": float(decay), "time_constant_steps": tc, "q_steps": int(n_steps),
            "steps_over_time_constant": float(n_steps / tc),
            "init_weight_left": float(decay ** n_steps)}


def _critic_target_gap(preds, eps):
    """``P_n sum_t g_t (Q^critic_t - Q^target_t)(H_t, A_t)`` on the targeted
    (eps-shifted) logit scale over at-risk rows.  Not a bias term any more
    (Q is evaluated with the target head), but a large value means the
    target network has not caught up with the critic, i.e. the Q fit has
    not converged."""
    if "logit_Q_critic" not in preds[0]:
        return float("nan")
    cat = lambda k: torch.cat([p[k] for p in preds]).double().numpy()
    lqc = cat("logit_Q_critic")[..., 0]
    lqt = cat("logit_Q_raw")[..., 0]
    g = cat("g")[:, 1:, 0]
    r = masks.no_event_before(masks.ever(cat("Y")[..., 0]))
    d = r * g * (expit(lqc + eps) - expit(lqt + eps))
    return float(d.sum(axis=1).mean())


def _job_warnings(job, name, t_idx):
    out = []
    tg, wt = job["targeting"], job["weights"]
    where = f"intervention {name!r}, time index {t_idx}"
    ema = job.get("ema")
    if ema is not None and ema["q_steps"] < EMA_STEPS_FACTOR * ema["time_constant_steps"]:
        out.append(f"{where}: only {ema['q_steps']} Q training steps for an EMA target with "
                   f"time constant {ema['time_constant_steps']:.0f} steps (ema_decay="
                   f"{ema['ema_decay']}); the target network may not have converged — "
                   "increase max_epochs or lower ema_decay")
    gap = tg.get("critic_target_gap_over_se", float("nan"))
    if np.isfinite(gap) and abs(gap) > 1.0:
        out.append(f"{where}: target and critic Q heads disagree (|P_n g (Q_critic - "
                   f"Q_target)| = {abs(gap):.2f} SE); the Q fit may not have converged")
    if wt["unidentified_time_indices"]:
        t0 = wt["unidentified_time_indices"][0]
        out.append(f"{where}: no subject at risk follows the regime uncensored at time index "
                   f"{t0} (of {wt['per_time'][t0]['n_entering']} entering); psi is not "
                   "identified from the data — estimate and SE set to NaN")
        return out
    degenerate = not job["se"] > 1e-10
    if degenerate:
        out.append(f"{where}: SE = 0 (no outcome variation among regime followers, e.g. no "
                   "events or events for everyone); the confidence interval is degenerate")
    if not tg["converged"] and not degenerate:
        out.append(f"{where}: targeting did not converge ({tg['n_iter']} iterations)")
    if abs(tg["eps_total"]) > 5 and not degenerate:
        out.append(f"{where}: large fluctuation eps = {tg['eps_total']:.2f} "
                   "(sparse events among regime followers or poor initial Q); "
                   "the estimate / SE may be unreliable")
    if wt["frac_clipped"] > 0.01:
        out.append(f"{where}: {100 * wt['frac_clipped']:.1f}% of regime followers' weights "
                   "(at the end of follow-up) clipped at max_weight (practical positivity "
                   "violation)")
    if wt["n_followers"] < 20:
        out.append(f"{where}: only {wt['n_followers']} subjects follow the regime with nonzero weight")
    for d in wt["per_time"]:
        if d["frac_p_regime_below_0.01"] > 0.01:
            out.append(f"{where}: at time index {d['time_index']}, "
                       f"{100 * d['frac_p_regime_below_0.01']:.1f}% of regime-consistent at-risk "
                       "subjects have P(regime treatment | history) < 0.01 (near-"
                       "structural positivity violation for this intervention)")
            break
    return out


SCORE_WARN = 1e-2        # mean score per person-time of the g heads (max-abs)
CALIB_WARN_Z = 4.0       # decile calibration: |z| above this ...
CALIB_WARN_GAP = 0.02    # ... and absolute gap above this


def _propensity_warnings(prop):
    out = []
    for head, val in prop.get("score", {}).items():
        if val > SCORE_WARN:
            out.append(f"g model head {head} is not at a stationary point of the likelihood "
                       f"(mean score {val:.2g} per person-time); g may not have converged")
    for what, cal in prop.get("calibration", {}).items():
        if cal["max_z"] > CALIB_WARN_Z and cal["max_abs_gap"] > CALIB_WARN_GAP:
            out.append(f"g looks miscalibrated for {what} within deciles of the predicted "
                       f"probability (max gap {cal['max_abs_gap']:.3f}, z = {cal['max_z']:.1f})")
    q = prop.get("p_treatment_observed_quantiles", {})
    if q and q.get("q0.01", 1.0) < 0.01:
        out.append("1% of at-risk person-time has P(observed treatment) < 0.01 (positivity)")
    for what in ("treatment", "censoring"):
        obs = np.asarray(prop[f"{what}_observed_freq"])
        pred = np.asarray(prop[f"{what}_mean_predicted"])
        if np.any(np.abs(obs - pred) > 0.05 + 0.25 * obs):
            out.append(f"g^{what[0].upper()} looks miscalibrated (mean predicted "
                       f"{np.round(pred, 3).tolist()} vs observed {np.round(obs, 3).tolist()}); "
                       "consider more epochs / a larger learning rate")
    return out


@torch.no_grad()
def _init_g_bias(g_model, A, C, Y, censoring_timing):
    """Initialise the g^A / g^C head biases at the log marginal odds vs class 0
    (opt-in hparam ``init_bias``; speeds up fitting of rare classes)."""
    A_i, C_i, Y0 = A[..., 0].astype(int), C[..., 0].astype(int), Y[..., 0]
    risk = (masks.no_event_before(Y0) * masks.uncens_before(C_i)) > 0
    risk_A = risk if censoring_timing == "after_treatment" else risk & (C_i == 0)
    for head, x, m, mask in ((g_model.G_a, A_i, g_model.n_treatment, risk_A),
                             (g_model.G_c, C_i, g_model.n_censoring, risk)):
        freq = np.bincount(x[mask], minlength=m).astype(float) + 0.5
        head[0].bias.copy_(torch.tensor(np.log(freq[1:] / freq[0]), dtype=head[0].bias.dtype))


# ---------------------------------------------------------------------------
# Estimation engine
# ---------------------------------------------------------------------------

def run_estimation(
    W, L, A, C, Y,
    gstars: dict,
    hparams: dict,
    *,
    estimator: str = "dltmle",
    seed: int = 0,
    device=None,
    deterministic: bool = False,
    time_indices=None,
    n_treatment: int = None,
    n_censoring: int = None,
    verbose: bool = False,
    log_dir: str = None,
    targeting: dict = None,
    censoring_timing: str = "after_treatment",
):
    """Train nuisance models and compute TMLE estimates.

    One propensity model (g^A, g^C) is trained jointly with the Q model of
    the first job; it is shared by all jobs because its predictions at time t
    only depend on the history up to t.  A job is one (intervention, time)
    pair; each job has its own Q model (Q depends on both g* and the target
    horizon).  The first job is (first intervention, last requested time),
    which reproduces the single-estimate behaviour of :func:`fit` exactly.

    ``censoring_timing`` gives the within-interval order of A_t and C_t
    (``"after_treatment"``: L→A→C→Y, dltmle default; ``"before_treatment"``:
    L→C→A→Y, stremr convention).

    Returns a dict with keys ``jobs`` (list of per-job results), ``train_g``,
    ``propensity``, ``hparams``, ``n_treatment``, ``n_censoring``, ``device``.
    """
    W, L, A, C, Y = _as_panel(W, L, A, C, Y)
    n, tau = L.shape[0], L.shape[1]
    J = _n_classes(A, n_treatment, "n_treatment")
    K = _n_classes(C, n_censoring, "n_censoring")
    hp = _resolve_hparams(hparams, estimator)
    check_censoring_timing(censoring_timing)
    device = resolve_device(device)
    tgt = {"stop_pnic_se_ratio": True}
    tgt.update(targeting or {})

    if not gstars:
        raise ValueError("at least one intervention is required")
    for name, gs in gstars.items():
        if gs.shape != (n, tau, J):
            raise ValueError(f"intervention {name!r}: gstar shape {gs.shape} != {(n, tau, J)}")

    if time_indices is None:
        time_indices = [tau - 1]
    time_indices = sorted({int(t) for t in time_indices})
    if time_indices[0] < 0 or time_indices[-1] >= tau:
        raise ValueError(f"time indices must lie in 0..{tau - 1}")

    names = list(gstars)
    jobs = [(names[0], time_indices[-1])]
    jobs += [(nm, t) for nm in names for t in reversed(time_indices) if (nm, t) != jobs[0]]

    full = DatasetWLACYa(W, L, A, C, Y, gstars[names[0]])
    gstar_t = {nm: torch.tensor(gs, dtype=torch.float32) for nm, gs in gstars.items()}

    with deterministic_mode(deterministic):
        seed_everything(seed)

        g_model = None
        results = []
        warnings_out = []
        train_g = None
        propensity = None
        for k, (name, t_idx) in enumerate(jobs):
            h = t_idx + 1
            dataset = full.view(h, gstar_t[name])
            if k > 0:
                seed_everything(int(seed) + k)
            loader = BatchLoader(dataset, hp["batch_size"], shuffle=True)

            if estimator == "linear":
                # full-batch MLE (Newton / IRLS); no SGD, no randomness
                if k == 0:
                    g_model = LinearGModel(dataset.dim_static, dataset.dim_dynamic, J, K,
                                           censoring_timing)
                    ginfo = g_model.fit_mle(W, L, A, C, Y, max_iter=hp["newton_max_iter"],
                                            tol=hp["newton_tol"])
                    g_model.to(device)
                    train_g = {"epoch": [0], "loss_G_a": [ginfo["G_a"]["nll_per_row"]],
                               "loss_G_c": [ginfo["G_c"]["nll_per_row"]], "solver": ginfo}
                q_model = LinearQModel(dataset.dim_static, dataset.dim_dynamic, J, tau=h)
                qinfo = q_model.fit_fqi(
                    dataset.W, dataset.L, dataset.A, dataset.C, dataset.Y, dataset.gstar,
                    max_iter=hp["fqi_max_iter"], tol=hp["fqi_tol"],
                    newton_max_iter=hp["newton_max_iter"])
                q_model.to(device)
                hist = {"epoch": list(range(qinfo["n_iter"])), "loss_Q": qinfo["loss_history"],
                        "solver": {k_: v for k_, v in qinfo.items() if k_ != "loss_history"}}
            elif k == 0:
                model = DeepLTMLE(
                    dataset.dim_static, dataset.dim_dynamic, dataset.tau,
                    n_treatment=J, n_censoring=K,
                    censoring_timing=censoring_timing, **hp,
                )
                g_model, q_model = model.g_model, model.q_model
                if hp.get("init_bias", False):
                    _init_g_bias(g_model, A, C, Y, censoring_timing)
                hist = _train_loop(g_model, q_model, loader, hp, device, log_dir, verbose)
                train_g = {key: hist[key] for key in ("epoch", "loss_G_a", "loss_G_c")}
            else:
                q_model = QModel(
                    dataset.dim_static, dataset.dim_dynamic, dataset.tau,
                    hp["dim_model"], hp["nhead"], hp["num_layers"],
                    hp.get("dim_feedforward"), hp.get("dropout", 0.1),
                    n_treatment=J, ema_decay=hp.get("ema_decay", 0.99),
                )
                hist = _train_loop(None, q_model, loader, hp, device, None, verbose)

            tmle = DeepLTMLE.from_models(
                g_model, q_model, h,
                alpha=hp.get("alpha", 1.0), beta=hp.get("beta", 1.0),
                max_weight=hp.get("max_weight", 100.0),
            )
            tmle.to(device)
            pred_loader = BatchLoader(dataset, hp["batch_size"], shuffle=False)
            tdiag = tmle.solve_canonical_gradient_common_eps(pred_loader, device, verbose=verbose, **tgt)
            preds = _predict(tmle, pred_loader, device)
            est, se, ic = tmle.get_estimates_from_prediction(preds, verbose=verbose)
            tdiag["pnic"] = float(ic.mean())
            tdiag["pnic_over_se"] = float(abs(ic.mean()) / se) if se > 0 else 0.0
            gap = _critic_target_gap(preds, tdiag["eps_total"])
            tdiag["critic_target_gap"] = gap
            tdiag["critic_target_gap_over_se"] = float(gap / se) if se > 0 else float("nan")
            wdiag = _weight_diagnostics(preds, dataset.gstar, hp.get("max_weight", 100.0))
            if wdiag["unidentified_time_indices"]:
                # no data under the regime at some time point: the number would
                # come from the Q initialisation alone, with a meaningless SE
                est, se, ic = float("nan"), float("nan"), np.full(n, np.nan)

            if k == 0:
                propensity = _propensity_from_g(g_model, W, L, A, C, Y, hp, device, J, K,
                                                censoring_timing)

            results.append({
                "intervention": name,
                "time_index": t_idx,
                "est": est,
                "se": se,
                "ic": ic,
                "targeting": tdiag,
                "weights": wdiag,
                "train_q": {key: hist[key] for key in ("epoch", "loss_Q", "solver") if key in hist},
                "ema": _ema_diagnostics(q_model, len(loader) * hp.get("max_epochs", 0)),
            })
            warnings_out.extend(_job_warnings(results[-1], name, t_idx))

    hp_out = dict(hp)
    hp_out.update({"n_treatment": J, "n_censoring": K})
    return {
        "jobs": results,
        "train_g": train_g,
        "propensity": propensity,
        "warnings": _propensity_warnings(propensity) + warnings_out,
        "hparams": hp_out,
        "n_treatment": J,
        "n_censoring": K,
        "n": n,
        "tau": tau,
        "device": device,
        "censoring_timing": censoring_timing,
    }


# ---------------------------------------------------------------------------
# Public (legacy array) API
# ---------------------------------------------------------------------------

def _legacy_fit(estimator, rng_seed, hparams, W, L, A, C, Y, a,
                n_treatment, n_censoring, device, deterministic, verbose, log_dir):
    W, L, A, C, Y = _as_panel(W, L, A, C, Y)
    J = _n_classes(A, n_treatment, "n_treatment")
    gstar = resolve_intervention(a, W, L, A, J)
    out = run_estimation(
        W, L, A, C, Y, {"regime": gstar}, hparams,
        estimator=estimator, seed=rng_seed, device=device,
        deterministic=deterministic, n_treatment=J, n_censoring=n_censoring,
        verbose=verbose, log_dir=log_dir,
    )
    job = out["jobs"][0]
    res = RALEstimate(job["est"], job["ic"])
    res.diagnostics = {
        "targeting": job["targeting"], "weights": job["weights"],
        "propensity": out["propensity"], "train_g": out["train_g"],
        "train_q": job["train_q"], "ema": job.get("ema"),
    }
    return res


def fit(rng_seed: int, hparams: dict, W, L, A, C, Y, a, *,
        n_treatment: int = None, n_censoring: int = None,
        device=None, deterministic: bool = False, verbose: bool = True):
    """Train DeepLTMLE and return a TMLE estimate of ``P(Y_{tau-1} = 1)``
    under the intervention ``a``.

    Parameters
    ----------
    rng_seed : int
    hparams : dict
        Keys: dim_model, num_layers, nhead, dim_feedforward (optional),
        dropout, learning_rate, alpha, beta, ema_decay, max_epochs,
        batch_size, warmup_ratio (optional), max_weight (optional).
    W, L, A, C, Y : np.ndarray
        Longitudinal panel data.  ``A`` holds treatment class codes
        ``0..J-1`` (binary 0/1 as before); ``C`` holds censoring categories
        ``0..K-1`` with 0 = not censored (binary 0/1 as before; absorbing).
    a : intervention
        Counterfactual regime: array ``(n, tau, 1)`` of classes (legacy),
        ``(n, tau, J)`` probabilities, an int, or a
        :mod:`dltmle.intervention` object.  See
        :func:`dltmle.intervention.resolve_intervention`.
    n_treatment, n_censoring : int, optional
        Number of classes J / K (default: inferred, at least 2).
    device : str, optional
        ``"cpu"``, ``"cuda"``, ``"cuda:N"`` or ``None``/``"auto"``.
    deterministic : bool
        Use deterministic algorithms.

    Returns
    -------
    RALEstimate  (with a ``diagnostics`` attribute)
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir   = os.path.join("artifact", "fit", timestamp)
    return _legacy_fit("dltmle", rng_seed, hparams, W, L, A, C, Y, a,
                       n_treatment, n_censoring, device, deterministic, verbose, log_dir)


def fit_linear(rng_seed: int, hparams: dict, W, L, A, C, Y, a, *,
               n_treatment: int = None, n_censoring: int = None,
               device=None, deterministic: bool = False, verbose: bool = True):
    """Train a linear (pooled multinomial logistic regression) TMLE baseline.

    Same arguments as :func:`fit`; ``hparams`` keys: learning_rate,
    max_epochs, batch_size, alpha (optional), beta (optional),
    warmup_ratio (optional).

    Returns
    -------
    RALEstimate
    """
    return _legacy_fit("linear", rng_seed, hparams, W, L, A, C, Y, a,
                       n_treatment, n_censoring, device, deterministic, verbose, None)
