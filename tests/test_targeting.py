"""Targeting step and efficient influence curve (B1 regression tests).

The plug-in estimator is psi = mean V*_0 with V*_t = sum_a g*(a|H_t) Q*_t(H_t, a).
TMLE requires P_n D*(Q*, g) = 0 where Q*_t(H_t, A_t) in D* is the *same*
function as the one that defines V*_t.  These tests recompute D* by hand from
the target head and the propensities, independently of the package code.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.optimize import brentq
from scipy.special import expit

import dltmle
import dltmle.function.fit as F
from dltmle import Stochastic
from dltmle.function.fit import DatasetWLACYa, BatchLoader
from dltmle.model.dltmle import DeepLTMLE

from .conftest import FAST_HPARAMS


# ---------------------------------------------------------------------------
# Hand computation of D* (numpy, independent of the package)
# ---------------------------------------------------------------------------

def hand_eif(lv, eps, pA, pC, A, C, Y, gstar, max_weight):
    """psi and D* for logit-Q under each class ``lv`` (n, tau, J) shifted by
    a common ``eps``; A, C, Y are (n, tau) arrays (absorbing coding)."""
    n, tau, J = lv.shape
    Ai = A.astype(int)
    Yev = np.maximum.accumulate(Y, axis=1)
    alive = np.ones((n, tau)); alive[:, 1:] = 1 - Yev[:, :-1]
    ratio = (np.take_along_axis(gstar, Ai[..., None], -1)[..., 0]
             / np.take_along_axis(pA, Ai[..., None], -1)[..., 0])
    ratio = ratio * np.where(C == 0, 1.0 / pC[..., 0], 0.0)
    w = np.clip(np.cumprod(ratio, axis=1), 0, max_weight)
    Qcls = expit(lv + eps)
    Q = np.take_along_axis(Qcls, Ai[..., None], -1)[..., 0]
    V = (Qcls * gstar).sum(-1)
    ytil = np.empty((n, tau))
    ytil[:, -1] = Yev[:, -1]
    ytil[:, :-1] = np.where(Yev[:, :-1] == 1, 1.0, V[:, 1:])
    psi = V[:, 0].mean()
    D = V[:, 0] - psi + (alive * w * (ytil - Q)).sum(axis=1)
    return psi, D, (alive * w, ytil, Q)


# ---------------------------------------------------------------------------
# 1. Hand-computed targeting with mock nuisance models
# ---------------------------------------------------------------------------

class _FixedG(nn.Module):
    censoring_timing = "after_treatment"

    def __init__(self, pA, pC):
        super().__init__()
        self.pA, self.pC = (torch.tensor(x, dtype=torch.float32) for x in (pA, pC))

    def forward(self, W, L, A):
        return self.pA, self.pC


class _FixedQ(nn.Module):
    def __init__(self, lq_critic, lv):
        super().__init__()
        self.lq, self.lv = (torch.tensor(x, dtype=torch.float32) for x in (lq_critic, lv))

    def forward(self, W, L, A):
        return self.lq, self.lv


def _mock_problem():
    # n=6, tau=2, J=2: rows cover an event at t=0, censoring at t=0 and t=1,
    # regime deviation, and a weight that is clipped at max_weight=3.
    A = np.array([[1, 1], [1, 1], [0, 0], [1, 1], [1, 0], [1, 1]], float)
    C = np.array([[0, 0], [0, 0], [0, 0], [1, 1], [0, 1], [0, 0]], float)
    Y = np.array([[1, 1], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], float)
    pA = np.zeros((6, 2, 2)); p1 = np.array([[.6, .7], [.5, .4], [.3, .5], [.6, .6], [.8, .5], [.2, .3]])
    pA[..., 1] = p1; pA[..., 0] = 1 - p1
    pC = np.zeros((6, 2, 2)); c0 = np.array([[.9, .95], [.97, .9], [.9, .9], [.9, .9], [.95, .9], [.9, .9]])
    pC[..., 0] = c0; pC[..., 1] = 1 - c0
    lv = np.log(np.array([[[.2, .1], [.3, .25]], [[.3, .2], [.4, .3]], [[.25, .15], [.2, .1]],
                          [[.2, .1], [.2, .1]], [[.35, .3], [.3, .2]], [[.5, .3], [.6, .4]]]))
    lv = lv - np.log1p(-np.exp(lv))                   # probabilities -> logits
    lq_critic = np.take_along_axis(lv, A.astype(int)[..., None], -1) + 0.7   # deliberately different
    return A, C, Y, pA, pC, lv, lq_critic


@pytest.mark.parametrize("gstar_kind", ["static", "stochastic"])
def test_targeting_hand_computed(gstar_kind):
    A, C, Y, pA, pC, lv, lq_critic = _mock_problem()
    n, tau = A.shape
    gstar = np.zeros((n, tau, 2))
    if gstar_kind == "static":
        gstar[..., 1] = 1
    else:
        gstar[..., 1] = 0.7; gstar[..., 0] = 0.3
    max_weight = 3.0

    def score(e):
        _, _, (H, ytil, Q) = hand_eif(lv, e, pA, pC, A, C, Y, gstar, max_weight)
        return (H * (ytil - Q)).sum()

    eps_hand = brentq(score, -20, 20, xtol=1e-14)
    psi_hand, D_hand, (H, _, _) = hand_eif(lv, eps_hand, pA, pC, A, C, Y, gstar, max_weight)
    assert H.max() == pytest.approx(max_weight)       # the clip is exercised

    tmle = DeepLTMLE.from_models(_FixedG(pA, pC), _FixedQ(lq_critic, lv), tau, max_weight=max_weight)
    ds = DatasetWLACYa(np.zeros((n, 1)), np.zeros((n, tau, 1)), A[..., None], C[..., None],
                       Y[..., None], gstar)
    loader = BatchLoader(ds, batch_size=n)
    diag = tmle.solve_canonical_gradient_common_eps(
        loader, "cpu", stop_pnic_se_ratio=False, tol=1e-12, verbose=False)
    preds = F._predict(tmle, loader, "cpu")
    est, se, ic = tmle.get_estimates_from_prediction(preds, verbose=False)

    assert diag["eps_total"] == pytest.approx(eps_hand, abs=1e-5)
    assert est == pytest.approx(psi_hand, abs=1e-6)
    np.testing.assert_allclose(ic, D_hand, atol=1e-5)
    assert abs(ic.mean()) < 1e-5                       # EIF equation solved


# ---------------------------------------------------------------------------
# 2. P_n D* after training + targeting (deep and linear, static and stochastic)
# ---------------------------------------------------------------------------

def _eif_from_target_head(model, loader):
    ds = loader.dataset
    W, L, A, C, Y, gstar = (getattr(ds, k) for k in ("W", "L", "A", "C", "Y", "gstar"))
    model.eval()
    with torch.no_grad():
        pA, pC = model.g_model(W, L, A)
        _, lv = model.q_model(W, L, A)
    eps = float(model.eps[0])
    d = lambda x: x.double().numpy()
    return hand_eif(d(lv), eps, d(pA), d(pC), d(A)[..., 0], d(C)[..., 0], d(Y)[..., 0],
                    d(gstar), model.max_weight)


@pytest.mark.parametrize("estimator", ["dltmle", "linear"])
def test_eif_equation_solved_with_target_head(dgp_data, capture, estimator):
    W, L, A, C, Y = dgp_data
    n = W.shape[0]
    hp = FAST_HPARAMS if estimator == "dltmle" else {}
    r = dltmle.estimate(W, L, A, C, Y, {"a0": 0, "sto": Stochastic([0.5, 0.5])},
                        estimator=estimator, hparams=hp, seed=0, device="cpu")
    assert len(capture) == 2
    for name, (model, loader) in zip(["a0", "sto"], capture):
        psi, D, _ = _eif_from_target_head(model, loader)
        se = np.sqrt((D ** 2).mean() / n)
        assert r.ral(name).est == pytest.approx(psi, abs=1e-5)
        np.testing.assert_allclose(r.ral(name).ic, D, atol=1e-4)
        assert abs(D.mean()) / se < 1 / np.log(n), (name, D.mean(), se)


def test_ema_steps_warning_and_gap_diagnostic():
    W, L, A, C, Y = dltmle.example_dgp(np.random.default_rng(1), n=300, tau=3)
    hp = dict(FAST_HPARAMS, max_epochs=3)                   # 3 * 3 = 9 Q steps << 5 * 100
    r = dltmle.estimate(W, L, A, C, Y, 1, hparams=hp, device="cpu")
    assert any("EMA target" in w for w in r.diagnostics["warnings"])
    job = r.diagnostics["jobs"][0]
    assert job["ema"]["q_steps"] == 9
    assert job["ema"]["time_constant_steps"] == pytest.approx(100)
    assert np.isfinite(job["targeting"]["critic_target_gap"])
    # enough steps for the time constant -> no EMA warning
    r2 = dltmle.estimate(W, L, A, C, Y, 1, hparams=dict(hp, ema_decay=0.1), device="cpu")
    assert not any("EMA target" in w for w in r2.diagnostics["warnings"])


def test_cpu_runs_are_bitwise_repeatable():
    W, L, A, C, Y = dltmle.example_dgp(np.random.default_rng(3), n=300, tau=3)
    hp = dict(FAST_HPARAMS, max_epochs=3)
    for det in (False, True):
        a = dltmle.estimate(W, L, A, C, Y, {"a1": 1, "a0": 0}, hparams=hp, seed=5,
                            device="cpu", deterministic=det)
        b = dltmle.estimate(W, L, A, C, Y, {"a1": 1, "a0": 0}, hparams=hp, seed=5,
                            device="cpu", deterministic=det)
        for k in ("a1", "a0"):
            assert a.ral(k).est == b.ral(k).est
            np.testing.assert_array_equal(a.ral(k).ic, b.ral(k).ic)
