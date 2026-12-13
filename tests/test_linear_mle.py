"""Linear baseline: MLE fits and agreement with a textbook ICE-LTMLE (B6)."""
import numpy as np
import pytest
import torch
from scipy.special import expit

import dltmle
from dltmle import Dynamic, Stochastic
from dltmle.intervention import resolve_intervention

from . import reference_ltmle as ref
from .conftest import cat_dynamic_est, CAT_STOCHASTIC


def binaug(rng, n, tau=5):
    """example_dgp with L augmented by [1(t=0), W 1(t=0), L 1(t=0)] so that the
    pooled logistic g (linear estimator and reference) is correctly specified."""
    W, L, A, C, Y = dltmle.example_dgp(rng, n, tau)
    I0 = np.zeros_like(L); I0[:, 0] = 1
    return W, np.concatenate([L, I0, W[:, None, :] * I0, L * I0], -1), A, C, Y


def _g_probs(model, loader):
    ds = loader.dataset
    with torch.no_grad():
        pA, pC = model.g_model(ds.W, ds.L, ds.A)
    return pA.double().numpy(), pC.double().numpy()


def _risk(C, Y):
    n, tau = Y.shape
    alive = np.ones((n, tau)); alive[:, 1:] = 1 - Y[:, :-1]
    unc = np.ones((n, tau)); unc[:, 1:] = 1 - np.maximum.accumulate(C > 0, 1)[:, :-1]
    return (alive * unc) > 0


@pytest.mark.parametrize("kind", ["binary", "categorical"])
def test_linear_g_is_the_mle(kind, capture):
    rng = np.random.default_rng(4)
    if kind == "binary":
        W, L, A, C, Y = dltmle.example_dgp(rng, 1500, 4); J = K = 2
    else:
        W, L, A, C, Y = dltmle.example_dgp_categorical(rng, 1500, 3); J = K = 3
    r = dltmle.estimate(W, L, A, C, Y, 0, estimator="linear", device="cpu")
    pA, pC = _g_probs(*capture[0])
    pa_ref, pc_ref = ref.fit_g(W, L, A[..., 0], C[..., 0], Y[..., 0], J, K)
    risk = _risk(C[..., 0], Y[..., 0])
    assert np.abs(pA - pa_ref)[risk].max() < 1e-4
    assert np.abs(pC - pc_ref)[risk].max() < 1e-4
    solver = r.diagnostics["train_g"]["solver"]
    assert solver["G_a"]["converged"] and solver["G_c"]["converged"]
    assert max(r.diagnostics["propensity"]["score"].values()) < 1e-5


def test_linear_q_solves_q_learning_equations(capture):
    """At the fitted-Q-iteration fixed point the pooled score equations
    sum_rows X (Ytil(beta) - expit(X beta)) = 0 hold, with time indicators."""
    W, L, A, C, Y = dltmle.example_dgp(np.random.default_rng(5), 1500, 4)
    sto = Stochastic([0.4, 0.6])
    r = dltmle.estimate(W, L, A, C, Y, sto, estimator="linear", device="cpu")
    assert r.diagnostics["jobs"][0]["train_q"]["solver"]["converged"]
    model, loader = capture[0]
    q = model.q_model
    assert q.tau == 4 and q.head[0].in_features == 1 + 1 + 1 + 3
    gs = resolve_intervention(sto, W, L, A, 2)
    with torch.no_grad():
        Wt, Lt, At = (torch.tensor(x, dtype=torch.float32) for x in (W, L, A))
        lq, lv = q(Wt, Lt, At)
    Qobs, Qcls = expit(lq.double().numpy()[..., 0]), expit(lv.double().numpy())
    V = (Qcls * gs).sum(-1)
    Y0, C0 = Y[..., 0], C[..., 0]
    ytil = np.empty_like(Y0); ytil[:, -1] = Y0[:, -1]
    ytil[:, :-1] = np.where(Y0[:, :-1] == 1, 1.0, V[:, 1:])
    alive = np.ones_like(Y0); alive[:, 1:] = 1 - Y0[:, :-1]
    rows = (alive == 1) & (np.maximum.accumulate(C0 > 0, 1) == 0)
    tind = np.broadcast_to(np.eye(4)[None, :, 1:], (len(W), 4, 3))
    X = np.concatenate([np.ones(Y0.shape + (1,)), np.repeat(W[:, None], 4, 1), L, A, tind], -1)
    score = (X[rows] * (ytil[rows] - Qobs[rows])[:, None]).mean(0)
    assert np.abs(score).max() < 1e-5


@pytest.fixture(scope="module")
def binaug_data():
    return binaug(np.random.default_rng(2024), 3000)


@pytest.mark.parametrize("a", [0, 1])
def test_linear_correctly_specified_g_close_to_truth_and_reference(binaug_data, a,
                                                                  true_psi_0, true_psi_1):
    W, L, A, C, Y = binaug_data
    truth = true_psi_1 if a == 1 else true_psi_0
    r = dltmle.estimate(W, L, A, C, Y, a, estimator="linear", device="cpu").ral()
    pa, pc = ref.fit_g(W, L, A[..., 0], C[..., 0], Y[..., 0], 2, 2)
    gs = resolve_intervention(a, W, L, A, 2)
    est_ref, ic_ref = ref.ice_ltmle(W, L, A[..., 0], C[..., 0], Y[..., 0], gs, pa, pc)
    se_ref = np.sqrt((ic_ref ** 2).mean() / len(W))
    assert abs(r.est - truth) < 3 * r.se, (r.est, truth, r.se)
    assert abs(r.est - est_ref) < 0.5 * r.se, (r.est, est_ref, r.se)
    assert r.se == pytest.approx(se_ref, rel=0.25)


SPECS = {"s0": 0, "s2": 2, "dyn": Dynamic(cat_dynamic_est), "sto": Stochastic(CAT_STOCHASTIC)}


@pytest.fixture(scope="module")
def cat_ref_g(cat_data):
    W, L, A, C, Y = cat_data
    return ref.fit_g(W, L, A[..., 0], C[..., 0], Y[..., 0], 3, 3)


@pytest.mark.parametrize("name", list(SPECS))
def test_linear_equals_independent_pooled_tmle(cat_data, cat_ref_g, name):
    """dltmle linear == an independent implementation of the same estimator
    (pooled FQI Q with time indicators, common eps), g from scipy L-BFGS."""
    W, L, A, C, Y = cat_data
    # solve the EIF equation exactly (the default stops at |PnIC| < se / log n)
    r = dltmle.estimate(W, L, A, C, Y, SPECS[name], estimator="linear", device="cpu",
                        targeting={"stop_pnic_se_ratio": False, "tol": 1e-10}).ral()
    gs = resolve_intervention(SPECS[name], W, L, A, 3)
    est, ic, _ = ref.pooled_tmle(W, L, A[..., 0], C[..., 0], Y[..., 0], gs, *cat_ref_g)
    assert r.est == pytest.approx(est, abs=2e-5)
    np.testing.assert_allclose(r.ic, ic, atol=2e-3)


@pytest.mark.parametrize("name", ["s0", "dyn", "sto"])
def test_linear_categorical_close_to_textbook_ice_ltmle(cat_data, cat_ref_g, name):
    """Different Q working models (pooled vs time-specific) and fluctuations
    (common vs per-time eps): both are consistent here, so they agree up to
    sampling noise of the difference, not exactly."""
    W, L, A, C, Y = cat_data
    r = dltmle.estimate(W, L, A, C, Y, SPECS[name], estimator="linear", device="cpu").ral()
    gs = resolve_intervention(SPECS[name], W, L, A, 3)
    est_ref, _ = ref.ice_ltmle(W, L, A[..., 0], C[..., 0], Y[..., 0], gs, *cat_ref_g)
    assert abs(r.est - est_ref) < 1.0 * r.se, (r.est, est_ref, r.se)
