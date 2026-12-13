"""Degenerate data, positivity and weight diagnostics (B4)."""
import numpy as np
import pytest

import dltmle

LIN = {"max_epochs": 5}
TINY = {"dim_model": 8, "num_layers": 1, "nhead": 2, "dropout": 0.0, "max_epochs": 2,
        "batch_size": 256}


def _base(n=600, tau=3, seed=0):
    return dltmle.example_dgp(np.random.default_rng(seed), n=n, tau=tau)


@pytest.mark.parametrize("estimator,hp", [("linear", LIN), ("dltmle", TINY)])
def test_everyone_censored_at_t0_gives_nan(estimator, hp):
    W, L, A, _, _ = _base()
    C = np.ones_like(A)
    Y = np.zeros_like(A)
    r = dltmle.estimate(W, L, A, C, Y, 0, estimator=estimator, hparams=hp, device="cpu")
    assert np.isnan(r.psi) and np.isnan(r.se)
    assert any("not identified" in w for w in r.diagnostics["warnings"])
    assert r.diagnostics["jobs"][0]["weights"]["unidentified_time_indices"] == [0]


def test_no_follower_at_later_time_gives_nan():
    """Everybody deviates from 'always treat' at t=1 -> not identified."""
    W, L, _, _, _ = _base()
    n, tau = W.shape[0], 3
    A = np.zeros((n, tau, 1)); A[:, 0] = 1
    C = np.zeros_like(A); Y = np.zeros_like(A)
    Y[: n // 10, 0] = 1; Y = np.maximum.accumulate(Y, axis=1)
    r = dltmle.estimate(W, L, A, C, Y, 1, estimator="linear", hparams=LIN, device="cpu")
    assert np.isnan(r.psi)
    assert r.diagnostics["jobs"][0]["weights"]["unidentified_time_indices"] == [1]


def test_everyone_has_event_at_t0():
    W, L, A, _, _ = _base()
    C = np.zeros_like(A)
    Y = np.ones_like(A)
    r = dltmle.estimate(W, L, A, C, Y, 1, estimator="linear", hparams=LIN, device="cpu")
    assert r.psi == pytest.approx(1.0)
    assert r.se == pytest.approx(0.0, abs=1e-12)
    warns = r.diagnostics["warnings"]
    assert not any("clipped" in w or "eps" in w or "positivity" in w for w in warns), warns
    wt = r.diagnostics["jobs"][0]["weights"]
    assert wt["frac_clipped"] == 0.0
    assert wt["per_time"][1]["n_at_risk"] == 0


def test_no_events():
    W, L, A, C, _ = _base()
    Y = np.zeros_like(A)
    r = dltmle.estimate(W, L, A, C, Y, 0, estimator="linear", hparams=LIN, device="cpu")
    assert r.psi == pytest.approx(0.0, abs=1e-6)
    assert any("SE = 0" in w for w in r.diagnostics["warnings"])


def test_tau_one():
    W, L, A, C, Y = _base(tau=1)
    r = dltmle.estimate(W, L, A, C, Y, 0, estimator="linear", hparams=LIN, device="cpu")
    assert 0 < r.psi < 1 and r.se > 0


def test_structural_positivity_violation_is_detected():
    W, L, A, C, Y = _base(n=2000, tau=3)
    A = np.repeat((W > 1.5).astype(float)[:, None, :], 3, axis=1)   # deterministic in W
    r = dltmle.estimate(W, L, A, C, Y, 1, estimator="linear", device="cpu")
    warns = r.diagnostics["warnings"]
    assert any("structural positivity violation" in w for w in warns), warns
    d0 = r.diagnostics["jobs"][0]["weights"]["per_time"][0]
    assert d0["frac_p_regime_below_0.01"] > 0.5
    assert d0["n_following"] == int((W > 1.5).sum() - (C[:, 0, 0] > 0)[W[:, 0] > 1.5].sum())


def test_no_spurious_positivity_warning_on_example_dgp():
    W, L, A, C, Y = _base(n=2000, tau=4)
    r = dltmle.estimate(W, L, A, C, Y, {"a1": 1, "a0": 0}, estimator="linear", device="cpu")
    assert not any("structural positivity violation" in w for w in r.diagnostics["warnings"])


def test_per_time_weight_diagnostics_consistent():
    W, L, A, C, Y = _base(n=1000, tau=4)
    r = dltmle.estimate(W, L, A, C, Y, 1, estimator="linear", device="cpu")
    wt = r.diagnostics["jobs"][0]["weights"]
    pt = wt["per_time"]
    assert len(pt) == 4
    assert pt[0]["n_entering"] == 1000
    for a, b in zip(pt[:-1], pt[1:]):
        assert b["n_entering"] <= a["n_following"]
        assert a["n_following"] <= a["n_entering"]
    for d in pt:
        assert 0 < d["weights"]["ess"] <= d["weights"]["n_nonzero"] + 1e-9
    assert wt["n_followers"] == wt["n_nonzero"]
