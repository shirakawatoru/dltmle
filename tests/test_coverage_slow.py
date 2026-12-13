"""Repeated-simulation coverage checks (slow; run with ``--runslow``).

Linear (correctly specified g) and deep estimators on the binary DGP with
the t=0-augmented covariates (see :func:`tests.test_linear_mle.binaug`).
"""
import numpy as np
import pytest

import dltmle

from .conftest import FAST_HPARAMS
from .test_linear_mle import binaug

pytestmark = pytest.mark.slow


def _summary(est, se, truth):
    est, se = np.asarray(est), np.asarray(se)
    bias = est.mean() - truth
    mcse = est.std(ddof=1) / np.sqrt(len(est))
    cover = np.mean((est - 1.96 * se <= truth) & (truth <= est + 1.96 * se))
    return bias, mcse, cover


@pytest.mark.parametrize("a", [0, 1])
def test_linear_coverage(a, true_psi_0, true_psi_1):
    """Linear (correctly specified g): unbiased, and coverage like the
    textbook ICE-LTMLE on the same data.  An absolute band such as
    [0.91, 0.98] is not usable here: with n=1000 the reference itself
    covers 0.99 (a=0, conservative SE) and 0.88 (a=1, heavy weights)."""
    from dltmle.intervention import resolve_intervention
    from . import reference_ltmle as ref
    truth = true_psi_1 if a == 1 else true_psi_0
    est, se, est_r, se_r = [], [], [], []
    for rep in range(200):
        W, L, A, C, Y = binaug(np.random.default_rng(10_000 + rep), 1000)
        r = dltmle.estimate(W, L, A, C, Y, a, estimator="linear", device="cpu")
        est.append(r.psi); se.append(r.se)
        pa, pc = ref.fit_g(W, L, A[..., 0], C[..., 0], Y[..., 0], 2, 2)
        e, ic = ref.ice_ltmle(W, L, A[..., 0], C[..., 0], Y[..., 0],
                              resolve_intervention(a, W, L, A, 2), pa, pc)
        est_r.append(e); se_r.append(np.sqrt((ic ** 2).mean() / len(ic)))
    bias, mcse, cover = _summary(est, se, truth)
    _, _, cover_ref = _summary(est_r, se_r, truth)
    assert abs(bias) < 3 * mcse, (bias, mcse)
    assert abs(cover - cover_ref) <= 0.05, (cover, cover_ref)
    assert cover >= 0.85, cover
    assert 0.8 <= np.mean(se) / np.std(est, ddof=1) <= 1.3


def test_deep_coverage(true_psi_0):
    est, se = [], []
    for rep in range(100):
        W, L, A, C, Y = binaug(np.random.default_rng(20_000 + rep), 1000)
        r = dltmle.estimate(W, L, A, C, Y, 0, hparams=FAST_HPARAMS, seed=rep, device="cpu")
        est.append(r.psi); se.append(r.se)
    bias, mcse, cover = _summary(est, se, true_psi_0)
    assert abs(bias) < 3 * mcse, (bias, mcse)
    assert cover >= 0.85, cover
