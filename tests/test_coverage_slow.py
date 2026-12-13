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
    truth = true_psi_1 if a == 1 else true_psi_0
    est, se = [], []
    for rep in range(200):
        W, L, A, C, Y = binaug(np.random.default_rng(10_000 + rep), 1000)
        r = dltmle.estimate(W, L, A, C, Y, a, estimator="linear", device="cpu")
        est.append(r.psi); se.append(r.se)
    bias, mcse, cover = _summary(est, se, truth)
    assert abs(bias) < 3 * mcse, (bias, mcse)
    assert 0.91 <= cover <= 0.98, cover


def test_deep_coverage(true_psi_0):
    est, se = [], []
    for rep in range(100):
        W, L, A, C, Y = binaug(np.random.default_rng(20_000 + rep), 1000)
        r = dltmle.estimate(W, L, A, C, Y, 0, hparams=FAST_HPARAMS, seed=rep, device="cpu")
        est.append(r.psi); se.append(r.se)
    bias, mcse, cover = _summary(est, se, true_psi_0)
    assert abs(bias) < 3 * mcse, (bias, mcse)
    assert cover >= 0.85, cover
