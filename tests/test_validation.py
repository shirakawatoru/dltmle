"""Input validation of the array API and cummax-based risk sets (B3)."""
import numpy as np
import pytest
import torch

import dltmle
from dltmle.function.fit import _q_loss, _g_loss_parts
from dltmle.model import masks

LIN = {"max_epochs": 5}


@pytest.fixture(scope="module")
def small():
    return dltmle.example_dgp(np.random.default_rng(0), n=400, tau=4)


def _first(x):
    """Index of the first subject whose indicator series has a 1 before the end."""
    return int(np.flatnonzero(x[:, :-1, 0].any(axis=1))[0])


def test_valid_data_accepted(small):
    W, L, A, C, Y = small
    r = dltmle.estimate(W, L, A, C, Y, 0, estimator="linear", hparams=LIN, device="cpu")
    assert np.isfinite(r.psi)


def test_non_absorbing_outcome_raises(small):
    W, L, A, C, Y = small
    Y2 = Y.copy()
    i = _first(Y)
    t = int(Y2[i, :, 0].argmax())
    Y2[i, t + 1:] = 0                         # event-interval-only coding
    with pytest.raises(ValueError, match="Y must be absorbing"):
        dltmle.estimate(W, L, A, C, Y2, 0, estimator="linear", hparams=LIN, device="cpu")
    with pytest.raises(ValueError, match="Y must be absorbing"):
        dltmle.fit_linear(0, LIN, W, L, A, C, Y2, a=np.zeros_like(A), verbose=False)
    # the suggested repair restores the valid panel
    np.testing.assert_array_equal(np.maximum.accumulate(Y2, axis=1), Y)


def test_non_absorbing_censoring_raises(small):
    W, L, A, C, Y = small
    C2 = C.copy()
    i = _first(C)
    t = int(C2[i, :, 0].argmax())
    C2[i, t + 1:] = 0
    with pytest.raises(ValueError, match="censoring must be absorbing"):
        dltmle.estimate(W, L, A, C2, Y, 0, estimator="linear", hparams=LIN, device="cpu")


def test_event_on_censoring_row_raises(small):
    W, L, A, C, Y = small
    i = _first(C)
    t = int(C[i, :, 0].argmax())
    for tt in (t, t + 1):                     # same row, and after censoring
        Y2 = Y.copy()
        Y2[i, tt:] = 1
        with pytest.raises(ValueError, match="unobserved once censored"):
            dltmle.estimate(W, L, A, C, Y2, 0, estimator="linear", hparams=LIN, device="cpu")


def test_censoring_code_after_event_is_allowed(small):
    """Rows after the event are ignored, so a censoring code there is harmless."""
    W, L, A, C, Y = small
    i = _first(Y)
    t = int(Y[i, :, 0].argmax())
    C2 = C.copy(); C2[i, t + 1:] = 1
    a = dltmle.estimate(W, L, A, C, Y, 0, estimator="linear", hparams=LIN, device="cpu")
    b = dltmle.estimate(W, L, A, C2, Y, 0, estimator="linear", hparams=LIN, device="cpu")
    assert a.psi == pytest.approx(b.psi, abs=1e-6)


def test_class_code_above_n_classes_raises(small):
    W, L, A, C, Y = small
    C2 = C.copy(); C2[C2 > 0] = 2
    with pytest.raises(ValueError, match="n_censoring=2"):
        dltmle.estimate(W, L, A, C2, Y, 0, n_censoring=2, estimator="linear", hparams=LIN)


def test_masks_are_cummax_based():
    Y = torch.tensor([[0., 1., 0., 0.]])[..., None]       # not absorbing on purpose
    C = torch.tensor([[0., 0., 2., 0.]])[..., None]
    assert masks.no_event_before(Y)[0, :, 0].tolist() == [1, 1, 0, 0]
    assert masks.uncens_before(C)[0, :, 0].tolist() == [1, 1, 1, 0]
    assert masks.uncens_through(C)[0, :, 0].tolist() == [1, 1, 0, 0]


def test_q_loss_ignores_rows_after_event_and_censoring():
    """Rows after the first event / censoring do not enter the Q / g losses,
    even with a non-absorbing coding (masks agree between Q and g losses)."""
    torch.manual_seed(0)
    B, T = 3, 4
    Y_abs = torch.tensor([[0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)[..., None]
    C_abs = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.float32)[..., None]
    Y_raw = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)[..., None]
    C_raw = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)[..., None]
    A = torch.randint(0, 2, (B, T, 1)).float()
    lq, lv = torch.randn(B, T, 1), torch.randn(B, T, 1)
    p_A = torch.softmax(torch.randn(B, T, 2), -1)
    p_C = torch.softmax(torch.randn(B, T, 2), -1)
    a = _q_loss(lq, lv, {"C": C_abs, "Y": Y_abs})
    b = _q_loss(lq, lv, {"C": C_raw, "Y": Y_raw})
    assert a.item() == pytest.approx(b.item(), rel=1e-6)
    ga = _g_loss_parts(p_A, p_C, {"A": A, "C": C_abs, "Y": Y_abs})
    gb = _g_loss_parts(p_A, p_C, {"A": A, "C": C_raw, "Y": Y_raw})
    for x, y in zip(ga, gb):
        assert x.item() == pytest.approx(y.item(), rel=1e-6)
