"""Unit tests for RALEstimate arithmetic (delta method)."""
import numpy as np
import pytest
from dltmle.ral import RALEstimate


def _make(est, ic_seed=0, n=100):
    """Helper: RALEstimate with given point estimate and random IC."""
    rng = np.random.default_rng(ic_seed)
    ic  = rng.normal(0, 0.1, n)
    ic  = ic - ic.mean() + est * 0.1   # centre around est-proportional value
    return RALEstimate(est, ic)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_constructor():
    r = _make(0.5)
    assert r.est == 0.5
    assert r.n   == 100
    assert r.se  > 0


def test_se_formula():
    n  = 200
    ic = np.ones(n) * 0.5
    r  = RALEstimate(0.3, ic)
    expected_se = np.sqrt((ic ** 2).mean() / n)
    assert np.isclose(r.se, expected_se)


# ---------------------------------------------------------------------------
# Scalar arithmetic
# ---------------------------------------------------------------------------

def test_add_scalar():
    r = _make(0.4)
    r2 = r + 0.1
    assert np.isclose(r2.est, 0.5)
    np.testing.assert_array_equal(r2.ic, r.ic)


def test_radd_scalar():
    r  = _make(0.4)
    r2 = 0.1 + r
    assert np.isclose(r2.est, 0.5)


def test_sub_scalar():
    r  = _make(0.6)
    r2 = r - 0.1
    assert np.isclose(r2.est, 0.5)


def test_rsub_scalar():
    r  = _make(0.3)
    r2 = 1.0 - r
    assert np.isclose(r2.est, 0.7)
    # d(1 - psi) = -d psi  (regression test for B2: the sign was +ic)
    np.testing.assert_array_equal(r2.ic, -r.ic)


def test_mul_scalar():
    r  = _make(0.4)
    r2 = r * 2
    assert np.isclose(r2.est, 0.8)
    np.testing.assert_array_equal(r2.ic, r.ic * 2)


def test_rmul_scalar():
    r  = _make(0.4)
    r2 = 2 * r
    assert np.isclose(r2.est, 0.8)


def test_div_scalar():
    r  = _make(0.8)
    r2 = r / 2
    assert np.isclose(r2.est, 0.4)
    np.testing.assert_array_equal(r2.ic, r.ic / 2)


def test_neg():
    r  = _make(0.5)
    r2 = -r
    assert np.isclose(r2.est, -0.5)
    np.testing.assert_array_equal(r2.ic, -r.ic)


# ---------------------------------------------------------------------------
# RALEstimate × RALEstimate (delta method)
# ---------------------------------------------------------------------------

def test_add_ral():
    a = _make(0.3, ic_seed=0)
    b = _make(0.2, ic_seed=1)
    c = a + b
    assert np.isclose(c.est, 0.5)
    np.testing.assert_array_equal(c.ic, a.ic + b.ic)


def test_sub_ral():
    a = _make(0.7, ic_seed=0)
    b = _make(0.2, ic_seed=1)
    c = a - b
    assert np.isclose(c.est, 0.5)
    np.testing.assert_array_equal(c.ic, a.ic - b.ic)


def test_mul_ral_delta_method():
    a = _make(2.0, ic_seed=0)
    b = _make(3.0, ic_seed=1)
    c = a * b
    assert np.isclose(c.est, 6.0)
    # delta method: IC_c = IC_a * b.est + a.est * IC_b
    expected_ic = a.ic * b.est + a.est * b.ic
    np.testing.assert_array_equal(c.ic, expected_ic)


def test_div_ral_delta_method():
    a = _make(6.0, ic_seed=0)
    b = _make(2.0, ic_seed=1)
    c = a / b
    assert np.isclose(c.est, 3.0)
    expected_ic = a.ic / b.est - a.est * b.ic / b.est ** 2
    np.testing.assert_allclose(c.ic, expected_ic)


def test_mismatched_n_raises():
    a = _make(0.5, n=100)
    b = RALEstimate(0.5, np.ones(50))
    with pytest.raises(AssertionError):
        _ = a + b


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------

def test_repr_contains_estimate():
    r = _make(0.42)
    s = repr(r)
    assert "0.42" in s or "estimate" in s.lower()


# ---------------------------------------------------------------------------
# Delta method vs numerical differentiation (B2 regression tests)
# ---------------------------------------------------------------------------

def _numerical_ic(f, rals, h=1e-6):
    """IC of f(psi_1, ..., psi_k) by central differences: sum_j df/dpsi_j * IC_j."""
    ests = [r.est for r in rals]
    ic = np.zeros_like(rals[0].ic)
    for j, r in enumerate(rals):
        up = list(ests); dn = list(ests)
        up[j] += h; dn[j] -= h
        ic = ic + (f(*up) - f(*dn)) / (2 * h) * r.ic
    return ic


def test_one_minus_r_plus_r_has_zero_se():
    r = _make(0.3)
    s = (1 - r) + r
    assert s.est == pytest.approx(1.0)
    assert s.se == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("name,f,g", [
    ("odds",            lambda r, _: r / (1 - r),                 lambda a, b: a / (1 - a)),
    ("odds_ratio",      lambda a, b: (a / (1 - a)) / (b / (1 - b)), lambda a, b: (a / (1 - a)) / (b / (1 - b))),
    ("survival_ratio",  lambda a, b: (1 - a) / (1 - b),           lambda a, b: (1 - a) / (1 - b)),
    ("a_times_surv_b",  lambda a, b: a * (1 - b),                 lambda a, b: a * (1 - b)),
    ("surv_diff",       lambda a, b: (1 - a) - (1 - b),           lambda a, b: (1 - a) - (1 - b)),
    ("recip",           lambda a, b: 2.0 / a,                     lambda a, b: 2.0 / a),
])
def test_delta_method_matches_numerical(name, f, g):
    a = _make(0.3, ic_seed=0)
    b = _make(0.2, ic_seed=1)
    res = f(a, b)
    assert res.est == pytest.approx(g(a.est, b.est), rel=1e-12)
    np.testing.assert_allclose(res.ic, _numerical_ic(g, [a, b]), rtol=1e-6, atol=1e-10)


def test_odds_ratio_hand_computed():
    a = RALEstimate(0.4, np.array([0.1, -0.2, 0.1]))
    b = RALEstimate(0.2, np.array([0.0, 0.3, -0.3]))
    orr = (a / (1 - a)) / (b / (1 - b))
    # OR = (0.4/0.6)/(0.2/0.8) = 8/3; dlog OR = dA/(A(1-A)) - dB/(B(1-B))
    assert orr.est == pytest.approx(8 / 3)
    dlog = a.ic / (0.4 * 0.6) - b.ic / (0.2 * 0.8)
    np.testing.assert_allclose(orr.ic, 8 / 3 * dlog, rtol=1e-12)


@pytest.mark.parametrize("c", [np.float32(1.0), np.float64(1.0), np.int64(1), np.array(1.0)])
def test_numpy_scalars(c):
    r = _make(0.3)
    for res, est, ic in [
        (c - r, 0.7, -r.ic), (r - c, -0.7, r.ic), (c + r, 1.3, r.ic), (r + c, 1.3, r.ic),
        (c * r, 0.3, r.ic), (r * c, 0.3, r.ic), (r / c, 0.3, r.ic),
        (c / r, 1 / 0.3, -r.ic / 0.09),
    ]:
        assert isinstance(res, RALEstimate)
        assert res.est == pytest.approx(est, rel=1e-6)
        np.testing.assert_allclose(res.ic, ic, rtol=1e-6)
