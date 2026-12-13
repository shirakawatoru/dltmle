import numbers

import numpy as np


def _is_scalar(x) -> bool:
    """Real scalars incl. numpy scalars (``np.float32``, ``np.int64``, ...)
    and 0-d arrays; ``bool`` is accepted as a number."""
    if isinstance(x, RALEstimate):
        return False
    if isinstance(x, numbers.Real):
        return True
    return isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "biuf"


class RALEstimate:
    """Regular asymptotically linear estimate ``(est, ic)``.

    Arithmetic with scalars and other :class:`RALEstimate` objects (same
    subjects, same order) propagates the influence curve by the delta method,
    e.g. ``1 - r`` has IC ``-r.ic`` and ``r / (1 - r)`` (odds) has IC
    ``r.ic / (1 - r.est)**2``.  ``se = sqrt(mean(ic**2) / n)``.
    """

    # make numpy scalars on the left (``np.float64(1) - r``) defer to the
    # reflected operators below instead of broadcasting into an object array
    __array_ufunc__ = None

    def __init__(self, est, ic):
        self.est = est
        self.ic = ic
        self.n = len(ic)

    @property
    def se(self):
        return np.sqrt((self.ic ** 2).mean() / self.n)

    # operations with the delta method

    def _check(self, other):
        assert self.n == other.n

    @staticmethod
    def _type_error(op, a, b):
        return TypeError("Unsupported operand type(s) for {}: '{}' and '{}'".format(
            op, type(a).__name__, type(b).__name__))

    def __add__(self, other):
        if _is_scalar(other):
            return RALEstimate(self.est + float(other), self.ic)
        if isinstance(other, RALEstimate):
            self._check(other)
            return RALEstimate(self.est + other.est, self.ic + other.ic)
        raise self._type_error("+", self, other)

    def __sub__(self, other):
        if _is_scalar(other):
            return RALEstimate(self.est - float(other), self.ic)
        if isinstance(other, RALEstimate):
            self._check(other)
            return RALEstimate(self.est - other.est, self.ic - other.ic)
        raise self._type_error("-", self, other)

    def __mul__(self, other):
        if _is_scalar(other):
            c = float(other)
            return RALEstimate(self.est * c, self.ic * c)
        if isinstance(other, RALEstimate):
            self._check(other)
            return RALEstimate(self.est * other.est, self.ic * other.est + self.est * other.ic)
        raise self._type_error("*", self, other)

    def __truediv__(self, other):
        if _is_scalar(other):
            c = float(other)
            return RALEstimate(self.est / c, self.ic / c)
        if isinstance(other, RALEstimate):
            self._check(other)
            return RALEstimate(self.est / other.est,
                               self.ic / other.est - self.est * other.ic / other.est ** 2)
        raise self._type_error("/", self, other)

    def __neg__(self):
        return RALEstimate(-self.est, -self.ic)

    def __radd__(self, other):
        if _is_scalar(other):
            return RALEstimate(float(other) + self.est, self.ic)
        raise self._type_error("+", other, self)

    def __rsub__(self, other):
        # c - X  has influence curve  -IC_X
        if _is_scalar(other):
            return RALEstimate(float(other) - self.est, -self.ic)
        raise self._type_error("-", other, self)

    def __rmul__(self, other):
        if _is_scalar(other):
            c = float(other)
            return RALEstimate(c * self.est, c * self.ic)
        raise self._type_error("*", other, self)

    def __rtruediv__(self, other):
        # c / X  has influence curve  -c IC_X / X^2
        if _is_scalar(other):
            c = float(other)
            return RALEstimate(c / self.est, -c * self.ic / self.est ** 2)
        raise self._type_error("/", other, self)

    def __repr__(self):
        est, se = self.est, self.se
        return "estimate: {:.3f}, SE: {:.3f}, 95% CI: ({:.3f}, {:.3f})".format(est, se, est - 1.96 * se, est + 1.96 * se)
