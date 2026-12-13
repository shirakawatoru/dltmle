"""Risk-set masks for absorbing outcome / censoring panels.

All losses, the targeting step, the influence curve and the diagnostics use
these helpers so that "at risk" means the same thing everywhere.  The masks
are built from running maxima (``cummax``) of ``Y`` and ``1(C > 0)``, so
they stay correct even if a caller bypasses input validation.

For time ``t`` (0-based):

* ``no_event_before[t]  = 1 - max_{s<t} Y_s``         (alive entering t)
* ``uncens_before[t]    = 1 - max_{s<t} 1(C_s > 0)``  (uncensored entering t)
* ``uncens_through[t]   = 1 - max_{s<=t} 1(C_s > 0)`` (uncensored after C_t)
"""
import numpy as np
import torch


def _shift_right(x, fill):
    """x[:, t] -> x[:, t-1] with ``fill`` at t=0 (works for torch and numpy)."""
    if isinstance(x, torch.Tensor):
        out = torch.full_like(x, fill)
        out[:, 1:] = x[:, :-1]
        return out
    out = np.full_like(x, fill)
    out[:, 1:] = x[:, :-1]
    return out


def ever(x):
    """Running maximum over time (axis 1) of a 0/1 indicator."""
    if isinstance(x, torch.Tensor):
        return torch.cummax(x, dim=1).values
    return np.maximum.accumulate(x, axis=1)


def event_before(Y):
    """``max_{s<t} Y_s`` (1 once an event occurred in an earlier interval)."""
    return _shift_right(ever(Y), 0)


def no_event_before(Y):
    return 1 - event_before(Y)


def censored_flag(C):
    if isinstance(C, torch.Tensor):
        return (C > 0).to(C.dtype if C.is_floating_point() else torch.float32)
    return (np.asarray(C) > 0).astype(np.float64)


def uncens_before(C):
    return 1 - _shift_right(ever(censored_flag(C)), 0)


def uncens_through(C):
    return 1 - ever(censored_flag(C))
