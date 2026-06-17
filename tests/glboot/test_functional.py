"""P5a: Approximator value object + cleartext evaluation (the EvalMod injection
interface, DEC-7/8). PURE CLEARTEXT.

FIXES the P5a API. Codex implements functional.evaluate + the factories. The
Approximator dataclass is the fixed contract. Chebyshev least-squares fit on
Chebyshev nodes over `interval`; precision measured as log2(1/max_err).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from glboot import functional as fn


def _scaled_sine(x, q0):
    return (q0 / (2 * np.pi)) * np.sin(2 * np.pi * x / q0)


def _silu(x):
    return x / (1 + np.exp(-x))


def test_mod_reduction_approximator_fields():
    ap = fn.mod_reduction_approximator(q0=1.0, K=4, degree=49)
    assert ap.func_name == "mod_reduction"
    assert ap.basis == "chebyshev"
    assert ap.degree == 49
    assert len(ap.coeffs) == 50
    assert ap.interval == (-4.5, 4.5)
    assert ap.depth_budget == math.ceil(math.log2(50)) + ap.double_angle_steps


def test_mod_reduction_precision():
    """deg-49 scaled sine reaches ~32-bit precision in the eps-band (matches
    the paper's degree choice)."""
    q0, K, eps = 1.0, 4, 0.25
    ap = fn.mod_reduction_approximator(q0=q0, K=K, degree=49, eps=eps)
    xs = np.concatenate([np.linspace(k - eps, k + eps, 200) for k in range(-K, K + 1)])
    err = np.max(np.abs(fn.evaluate(ap, xs) - _scaled_sine(xs, q0)))
    assert -np.log2(err) > 25.0


def test_mod_reduction_precision_grows_with_degree():
    q0, K, eps = 1.0, 4, 0.25
    xs = np.concatenate([np.linspace(k - eps, k + eps, 200) for k in range(-K, K + 1)])
    errs = []
    for deg in (15, 31, 49):
        ap = fn.mod_reduction_approximator(q0=q0, K=K, degree=deg, eps=eps)
        errs.append(np.max(np.abs(fn.evaluate(ap, xs) - _scaled_sine(xs, q0))))
    assert errs[0] > errs[1] > errs[2]      # higher degree -> smaller error


def test_silu_approximator():
    iv = (-8.0, 8.0)
    ap = fn.silu_approximator(iv, degree=31)
    assert ap.func_name == "silu" and ap.interval == iv
    xs = np.linspace(iv[0], iv[1], 4000)
    err = np.max(np.abs(fn.evaluate(ap, xs) - _silu(xs)))
    assert -np.log2(err) > 12.0


def test_swiglu_approximator_gate_is_silu():
    iv = (-8.0, 8.0)
    ap = fn.swiglu_approximator(iv, degree=31)
    assert ap.func_name == "swiglu"
    xs = np.linspace(iv[0], iv[1], 4000)
    err = np.max(np.abs(fn.evaluate(ap, xs) - _silu(xs)))     # gate = SiLU
    assert -np.log2(err) > 12.0


def test_evaluate_matches_chebval_on_interval():
    """evaluate is exactly the Chebyshev value mapped onto the interval."""
    ap = fn.silu_approximator((-8.0, 8.0), degree=15)
    a, b = ap.interval
    xs = np.linspace(a, b, 50)
    ref = np.polynomial.chebyshev.chebval((2 * xs - (a + b)) / (b - a), np.array(ap.coeffs))
    np.testing.assert_allclose(fn.evaluate(ap, xs), ref, atol=1e-9, rtol=0)
