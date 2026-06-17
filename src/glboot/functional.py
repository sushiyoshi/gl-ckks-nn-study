"""Approximator value object -- the functional-bootstrap injection interface
(DEC-7/8), P5a. PURE CLEARTEXT (numpy); no homomorphic ops, no scale concerns.

EvalMod is generalized to "homomorphically evaluate an arbitrary continuous
function f on the slots" (PLAN §8). The function is described by an Approximator
(basis + coeffs + interval + depth/range metadata); modular reduction (scaled
sine) is ONE instance (func_name='mod_reduction'), SiLU/SwiGLU are others
(P9 demo). eval_mod.evaluate_on_slots (P5b) consumes this object; bootstrap uses
its depth_budget / interval for level management.

The Approximator dataclass below is the FIXED contract. Codex implements the
factories + cleartext `evaluate`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial import chebyshev as C


@dataclass(frozen=True)
class Approximator:
    """Injected continuous-function evaluator. See docs/DESIGN.md §11.

    func_name: 'mod_reduction' | 'silu' | 'swiglu' | ...
    basis: 'chebyshev' (prototype; 'minimax' is a later refinement, DEC-7)
    degree: polynomial degree
    interval: (a, b) input range the approximation is valid on
    coeffs: Chebyshev coefficients on `interval` (length degree+1), real tuple
    double_angle_steps: cos/sin doubling stages (scaled-sine path); 0 = direct
    depth_budget: multiplicative depth = ceil(log2(degree+1)) + double_angle_steps
    """
    func_name: str
    basis: str
    degree: int
    interval: tuple[float, float]
    coeffs: tuple[float, ...]
    double_angle_steps: int
    depth_budget: int


def evaluate(approx: Approximator, x: np.ndarray) -> np.ndarray:
    """Cleartext evaluation of `approx` at points x (the EvalMod oracle).
    Chebyshev value of approx.coeffs mapped onto approx.interval. double_angle
    is 0 in P5a (direct evaluation)."""
    a, b = approx.interval
    t = (2 * np.asarray(x) - (a + b)) / (b - a)
    return C.chebval(t, np.array(approx.coeffs))


def _cheb_fit(f, a: float, b: float, degree: int, n: int = 20000) -> tuple[float, ...]:
    t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    x = 0.5 * (b - a) * t + 0.5 * (b + a)
    coeffs = C.chebfit((2 * x - (a + b)) / (b - a), f(x), degree)
    return tuple(float(c) for c in coeffs)


def _depth_budget(degree: int, double_angle_steps: int = 0) -> int:
    return math.ceil(math.log2(degree + 1)) + double_angle_steps


def mod_reduction_approximator(q0: float, K: int, degree: int = 49,
                               double_angle_steps: int = 0,
                               eps: float = 0.25) -> Approximator:
    """scaled sine (q0/2pi) sin(2pi x / q0) on [-(K+0.5)q0, (K+0.5)q0], as a
    DIRECT Chebyshev approximation (DEC-7: no arcsine composition). Approximates
    x -> [x]_{q0} within eps*q0 of each multiple. func_name='mod_reduction'."""
    del eps
    a = -(K + 0.5) * q0
    b = (K + 0.5) * q0
    coeffs = _cheb_fit(lambda x: (q0 / (2 * np.pi)) * np.sin(2 * np.pi * x / q0),
                       a, b, degree)
    return Approximator(
        func_name="mod_reduction",
        basis="chebyshev",
        degree=degree,
        interval=(float(a), float(b)),
        coeffs=coeffs,
        double_angle_steps=double_angle_steps,
        depth_budget=_depth_budget(degree, double_angle_steps),
    )


def silu_approximator(interval: tuple[float, float], degree: int = 31) -> Approximator:
    """SiLU x*sigmoid(x) Chebyshev approximation on `interval`. func_name='silu'."""
    a, b = interval
    coeffs = _cheb_fit(lambda x: x / (1 + np.exp(-x)), a, b, degree)
    return Approximator(
        func_name="silu",
        basis="chebyshev",
        degree=degree,
        interval=(float(a), float(b)),
        coeffs=coeffs,
        double_angle_steps=0,
        depth_budget=_depth_budget(degree),
    )


def swiglu_approximator(interval: tuple[float, float], degree: int = 31) -> Approximator:
    """SwiGLU gate SiLU(x) Chebyshev approximation on `interval` (the elementwise
    nonlinearity; the product with the value path is applied separately).
    func_name='swiglu'."""
    a, b = interval
    coeffs = _cheb_fit(lambda x: x / (1 + np.exp(-x)), a, b, degree)
    return Approximator(
        func_name="swiglu",
        basis="chebyshev",
        degree=degree,
        interval=(float(a), float(b)),
        coeffs=coeffs,
        double_angle_steps=0,
        depth_budget=_depth_budget(degree),
    )
