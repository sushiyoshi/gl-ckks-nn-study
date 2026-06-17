"""EvalMod -- homomorphic evaluation of an Approximator on the slots (P5c).

Generalized EvalMod (PLAN §8): apply any Approximator's function f to the slots
of a ciphertext; modular reduction (scaled sine) is ONE instance (DEC-7/8).
Evaluated in the CHEBYSHEV basis via the forward recurrence T_{k+1}=2t T_k - T_{k-1}
(numerically stable; power-basis Horner blows up at high degree), after the affine
map x -> t = (2x-(a+b))/(b-a) onto approx.interval.

NAIVE NOISE-MANAGEMENT IS IDEALIZED (single q can't rescale, and gadget KS is P7;
genuine homomorphic high-degree eval needs large params -- paper §6). So
relinearization and rescaling here are IDEAL stand-ins (decrypt + re-encrypt via
the secret), exactly like rlwe.switch_ideal. This validates the eval STRUCTURE +
Approximator integration at naive; P7/P8 replace relin->gadget KS and
rescale->RNS rescale to make it genuinely homomorphic. (DESIGN §11; the P7
signature takes relin_key/ks_conj instead of sk.)
"""
from __future__ import annotations

import numpy as np

from . import encoding, leveled_ops, rlwe
from .functional import Approximator
from .params import GLParams
from .ring import Ring, RingElement
from .rlwe import Ciphertext


def evaluate_on_slots(ct: Ciphertext, approx: Approximator, sk, par: GLParams,
                      backend, rng, *, delta: float) -> Ciphertext:
    """Homomorphically evaluate `approx` on the slots of `ct` (key 's', scale
    delta). Returns a key-'s' ciphertext at scale delta whose slots are
    f(slots(ct)) for f = the Approximator's function (cleartext oracle =
    functional.evaluate). Chebyshev forward recurrence; ideal relin+rescale
    stand-ins keep the scale at delta (P7 makes these real)."""
    if ct.key_type != "s" or len(ct.parts) != 2:
        raise ValueError("evaluate_on_slots expects a two-part ciphertext with key_type 's'")
    if ct.parts[0].ring is not Ring.Rp:
        raise ValueError("evaluate_on_slots P5c prototype expects an Rp ciphertext")

    def _trivial(m: RingElement) -> Ciphertext:
        zero = RingElement.from_coeffs(np.zeros_like(m.to_coeffs()), m.ring, backend)
        return Ciphertext(parts=(m, zero), level=ct.level, key_type="s")

    def _const(c: float) -> Ciphertext:
        matrices = np.full((par.phi_p, par.n, par.n), c, dtype=complex)
        return _trivial(encoding.encode(matrices, par, delta, backend))

    def _relin(ct3: Ciphertext) -> Ciphertext:
        return rlwe.switch_ideal(ct3, sk, sk, par, backend, rng)

    def _rescale(c: Ciphertext) -> Ciphertext:
        coeffs = rlwe.decrypt(c, sk).to_coeffs()
        scaled = np.round((coeffs / delta).real) + 1j * np.round((coeffs / delta).imag)
        msg = RingElement.from_coeffs(scaled, c.parts[0].ring, backend)
        out = rlwe.encrypt(msg, sk, par, backend, rng)
        return Ciphertext(parts=out.parts, level=c.level, key_type=out.key_type)

    def _mul(c0: Ciphertext, c1: Ciphertext) -> Ciphertext:
        return _rescale(_relin(leveled_ops.hadamard(c0, c1)))

    def _scal(c: Ciphertext, scalar: float) -> Ciphertext:
        return _mul(c, _const(float(scalar)))

    a, b = approx.interval
    coeffs = approx.coeffs
    if len(coeffs) != approx.degree + 1:
        raise ValueError("Approximator.coeffs length must be degree + 1")

    t = _scal(ct, 2.0 / (b - a))
    t = leveled_ops.add(t, _const(-(a + b) / (b - a)))

    t0 = _const(1.0)
    if approx.degree == 0:
        return _scal(t0, coeffs[0])

    t1 = t
    acc = leveled_ops.add(_scal(t0, coeffs[0]), _scal(t1, coeffs[1]))

    prev2, prev1 = t0, t1
    for k in range(2, approx.degree + 1):
        tk = leveled_ops.sub(_scal(_mul(t, prev1), 2.0), prev2)
        acc = leveled_ops.add(acc, _scal(tk, coeffs[k]))
        prev2, prev1 = prev1, tk

    return acc
