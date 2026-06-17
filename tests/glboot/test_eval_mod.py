"""P5c: homomorphic EvalMod = evaluate the Approximator on the slots.

FIXES the P5c API. Codex implements eval_mod.evaluate_on_slots as the Chebyshev
forward recurrence with affine map + IDEAL relin+rescale stand-ins (decrypt +
re-encrypt via sk; P7 makes them gadget KS / RNS rescale). Ground truth =
functional.evaluate (cleartext). The result decodes (at delta -- ideal rescale
keeps the scale) to f(slots) for any degree.

Scale: delta = 2^14 (large -> low input slot noise; ideal rescale holds it).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, eval_mod, functional as fn, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

DELTA = 2 ** 14


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


@pytest.mark.parametrize("degree", [7, 15, 31])
def test_eval_silu_matches_cleartext(toy_a, backend, degree):
    rng = np.random.default_rng(110)
    sk = rlwe.keygen(toy_a, backend, rng)
    iv = (-3.0, 3.0)
    ap = fn.silu_approximator(iv, degree=degree)
    M = rng.uniform(-2.5, 2.5, (toy_a.phi_p, toy_a.n, toy_a.n)) + 0j
    ct = rlwe.encrypt(encoding.encode(M, toy_a, DELTA, backend), sk, toy_a, backend, rng)
    res = eval_mod.evaluate_on_slots(ct, ap, sk, toy_a, backend, rng, delta=DELTA)
    assert res.key_type == "s"
    out = encoding.decode(rlwe.decrypt(res, sk), toy_a, DELTA)
    oracle.assert_close(out, fn.evaluate(ap, M), atol=3e-2, rtol=0)


def test_eval_mod_reduction_instance(toy_a, backend):
    """The CKKS-style modular reduction is ONE Approximator instance (DEC-7/8):
    evaluate_on_slots with mod_reduction_approximator matches the scaled sine."""
    rng = np.random.default_rng(111)
    sk = rlwe.keygen(toy_a, backend, rng)
    q0, K = 1.0, 2
    ap = fn.mod_reduction_approximator(q0=q0, K=K, degree=31)
    M = rng.uniform(-(K + 0.4), K + 0.4, (toy_a.phi_p, toy_a.n, toy_a.n)) + 0j
    ct = rlwe.encrypt(encoding.encode(M, toy_a, DELTA, backend), sk, toy_a, backend, rng)
    res = eval_mod.evaluate_on_slots(ct, ap, sk, toy_a, backend, rng, delta=DELTA)
    out = encoding.decode(rlwe.decrypt(res, sk), toy_a, DELTA)
    oracle.assert_close(out, fn.evaluate(ap, M), atol=5e-2, rtol=0)
