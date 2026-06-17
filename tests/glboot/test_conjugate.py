"""P5b: homomorphic complex conjugation (DEC-9) = the involution *.

FIXES the P5b API. Codex implements gl_native_ops.conjugate as conj-coeffs THEN
(X->X^-1, Y->Y^-1, W->W^-1) on both ct parts. Pairing i->-i with the inversion
makes it a well-defined automorphism (DEC-5/DEC-9); bare i->-i alone is not.
Verified by decrypting under s* = the same involution applied to the secret
(DEC-6 i): the slots come out complex-conjugated, which EvalMod needs (RN §5.3).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, gl_native_ops as gl, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement
from glboot.rlwe import SecretKey

DELTA = 2 ** 14
INV = {"X": ("X", -1), "Y": ("Y", -1), "W": ("W", -1)}


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _mats(par, rng):
    sh = (par.phi_p, par.n, par.n)
    return rng.uniform(-1, 1, sh) + 1j * rng.uniform(-1, 1, sh)


def test_conjugate_conjugates_slots(toy_a, backend):
    rng = np.random.default_rng(90)
    M = _mats(toy_a, rng)
    sk = rlwe.keygen(toy_a, backend, rng)
    ct = rlwe.encrypt(encoding.encode(M, toy_a, DELTA, backend), sk, toy_a, backend, rng)
    res = gl.conjugate(ct)
    assert res.key_type == "s"
    key = SecretKey(s=sk.s.conjugate().substitute(INV))      # s* = involution of s
    out = encoding.decode(rlwe.decrypt(res, key), toy_a, DELTA)
    oracle.assert_close(out, np.conj(M), atol=1e-2, rtol=0)


def test_conjugate_is_involution_on_plaintext(toy_a, backend):
    """The involution applied twice is the identity (decode round-trips)."""
    rng = np.random.default_rng(91)
    M = _mats(toy_a, rng)
    m = encoding.encode(M, toy_a, DELTA, backend)
    m_ss = m.conjugate().substitute(INV).conjugate().substitute(INV)
    oracle.assert_close(encoding.decode(m_ss, toy_a, DELTA), M, atol=1e-2, rtol=0)
