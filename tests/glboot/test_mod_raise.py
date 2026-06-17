"""P6a: q0-level encryption + ModRaise (lift q0 -> Q reveals m + q0*I).

FIXES the P6a API. Codex implements rlwe.encrypt_at, mod_raise.mod_raise and
mod_raise.i_norm_stats. Naive model: backend modulus is the large Q; a q0-level
ct has coefficients centered mod q0; over R_Q its decryption is m + q0*I (I
integer); centering mod q0 recovers m. CtS/EvalMod/StC wrapping is P6b.
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, mod_raise, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

Q0 = 2 ** 16          # input level (q0 << Q ~ 2^30)
DELTA = 2 ** 8        # message coeffs small relative to q0/2


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _cen(arr, q):
    r = np.round(arr.real).astype(np.int64) % q
    r = np.where(r >= (q + 1) // 2, r - q, r)
    im = np.round(arr.imag).astype(np.int64) % q
    im = np.where(im >= (q + 1) // 2, im - q, im)
    return r + 1j * im


def _msg(par, backend, rng):
    M = rng.uniform(-1, 1, (par.phi_p, par.n, par.n)) + 0j
    return encoding.encode(M, par, DELTA, backend)


def test_encrypt_at_decrypts_mod_q0(toy_a, backend):
    rng = np.random.default_rng(120)
    sk = rlwe.keygen(toy_a, backend, rng)
    m = _msg(toy_a, backend, rng)
    ct = rlwe.encrypt_at(m, sk, Q0, toy_a, backend, rng)
    # coefficients are centered mod q0
    for part in ct.parts:
        c = part.to_coeffs()
        assert np.abs(c.real).max() <= Q0 // 2 and np.abs(c.imag).max() <= Q0 // 2
    # decrypt mod q0 recovers m
    raw = (ct.parts[0] + ct.parts[1] * sk.s).to_coeffs()
    assert np.abs(_cen(raw, Q0) - m.to_coeffs()).max() == 0


def test_mod_raise_reveals_m_plus_q0_I(toy_a, backend):
    rng = np.random.default_rng(121)
    sk = rlwe.keygen(toy_a, backend, rng)
    m = _msg(toy_a, backend, rng)
    ct = rlwe.encrypt_at(m, sk, Q0, toy_a, backend, rng)
    mr = mod_raise.mod_raise(ct, Q0, toy_a, backend)
    raw = (mr.parts[0] + mr.parts[1] * sk.s).to_coeffs()     # over R_Q
    I = (raw - m.to_coeffs()) / Q0
    assert np.allclose(I, np.round(I))                       # I integer
    assert np.abs(_cen(raw, Q0) - m.to_coeffs()).max() == 0  # centering recovers m


def test_i_norm_stats(toy_a, backend):
    rng = np.random.default_rng(122)
    sk = rlwe.keygen(toy_a, backend, rng)
    m = _msg(toy_a, backend, rng)
    mr = mod_raise.mod_raise(rlwe.encrypt_at(m, sk, Q0, toy_a, backend, rng), Q0, toy_a, backend)
    stats = mod_raise.i_norm_stats(mr, m, sk, Q0)
    raw = (mr.parts[0] + mr.parts[1] * sk.s).to_coeffs()
    expected = int(np.abs(np.round((raw - m.to_coeffs()) / Q0)).max())
    assert stats["i_norm_inf"] == expected
