"""P2: RLWE keygen / encrypt / decrypt over R'_q (naive single modulus).

FIXES the P2 rlwe API. Ground truth = the frozen oracle (decode); tests are
seeded + tolerance-based (fresh ct noise). Scale design (validated by the
architect against the exact-integer reference):
  enc/dec & add : delta = 2^14, |M| <= 1, ternary error -> slot err ~1e-3
  hadamard      : delta = 2^11, |M| <= 0.5 (see test_leveled.py)
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, oracle, params, rlwe
from glboot.backend import NaiveZiBackend

DELTA = 2 ** 14


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _rand_matrices(par, rng, mag=1.0):
    shape = (par.phi_p, par.n, par.n)
    return rng.uniform(-mag, mag, shape) + 1j * rng.uniform(-mag, mag, shape)


def test_secret_is_ternary_and_y_constant(toy_a, backend):
    sk = rlwe.keygen(toy_a, backend, np.random.default_rng(1))
    c = sk.s.to_coeffs()
    assert c.shape == (toy_a.n, toy_a.n, toy_a.phi_p)
    # Y-constant: support only at Y-degree 0
    assert np.allclose(c[:, 1:, :], 0)
    # ternary
    assert set(np.unique(c.real)).issubset({-1.0, 0.0, 1.0})
    assert set(np.unique(c.imag)).issubset({-1.0, 0.0, 1.0})


def test_encrypt_decrypt_roundtrip(toy_a, backend):
    rng = np.random.default_rng(7)
    sk = rlwe.keygen(toy_a, backend, rng)
    M = _rand_matrices(toy_a, rng)
    m = encoding.encode(M, toy_a, DELTA, backend)
    ct = rlwe.encrypt(m, sk, toy_a, backend, rng)
    assert ct.key_type == "s" and len(ct.parts) == 2
    out = encoding.decode(rlwe.decrypt(ct, sk), toy_a, DELTA)
    oracle.assert_close(out, M, atol=1e-2, rtol=0)


def test_decrypt_recovers_m_plus_small_noise(toy_a, backend):
    """decrypt(ct) = m + e, with ||e||_inf small (coeff level, before decode)."""
    rng = np.random.default_rng(8)
    sk = rlwe.keygen(toy_a, backend, rng)
    M = _rand_matrices(toy_a, rng)
    m = encoding.encode(M, toy_a, DELTA, backend)
    ct = rlwe.encrypt(m, sk, toy_a, backend, rng, err_bound=1)
    diff = rlwe.decrypt(ct, sk).to_coeffs() - m.to_coeffs()
    # |e| per (re,im) entry bounded by err_bound; allow a tiny margin
    assert np.abs(diff.real).max() <= 1 and np.abs(diff.imag).max() <= 1


def test_rlwe_relation_b_plus_as(toy_a, backend):
    """The defining relation b + a*s decodes to M (within noise)."""
    rng = np.random.default_rng(9)
    sk = rlwe.keygen(toy_a, backend, rng)
    M = _rand_matrices(toy_a, rng)
    m = encoding.encode(M, toy_a, DELTA, backend)
    ct = rlwe.encrypt(m, sk, toy_a, backend, rng)
    b, a = ct.parts
    recon = b + a * sk.s            # RingElement arithmetic
    oracle.assert_close(encoding.decode(recon, toy_a, DELTA), M, atol=1e-2, rtol=0)
