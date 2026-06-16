"""P2: encoding.encode / decode vs the frozen oracle + round-trip identity.

FIXES the P2 encoding API. Codex implements glboot.encoding to make it green.
encoding.py MUST build its own DFT (no `import oracle`); these tests assert the
two independent realizations agree (PLAN §4 dual-realization rule).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, oracle, params
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _rand_matrices(par, rng, mag=1.0):
    shape = (par.phi_p, par.n, par.n)
    return rng.uniform(-mag, mag, shape) + 1j * rng.uniform(-mag, mag, shape)


def test_encode_matches_oracle(toy_a, backend):
    rng = np.random.default_rng(11)
    M = _rand_matrices(toy_a, rng)
    delta = 2 ** 14
    got = encoding.encode(M, toy_a, delta, backend).to_coeffs()
    oracle.assert_close(got, oracle.encode(M, toy_a, delta))


def test_decode_matches_oracle(toy_a, backend):
    rng = np.random.default_rng(12)
    coeffs = (rng.integers(-3, 4, (toy_a.n, toy_a.n, toy_a.phi_p))
              + 1j * rng.integers(-3, 4, (toy_a.n, toy_a.n, toy_a.phi_p)))
    m = RingElement.from_coeffs(coeffs, Ring.Rp, backend)
    delta = 7.0
    got = encoding.decode(m, toy_a, delta)
    oracle.assert_close(got, oracle.decode(m.to_coeffs(), toy_a, delta))


def test_encode_decode_roundtrip(toy_a, backend):
    """encode . decode = id within rounding error (DESIGN §5 contract)."""
    rng = np.random.default_rng(13)
    M = _rand_matrices(toy_a, rng)
    delta = 2 ** 16
    m = encoding.encode(M, toy_a, delta, backend)
    oracle.assert_close(encoding.decode(m, toy_a, delta), M, atol=1e-3, rtol=0)


def test_encode_yields_gaussian_int_rp_element(toy_a, backend):
    rng = np.random.default_rng(14)
    M = _rand_matrices(toy_a, rng)
    m = encoding.encode(M, toy_a, 2 ** 12, backend)
    assert m.ring is Ring.Rp
    c = m.to_coeffs()
    assert c.shape == (toy_a.n, toy_a.n, toy_a.phi_p)
    assert np.allclose(c.real, np.round(c.real)) and np.allclose(c.imag, np.round(c.imag))
