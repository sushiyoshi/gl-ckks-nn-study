"""P2: leveled_ops add / sub / hadamard match slot operations (naive single q).

decode is a ring hom (RN §1), so slot ops are elementwise:
  add  -> M1 + M2 ;  sub -> M1 - M2 ;  hadamard -> M1 (.*) M2.
hadamard is the un-relinearized tensor (key '(s,s2)'), scale Delta^2 -> decode
at DELTA**2. rescale is deferred to P7 (RNS) and must raise NotImplementedError.
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, leveled_ops, oracle, params, rlwe
from glboot.backend import NaiveZiBackend

DELTA = 2 ** 14        # add/sub
DELTA_H = 2 ** 11      # hadamard (smaller: product scale Delta^2 must stay < q/2)


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _setup(par, backend, rng, mag, delta):
    sk = rlwe.keygen(par, backend, rng)
    shape = (par.phi_p, par.n, par.n)
    M1 = rng.uniform(-mag, mag, shape) + 1j * rng.uniform(-mag, mag, shape)
    M2 = rng.uniform(-mag, mag, shape) + 1j * rng.uniform(-mag, mag, shape)
    c1 = rlwe.encrypt(encoding.encode(M1, par, delta, backend), sk, par, backend, rng)
    c2 = rlwe.encrypt(encoding.encode(M2, par, delta, backend), sk, par, backend, rng)
    return sk, M1, M2, c1, c2


def test_add_matches_slot_sum(toy_a, backend):
    rng = np.random.default_rng(21)
    sk, M1, M2, c1, c2 = _setup(toy_a, backend, rng, 1.0, DELTA)
    s = leveled_ops.add(c1, c2)
    assert s.key_type == "s"
    out = encoding.decode(rlwe.decrypt(s, sk), toy_a, DELTA)
    oracle.assert_close(out, M1 + M2, atol=1e-2, rtol=0)


def test_sub_matches_slot_diff(toy_a, backend):
    rng = np.random.default_rng(22)
    sk, M1, M2, c1, c2 = _setup(toy_a, backend, rng, 1.0, DELTA)
    out = encoding.decode(rlwe.decrypt(leveled_ops.sub(c1, c2), sk), toy_a, DELTA)
    oracle.assert_close(out, M1 - M2, atol=1e-2, rtol=0)


def test_hadamard_matches_slot_product(toy_a, backend):
    rng = np.random.default_rng(23)
    sk, M1, M2, c1, c2 = _setup(toy_a, backend, rng, 0.5, DELTA_H)
    h = leveled_ops.hadamard(c1, c2)
    assert h.key_type == "(s,s2)" and len(h.parts) == 3
    out = encoding.decode(rlwe.decrypt(h, sk), toy_a, DELTA_H ** 2)
    oracle.assert_close(out, M1 * M2, atol=5e-2, rtol=0)


def test_rescale_deferred_to_p7(toy_a, backend):
    rng = np.random.default_rng(24)
    sk, M1, M2, c1, c2 = _setup(toy_a, backend, rng, 1.0, DELTA)
    with pytest.raises(NotImplementedError):
        leveled_ops.rescale(c1)
