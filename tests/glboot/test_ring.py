"""P1: NaiveZiBackend + ring.RingElement vs frozen ground truth + slot identities.

This test FIXES the P1 public API. Codex implements `glboot.ring` and
`glboot.backend.NaiveZiBackend` to make it green. Requires numpy.

API contract (see docs/DESIGN.md §3):
  backend = NaiveZiBackend(modulus=q)          # single prime; centered to_coeffs
  a = RingElement.from_coeffs(coeffs, Ring.Rp, backend)   # coeffs: complex ndarray
  (a * b).to_coeffs()  -> complex ndarray (centered representative)
  a + b, a.conjugate(), a.substitute(mapping)
  mapping: var -> (target_var, exponent_multiplier), applied SIMULTANEOUSLY, e.g.
    transpose      {'X':('Y',1), 'Y':('X',1)}
    rotateX(d=1)   {'X':('X',5)}                      # X -> X^{5^1}
    Hermitian-subst{'X':('Y',-1),'Y':('X',-1),'W':('W',-1)}  (after .conjugate())
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from glboot import oracle, params
from glboot.ring import RingElement, Ring          # implemented by Codex (P1)
from glboot.backend import NaiveZiBackend           # implemented by Codex (P1)

VEC = os.path.join(os.path.dirname(__file__), "vectors")


@pytest.fixture
def ring_vec():
    with open(os.path.join(VEC, "ring_toy_a.json")) as fh:
        return json.load(fh)


def _arr(nested):
    """JSON nested [re,im] -> complex ndarray."""
    a = np.array(nested, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


@pytest.fixture
def backend():
    return NaiveZiBackend(modulus=params.toy_a().primes[0])


def _elt(coeffs, backend):
    return RingElement.from_coeffs(coeffs, Ring.Rp, backend)


def test_product_matches_vector(ring_vec, backend):
    a = _elt(_arr(ring_vec["a"]), backend)
    b = _elt(_arr(ring_vec["b"]), backend)
    oracle.assert_close((a * b).to_coeffs(), _arr(ring_vec["mul_ab"]))


def test_conjugate_matches_vector(ring_vec, backend):
    a = _elt(_arr(ring_vec["a"]), backend)
    oracle.assert_close(a.conjugate().to_coeffs(), _arr(ring_vec["conj_a"]))


def test_transpose_matches_vector(ring_vec, backend):
    a = _elt(_arr(ring_vec["a"]), backend)
    got = a.substitute({"X": ("Y", 1), "Y": ("X", 1)}).to_coeffs()
    oracle.assert_close(got, _arr(ring_vec["transpose_a"]))


def test_hermitian_matches_vector(ring_vec, backend):
    a = _elt(_arr(ring_vec["a"]), backend)
    got = a.conjugate().substitute({"X": ("Y", -1), "Y": ("X", -1), "W": ("W", -1)}).to_coeffs()
    oracle.assert_close(got, _arr(ring_vec["hermitian_a"]))


def test_rotateX_matches_vector(ring_vec, backend):
    a = _elt(_arr(ring_vec["a"]), backend)
    got = a.substitute({"X": ("X", 5)}).to_coeffs()
    oracle.assert_close(got, _arr(ring_vec["rotateX_a_delta1"]))


def test_ring_homomorphism_slotwise(ring_vec, backend, toy_a):
    """decode is a ring hom: decode(a*b) == decode(a) (Hadamard) decode(b) (RN §1)."""
    a = _elt(_arr(ring_vec["a"]), backend)
    b = _elt(_arr(ring_vec["b"]), backend)
    ca, cb, cab = _arr(ring_vec["a"]), _arr(ring_vec["b"]), (a * b).to_coeffs()
    # oracle.decode expects coeffs[a,b,d] (X,Y,W); returns M[l,j,k]
    Ma, Mb = oracle.decode(ca, toy_a), oracle.decode(cb, toy_a)
    Mab = oracle.decode(cab, toy_a)
    oracle.assert_close(Mab, Ma * Mb)


def test_centered_to_coeffs_is_exact_for_small(ring_vec, backend):
    """Tiny Gaussian-int coeffs round-trip exactly through the single modulus."""
    a = _elt(_arr(ring_vec["a"]), backend)
    oracle.assert_close(a.to_coeffs(), _arr(ring_vec["a"]))
