"""P4a: R^aux Tr_U matmul (Theorem 4) on the naive backend.

FIXES the P4a API. Codex implements NaiveZiBackend.matmul_aux + aux_ops.matmul_aux.
Ground truth: frozen aux_toy_a.json + the slot identity (oracle.decode_aux):
  decode_aux(a .aux b)[l] = decode_aux(a)[l] @ decode_aux(b)[l]^H   (Th.4, DEC-3).
NAIVE = direct 4-variable (X,W,V,U) trace; Th.5 rank-1 and Cor.3 NTT are P8.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from glboot import aux_ops, oracle
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

VEC = os.path.join(os.path.dirname(__file__), "vectors")


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _arr(nested):
    a = np.array(nested, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


def _raux(coeffs, backend):
    return RingElement.from_coeffs(coeffs, Ring.Raux, backend)


def test_matmul_aux_matches_frozen_vector(backend):
    with open(os.path.join(VEC, "aux_toy_a.json")) as fh:
        v = json.load(fh)
    a = _raux(_arr(v["a"]), backend)
    b = _raux(_arr(v["b"]), backend)
    oracle.assert_close(aux_ops.matmul_aux(a, b, None).to_coeffs(), _arr(v["matmul_aux_ab"]))


def test_matmul_aux_slot_is_A_BH(toy_a, backend):
    """decode_aux(a .aux b)[l] = A^(l) @ B^(l)H (Theorem 4, DEC-3, no 1/n)."""
    rng = np.random.default_rng(40)
    sh = (toy_a.n, toy_a.phi_p, toy_a.phi_p)
    ca = rng.integers(-2, 3, sh) + 1j * rng.integers(-2, 3, sh)
    cb = rng.integers(-2, 3, sh) + 1j * rng.integers(-2, 3, sh)
    a, b = _raux(ca, backend), _raux(cb, backend)
    c = aux_ops.matmul_aux(a, b, toy_a)
    Ma = oracle.decode_aux(a.to_coeffs(), toy_a)
    Mb = oracle.decode_aux(b.to_coeffs(), toy_a)
    Mc = oracle.decode_aux(c.to_coeffs(), toy_a)
    oracle.assert_close(Mc, np.einsum("ljt,lkt->ljk", Ma, np.conj(Mb)))


def test_matmul_aux_via_ringelement_method(toy_a, backend):
    with open(os.path.join(VEC, "aux_toy_a.json")) as fh:
        v = json.load(fh)
    a = _raux(_arr(v["a"]), backend)
    b = _raux(_arr(v["b"]), backend)
    oracle.assert_close(a.matmul_aux(b).to_coeffs(), _arr(v["matmul_aux_ab"]))


def test_matmul_aux_ntt_deferred_to_p8():
    with pytest.raises(NotImplementedError):
        aux_ops.matmul_aux_ntt(None, None)
