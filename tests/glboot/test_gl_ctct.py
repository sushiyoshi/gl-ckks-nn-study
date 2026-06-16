"""P3b: ct-ct matrix multiplication (Theorem 9, 4-component trace).

FIXES the P3b API. Codex implements gl_native_ops.matmul_ct_ct + the
'(s,s*,ss*)' branch of rlwe.decrypt. KS back to 's' is deferred to P7 (DEC-6 ii):
the 4-component ciphertext is verified by decrypting under the (s, s*, s.s*) key
tuple, which decrypt DERIVES from the secret (like '(s,s2)' derives s^2).

Derivation (validated against the exact reference):
  s_star = conj(s)|_{X->Y^-1, W->W^-1}
  d0=bA(*)bB, d1=aA(*)bB, d2=bA(*)aB, d3=aA(*)aB
  m = d0 + d1 s + d2 s_star + d3 (s s_star)  ->  decode at Delta^2 = A @ B^H.
Scale: delta = 2^10, |M| <= 1 (product scale Delta^2 < q/2); signal ~3, noise ~4e-2.
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, gl_native_ops as gl, oracle, rlwe
from glboot.backend import NaiveZiBackend

D = 2 ** 10


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _mats(par, rng, mag=1.0):
    sh = (par.phi_p, par.n, par.n)
    return rng.uniform(-mag, mag, sh) + 1j * rng.uniform(-mag, mag, sh)


def test_matmul_ct_ct_structure(toy_a, backend):
    rng = np.random.default_rng(41)
    sk = rlwe.keygen(toy_a, backend, rng)
    A, B = _mats(toy_a, rng), _mats(toy_a, rng)
    ctA = rlwe.encrypt(encoding.encode(A, toy_a, D, backend), sk, toy_a, backend, rng)
    ctB = rlwe.encrypt(encoding.encode(B, toy_a, D, backend), sk, toy_a, backend, rng)
    res = gl.matmul_ct_ct(ctA, ctB)
    assert res.key_type == "(s,s*,ss*)" and len(res.parts) == 4


def test_matmul_ct_ct_is_A_BH(toy_a, backend):
    """decrypt under (s, s*, s.s*) then decode at Delta^2 == A @ B^H (Th.9)."""
    rng = np.random.default_rng(42)
    sk = rlwe.keygen(toy_a, backend, rng)
    A, B = _mats(toy_a, rng), _mats(toy_a, rng)
    ctA = rlwe.encrypt(encoding.encode(A, toy_a, D, backend), sk, toy_a, backend, rng)
    ctB = rlwe.encrypt(encoding.encode(B, toy_a, D, backend), sk, toy_a, backend, rng)
    res = gl.matmul_ct_ct(ctA, ctB)
    out = encoding.decode(rlwe.decrypt(res, sk), toy_a, D ** 2)
    oracle.assert_close(out, oracle.matmul(A, B), atol=1e-1, rtol=0)


def test_ctct_matches_ctpt(toy_a, backend):
    """ct-ct with B must agree with ct-pt against the plaintext mu=encode(B)."""
    rng = np.random.default_rng(43)
    sk = rlwe.keygen(toy_a, backend, rng)
    A, B = _mats(toy_a, rng), _mats(toy_a, rng)
    ctA = rlwe.encrypt(encoding.encode(A, toy_a, D, backend), sk, toy_a, backend, rng)
    mu = encoding.encode(B, toy_a, D, backend)
    ctB = rlwe.encrypt(mu, sk, toy_a, backend, rng)
    out_cc = encoding.decode(rlwe.decrypt(gl.matmul_ct_ct(ctA, ctB), sk), toy_a, D ** 2)
    out_cp = encoding.decode(rlwe.decrypt(gl.matmul_ct_pt(ctA, mu, toy_a), sk), toy_a, D ** 2)
    oracle.assert_close(out_cc, out_cp, atol=1e-1, rtol=0)
