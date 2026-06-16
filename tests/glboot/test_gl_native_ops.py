"""P3 (M1): GL native ciphertext ops on the naive backend.

FIXES the P3 API. Codex implements glboot.gl_native_ops + NaiveZiBackend.star.
KS is semantics-only (DEC-6 i): ops that change the key form decrypt under the
SAME automorphism applied to the secret key -- the test builds that key.

Ground truth:
  star kernel  -> frozen star_toy_a.json + oracle slot relation A @ B^H
  ct ops       -> oracle.decode + oracle.matmul (seeded, tolerance-based)
Scale design (validated against the exact-integer reference):
  ct-pt matmul : delta = 2^10, |M| <= 1, decode at delta**2  (signal ~3, noise ~3e-2)
  automorphisms: delta = 2^14, |M| <= 1                       (noise ~1e-3)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from glboot import encoding, gl_native_ops as gl, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement
from glboot.rlwe import SecretKey

VEC = os.path.join(os.path.dirname(__file__), "vectors")
D_STAR = 2 ** 10
D_AUT = 2 ** 14


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _arr(nested):
    a = np.array(nested, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


def _mats(par, rng, mag=1.0):
    sh = (par.phi_p, par.n, par.n)
    return rng.uniform(-mag, mag, sh) + 1j * rng.uniform(-mag, mag, sh)


# ---- star kernel: frozen vector + slot identity --------------------------
def test_star_matches_frozen_vector(backend):
    with open(os.path.join(VEC, "star_toy_a.json")) as fh:
        v = json.load(fh)
    a = RingElement.from_coeffs(_arr(v["a"]), Ring.Rp, backend)
    b = RingElement.from_coeffs(_arr(v["b"]), Ring.Rp, backend)
    oracle.assert_close(a.star(b).to_coeffs(), _arr(v["star_ab"]))


def test_star_slot_is_A_BH(toy_a, backend):
    """decode(a (*) b) = decode(a) @ decode(b)^H batched (Th.2, DEC-3, no 1/n)."""
    rng = np.random.default_rng(31)
    A, B = _mats(toy_a, rng), _mats(toy_a, rng)
    a = encoding.encode(A, toy_a, D_STAR, backend)
    b = encoding.encode(B, toy_a, D_STAR, backend)
    out = encoding.decode(a.star(b), toy_a, D_STAR ** 2)
    oracle.assert_close(out, oracle.matmul(A, B), atol=1e-1, rtol=0)


# ---- ct-pt matmul --------------------------------------------------------
def test_matmul_ct_pt(toy_a, backend):
    rng = np.random.default_rng(32)
    sk = rlwe.keygen(toy_a, backend, rng)
    A, B = _mats(toy_a, rng), _mats(toy_a, rng)
    ct = rlwe.encrypt(encoding.encode(A, toy_a, D_STAR, backend), sk, toy_a, backend, rng)
    mu = encoding.encode(B, toy_a, D_STAR, backend)
    res = gl.matmul_ct_pt(ct, mu, toy_a)
    assert res.key_type == "s" and len(res.parts) == 2
    out = encoding.decode(rlwe.decrypt(res, sk), toy_a, D_STAR ** 2)
    oracle.assert_close(out, oracle.matmul(A, B), atol=1e-1, rtol=0)


# ---- automorphisms: decrypt under the transformed key (DEC-6 i) ----------
def _enc(par, backend, rng, M):
    sk = rlwe.keygen(par, backend, rng)
    ct = rlwe.encrypt(encoding.encode(M, par, D_AUT, backend), sk, par, backend, rng)
    return sk, ct


def test_transpose(toy_a, backend):
    rng = np.random.default_rng(33)
    M = _mats(toy_a, rng)
    sk, ct = _enc(toy_a, backend, rng, M)
    res = gl.transpose(ct)
    key = SecretKey(s=sk.s.substitute({"X": ("Y", 1), "Y": ("X", 1)}))
    out = encoding.decode(rlwe.decrypt(res, key), toy_a, D_AUT)
    oracle.assert_close(out, M.transpose(0, 2, 1), atol=1e-2, rtol=0)


def test_hermitian(toy_a, backend):
    rng = np.random.default_rng(34)
    M = _mats(toy_a, rng)
    sk, ct = _enc(toy_a, backend, rng, M)
    res = gl.hermitian(ct)
    hmap = {"X": ("Y", -1), "Y": ("X", -1), "W": ("W", -1)}
    key = SecretKey(s=sk.s.conjugate().substitute(hmap))
    out = encoding.decode(rlwe.decrypt(res, key), toy_a, D_AUT)
    oracle.assert_close(out, np.conj(M.transpose(0, 2, 1)), atol=1e-2, rtol=0)


def test_conjugate_deferred_to_p5(toy_a, backend):
    """Bare conjugation (i->-i) is NOT a ring automorphism of Z[i][X]/<X^n-i>
    (phi(X^n-i)=X^n+i!=0), so no fixed key decrypts conjugate(ct) (DEC-5). The
    homomorphic conjugation EvalMod needs (i->-i paired with inversion) is
    defined and verified in P5."""
    rng = np.random.default_rng(35)
    sk, ct = _enc(toy_a, backend, rng, _mats(toy_a, rng))
    with pytest.raises(NotImplementedError):
        gl.conjugate(ct)


@pytest.mark.parametrize("axis,shift_axis", [("X", 1), ("Y", 2), ("W", 0)])
def test_rotate(toy_a, backend, axis, shift_axis):
    rng = np.random.default_rng(36)
    M = _mats(toy_a, rng)
    sk, ct = _enc(toy_a, backend, rng, M)
    res = gl.rotate(ct, axis, 1, toy_a)
    mult = (pow(toy_a.gamma, 1, toy_a.p) if axis == "W"
            else pow(toy_a.x_gen, 1, 4 * toy_a.n))
    key = SecretKey(s=sk.s.substitute({axis: (axis, mult)}))
    out = encoding.decode(rlwe.decrypt(res, key), toy_a, D_AUT)
    oracle.assert_close(out, np.roll(M, -1, axis=shift_axis), atol=1e-2, rtol=0)


# matmul_ct_ct (Theorem 9, 4-component) is covered in test_gl_ctct.py (P3b).
