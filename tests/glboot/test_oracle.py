"""P0: numpy oracle vs frozen ground truth + analytic identities.

Requires numpy (pip install numpy). The oracle is the SECOND realization of the
math frozen by gen_vectors.py; this test ensures they agree, and checks the
encode/decode roundtrip and trace normalization (DEC-3).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import oracle


def test_encode_decode_roundtrip(toy_a):
    rng = np.random.default_rng(0)
    M = (rng.integers(-3, 4, size=(toy_a.phi_p, toy_a.n, toy_a.n))
         + 1j * rng.integers(-3, 4, size=(toy_a.phi_p, toy_a.n, toy_a.n))).astype(complex)
    delta = 2.0 ** 20
    c = oracle.encode(M, toy_a, delta)
    Md = oracle.decode(c, toy_a, delta)
    oracle.assert_close(Md, M, atol=1e-4, rtol=1e-4)


def test_trace_Z_lemma1(toy_a):
    rng = np.random.default_rng(1)
    a = (rng.integers(-5, 6, size=(toy_a.n,)) + 1j * rng.integers(-5, 6, size=(toy_a.n,)))
    # Tr_Z = n*[Z^0]; cross-check via root sum (Lemma 5)
    zl = oracle.x_points(toy_a)
    rootsum = sum(a[m] * zl ** m for m in range(toy_a.n)).sum()
    assert abs(oracle.trace_Z(a, toy_a.n) - rootsum) < 1e-6


def test_trace_W_lemma2(toy_a):
    rng = np.random.default_rng(2)
    a = (rng.integers(-4, 5, size=(toy_a.phi_p,)) + 1j * rng.integers(-4, 5, size=(toy_a.phi_p,)))
    el = oracle.w_points(toy_a)
    rootsum = sum(a[m] * el ** m for m in range(toy_a.phi_p)).sum()
    assert abs(oracle.trace_W(a, toy_a.p) - rootsum) < 1e-6


def test_matmul_is_A_Bh_no_factor(toy_a):
    rng = np.random.default_rng(3)
    sh = (toy_a.phi_p, toy_a.n, toy_a.n)
    A = rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
    B = rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
    out = oracle.matmul(A, B)
    for l in range(toy_a.phi_p):
        oracle.assert_close(out[l], A[l] @ np.conj(B[l]).T)


def test_v1_hermitian_gate_numpy(toy_a):
    """GATE (numpy form): Tr_Z(H(f)) == conj(Tr_Z(f)); bare inversion differs."""
    rng = np.random.default_rng(4)
    exposed = False
    for _ in range(200):
        f = rng.integers(-5, 6, size=(toy_a.n,)) + 1j * rng.integers(-5, 6, size=(toy_a.n,))
        f = f.astype(complex)
        tz = oracle.trace_Z(f, toy_a.n)
        tz_H = oracle.trace_Z(oracle.hermitian_Z(f, toy_a.n), toy_a.n)
        tz_B = oracle.trace_Z(oracle.bare_inv_Z(f, toy_a.n), toy_a.n)
        assert abs(tz_H - np.conj(tz)) < 1e-6          # correct Hermitian
        assert abs(tz_B - tz) < 1e-6                   # bare == unconjugated
        if abs(tz_B - np.conj(tz)) > 1e-6:
            exposed = True
    assert exposed


def test_oracle_matches_frozen_vectors(toy_a, vec_toy_a):
    """numpy oracle and pure-Python frozen generator agree (cross-realization)."""
    for s in vec_toy_a["v1_hermitian"]:
        f = np.array([complex(*p) for p in s["f"]])
        tz = oracle.trace_Z(f, toy_a.n)
        assert abs(tz - complex(*s["traceZ"])) < 1e-6
        tz_H = oracle.trace_Z(oracle.hermitian_Z(f, toy_a.n), toy_a.n)
        assert abs(tz_H - complex(*s["traceZ_Hfull"])) < 1e-6


def test_mod_raise_recovers_centered(toy_a):
    q, Q = 257, toy_a.Q
    rng = np.random.default_rng(5)
    m = rng.integers(-(q // 2), q // 2 + 1, size=(toy_a.n,)).astype(complex)
    centered, I = oracle.mod_raise(m, q, Q)
    oracle.assert_close(centered, m)
    assert np.allclose(I, 0)
