"""P4c: CtS W-axis inverse DFT (Theorem 8, R^aux) for phi(p)==n (toy-A).

FIXES the P4c API. Codex extends keygen/encrypt to R^aux, adds the R^aux branch
of gl_native_ops.hermitian and encoding.encode_dft_matrix('uW_inv'), and
implements cts.cts_w_axis. KS is the ideal stand-in (DEC-6 i); gadget KS=P7.
phi(p)!=n branches (toy-B pad / grouping) are P4c-2.

Ground truth = oracle (seeded, tolerance). The V-packed input
  ct_ext_v = sum_j m_j(X,W) * V^j   (an R^aux ct, key 's' over R)
after cts_w_axis decrypts so each V^j (X,W)-slice decodes (at Delta^2) to
  M_j @ U_W^{-1T}   (Theorem 8, right-mult, RN §5.2).
Scale: delta = 2^8.
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import cts, encoding, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

DELTA = 2 ** 8


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def test_keygen_raux_is_v_constant(toy_a, backend):
    sk = rlwe.keygen(toy_a, backend, np.random.default_rng(1), ring=Ring.Raux)
    c = sk.s.to_coeffs()
    assert c.shape == (toy_a.n, toy_a.phi_p, toy_a.phi_p)
    assert np.allclose(c[:, :, 1:], 0)                  # support only V^0
    assert set(np.unique(c.real)).issubset({-1.0, 0.0, 1.0})


def test_encode_dft_matrix_uW_inv(toy_a, backend):
    """uW encodes U_W^{-1} into (W,V) slots, constant across X (X^0 support)."""
    uW = encoding.encode_dft_matrix("uW_inv", toy_a, DELTA, backend)
    assert uW.ring is Ring.Raux
    M = oracle.decode_aux(uW.to_coeffs(), toy_a, DELTA)     # (n, phi, phi)
    ref = oracle.uW_inv(toy_a)
    # plain-round encode at Delta=2^8 has ~1.7e-2 matrix error (honest tolerance;
    # the slot-level pipeline below absorbs it well within its 1e-1 budget).
    for l in range(toy_a.n):                                # same U_W^{-1} in every X-batch
        oracle.assert_close(M[l], ref, atol=5e-2, rtol=0)


def _ext_v(par, backend, Ms, delta):
    """Pack n (X,W) matrices into m^ext.v = sum_j m_j V^j (an R^aux element)."""
    coeffs = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex)
    for j, Mj in enumerate(Ms):
        coeffs[:, :, j] = oracle.encode_xw(Mj, par, delta)
    return RingElement.from_coeffs(coeffs, Ring.Raux, backend)


def test_cts_w_axis_right_multiplies_uW_inv(toy_a, backend):
    rng = np.random.default_rng(60)
    Ms = [rng.uniform(-1, 1, (toy_a.n, toy_a.phi_p))
          + 1j * rng.uniform(-1, 1, (toy_a.n, toy_a.phi_p)) for _ in range(toy_a.phi_p)]
    sk = rlwe.keygen(toy_a, backend, rng, ring=Ring.Raux)
    m_ext = _ext_v(toy_a, backend, Ms, DELTA)
    ct = rlwe.encrypt(m_ext, sk, toy_a, backend, rng)       # R^aux fresh ct, key 's'
    uW = encoding.encode_dft_matrix("uW_inv", toy_a, DELTA, backend)

    res = cts.cts_w_axis(ct, uW, sk, toy_a, backend, rng)
    assert res.key_type == "s"
    m_out = rlwe.decrypt(res, sk).to_coeffs()               # (n, phi, phi)
    for j in range(toy_a.phi_p):
        Mj_out = oracle.decode_xw(m_out[:, :, j], toy_a, DELTA ** 2)
        oracle.assert_close(Mj_out, Ms[j] @ oracle.uW_inv(toy_a).T, atol=1e-1, rtol=0)
