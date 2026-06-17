"""P4b: CtS X-axis inverse DFT (Theorem 7) + ideal KS + DFT-matrix encoding.

FIXES the P4b API. Codex implements rlwe.switch_ideal, encoding.encode_dft_matrix
('uX_inv'), and cts.cts_x_axis. KS is the ideal stand-in (DEC-6 i); gadget KS=P7.

Ground truth = oracle (seeded, tolerance-based). The Y-packed input
  ct_ext_y = sum_j m_j(X,W) * Y^j   (m_j = encode_xw(M_j))
after cts_x_axis decrypts so that each Y^j (X,W)-slice decodes (at Delta^2) to
  U_X^{-1} @ M_j   (Theorem 7, RN §5.2).
Scale: delta = 2^8 (CtS scale Delta^2 stays well within q/2).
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


def test_switch_ideal_preserves_message(toy_a, backend):
    rng = np.random.default_rng(50)
    sk1 = rlwe.keygen(toy_a, backend, rng)
    sk2 = rlwe.keygen(toy_a, backend, rng)
    M = (np.random.default_rng(1).uniform(-1, 1, (toy_a.phi_p, toy_a.n, toy_a.n))
         + 1j * np.random.default_rng(2).uniform(-1, 1, (toy_a.phi_p, toy_a.n, toy_a.n)))
    m = encoding.encode(M, toy_a, 2 ** 14, backend)
    ct = rlwe.encrypt(m, sk1, toy_a, backend, rng)
    ct2 = rlwe.switch_ideal(ct, sk1, sk2, toy_a, backend, rng)
    # decrypts under the NEW key to the same matrix
    out = encoding.decode(rlwe.decrypt(ct2, sk2), toy_a, 2 ** 14)
    oracle.assert_close(out, M, atol=1e-2, rtol=0)


def test_encode_dft_matrix_uX_inv(toy_a, backend):
    """uX encodes U_X^{-1} into (X,Y) slots, constant across W (W^0 support)."""
    uX = encoding.encode_dft_matrix("uX_inv", toy_a, DELTA, backend)
    assert uX.ring is Ring.Rp
    M = encoding.decode(uX, toy_a, DELTA)            # (phi, n, n)
    ref = oracle.uX_inv(toy_a)
    for l in range(toy_a.phi_p):                     # same U_X^{-1} in every batch
        oracle.assert_close(M[l], ref, atol=1e-2, rtol=0)


def _ext_y(par, backend, Ms, delta):
    """Pack n (X,W) matrices into m^ext.y = sum_j m_j Y^j (an Rp element)."""
    coeffs = np.zeros((par.n, par.n, par.phi_p), dtype=complex)
    for j, Mj in enumerate(Ms):
        coeffs[:, j, :] = oracle.encode_xw(Mj, par, delta)
    return RingElement.from_coeffs(coeffs, Ring.Rp, backend)


def test_cts_x_axis_left_multiplies_uX_inv(toy_a, backend):
    rng = np.random.default_rng(51)
    Ms = [rng.uniform(-1, 1, (toy_a.n, toy_a.phi_p))
          + 1j * rng.uniform(-1, 1, (toy_a.n, toy_a.phi_p)) for _ in range(toy_a.n)]
    sk = rlwe.keygen(toy_a, backend, rng)
    m_ext = _ext_y(toy_a, backend, Ms, DELTA)
    ct = rlwe.encrypt(m_ext, sk, toy_a, backend, rng)
    uX = encoding.encode_dft_matrix("uX_inv", toy_a, DELTA, backend)

    res = cts.cts_x_axis(ct, uX, sk, toy_a, backend, rng)
    assert res.key_type == "s"
    m_out = rlwe.decrypt(res, sk).to_coeffs()        # (n, n, phi)
    for j in range(toy_a.n):
        Mj_out = oracle.decode_xw(m_out[:, j, :], toy_a, DELTA ** 2)
        oracle.assert_close(Mj_out, oracle.uX_inv(toy_a) @ Ms[j], atol=1e-1, rtol=0)


def test_cts_w_axis_deferred_to_p4c(toy_a, backend):
    with pytest.raises(NotImplementedError):
        cts.cts_w_axis(None, None, None, toy_a, backend, None)
