"""P4d: SlotToCoeff (StC = inverse CtS), forward DFT, toy-A (phi=n) and toy-B (phi>n).

FIXES the P4d API. Codex extends encoding.encode_dft_matrix with the FORWARD
'uX'/'uW' kinds and implements stc.slot_to_coeff (cts_w_axis(uW) -> V->Y repack ->
cts_x_axis(uX)). Ideal KS stand-in (DEC-6 i).

The V-packed input ct_ext_v = sum_j m_j * V^j; after StC each Y^j (X,W)-slice
decodes (at Delta^3) to U_X @ M_j @ U_W^T (forward DFT, RN §5.4 / paper §4.4).
Scale: delta = 2^9 (Delta^3 = 2^27 < q/2 ~ 2^29; forward DFT amplifies, signal ~10).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import encoding, oracle, params, rlwe, stc
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

DELTA = 2 ** 9


def _backend(par):
    return NaiveZiBackend(modulus=par.primes[0], n=par.n, p=par.p)


def _keys(par, backend, rng):
    sxw = rng.integers(-1, 2, (par.n, par.phi_p)) + 1j * rng.integers(-1, 2, (par.n, par.phi_p))
    s_rp = np.zeros((par.n, par.n, par.phi_p), dtype=complex); s_rp[:, 0, :] = sxw
    s_ra = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex); s_ra[:, :, 0] = sxw
    return (rlwe.SecretKey(s=RingElement.from_coeffs(s_rp, Ring.Rp, backend)),
            rlwe.SecretKey(s=RingElement.from_coeffs(s_ra, Ring.Raux, backend)))


def test_encode_dft_matrix_forward_uX(toy_a):
    be = _backend(toy_a)
    uX = encoding.encode_dft_matrix("uX", toy_a, DELTA, be)
    assert uX.ring is Ring.Rp
    M = encoding.decode(uX, toy_a, DELTA)
    ref = oracle._vander(oracle.x_points(toy_a), toy_a.n)        # U_X
    for l in range(toy_a.phi_p):
        oracle.assert_close(M[l], ref, atol=2e-2, rtol=0)


@pytest.mark.parametrize("par_name", ["toy_a", "toy_b"])
def test_slot_to_coeff(par_name):
    par = getattr(params, par_name)()
    be = _backend(par)
    n, phi = par.n, par.phi_p
    rng = np.random.default_rng(80)
    sk_rp, sk_ra = _keys(par, be, rng)

    Ms = [rng.uniform(-1, 1, (n, phi)) + 1j * rng.uniform(-1, 1, (n, phi)) for _ in range(n)]
    cv = np.zeros((n, phi, phi), dtype=complex)
    for j in range(n):
        cv[:, :, j] = oracle.encode_xw(Ms[j], par, DELTA)
    ct_v = rlwe.encrypt(RingElement.from_coeffs(cv, Ring.Raux, be), sk_ra, par, be, rng)

    uW = encoding.encode_dft_matrix("uW", par, DELTA, be)
    uX = encoding.encode_dft_matrix("uX", par, DELTA, be)

    res = stc.slot_to_coeff(ct_v, uW, uX, sk_ra, par, be, rng)
    assert res.key_type == "s"
    m_out = rlwe.decrypt(res, sk_rp).to_coeffs()                # (n, n, phi)

    UX = oracle._vander(oracle.x_points(par), n)
    UW = oracle._vander(oracle.w_points(par), phi)
    for j in range(n):
        Mj = oracle.decode_xw(m_out[:, j, :], par, DELTA ** 3)
        oracle.assert_close(Mj, UX @ Ms[j] @ UW.T, atol=5e-1, rtol=0)
