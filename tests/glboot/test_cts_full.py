"""P4c-2: full CoeffToSlot = X-axis then W-axis, covering phi(p)==n (toy-A) and
phi(p)>n (toy-B, PAD branch).

FIXES the P4c-2 API. Codex implements cts.coeff_to_slot (chain cts_x_axis ->
Y->V repack with padding -> cts_w_axis; derive the R^aux secret by re-embedding
s(X,W) at V^0). Ideal KS stand-in (DEC-6 i); gadget KS=P7. phi(p)<n grouping is
P4c-3 (no current param needs it).

The Y-packed input ct_ext_y = sum_j m_j^mr * Y^j; after full CtS each V^j
(X,W)-slice decodes (at Delta^3 -- scale compounds, no intermediate rescale) to
  U_X^{-1} @ M^{mr(j)} @ U_W^{-1T}   (RN §5.2, paper §4.2).
Scale: delta = 2^8 (Delta^3 = 2^24 < q/2 ~ 2^29).
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import cts, encoding, oracle, params, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

DELTA = 2 ** 8


def _backend(par):
    return NaiveZiBackend(modulus=par.primes[0], n=par.n, p=par.p)


def _keys(par, backend, rng):
    """One shared secret s in R=(X,W), embedded into Rp (Y^0) and R^aux (V^0)."""
    sxw = rng.integers(-1, 2, (par.n, par.phi_p)) + 1j * rng.integers(-1, 2, (par.n, par.phi_p))
    s_rp = np.zeros((par.n, par.n, par.phi_p), dtype=complex); s_rp[:, 0, :] = sxw
    s_ra = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex); s_ra[:, :, 0] = sxw
    return (rlwe.SecretKey(s=RingElement.from_coeffs(s_rp, Ring.Rp, backend)),
            rlwe.SecretKey(s=RingElement.from_coeffs(s_ra, Ring.Raux, backend)))


@pytest.mark.parametrize("par_name", ["toy_a", "toy_b"])
def test_coeff_to_slot(par_name):
    par = getattr(params, par_name)()
    be = _backend(par)
    n, phi = par.n, par.phi_p
    rng = np.random.default_rng(70)
    sk_rp, sk_ra = _keys(par, be, rng)

    Ms = [rng.uniform(-1, 1, (n, phi)) + 1j * rng.uniform(-1, 1, (n, phi)) for _ in range(n)]
    cy = np.zeros((n, n, phi), dtype=complex)
    for j in range(n):
        cy[:, j, :] = oracle.encode_xw(Ms[j], par, DELTA)
    ct_ext_y = rlwe.encrypt(RingElement.from_coeffs(cy, Ring.Rp, be), sk_rp, par, be, rng)

    uX = encoding.encode_dft_matrix("uX_inv", par, DELTA, be)
    uW = encoding.encode_dft_matrix("uW_inv", par, DELTA, be)

    res = cts.coeff_to_slot(ct_ext_y, uX, uW, sk_rp, par, be, rng)
    assert res.key_type == "s"
    m_out = rlwe.decrypt(res, sk_ra).to_coeffs()        # (n, phi, phi)

    UXi, UWi = oracle.uX_inv(par), oracle.uW_inv(par)
    for j in range(n):                                  # the n real (non-padded) V-slots
        Mj = oracle.decode_xw(m_out[:, :, j], par, DELTA ** 3)
        oracle.assert_close(Mj, UXi @ Ms[j] @ UWi.T, atol=1e-1, rtol=0)
