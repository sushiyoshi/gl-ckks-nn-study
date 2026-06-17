"""SlotToCoeff (StC) -- inverse of CtS (RN §5.4, paper §4.4), P4d.

StC applies the FORWARD DFT along the W- and X-axes (reverse order of CtS), with
the same transpose-trick / homomorphic-trace machinery: for a ciphertext whose
plaintext is M^mod, StC computes  U_X . M^mod . U_W^T.

Reuses the CtS axis pipelines with the FORWARD DFT plaintexts (uW=U_W, uX=U_X):
  cts_w_axis(uW)  -> right-mult by U_W^T   (V-packed R^aux)
  repack V->Y
  cts_x_axis(uX)  -> left-mult by U_X      (Y-packed Rp)
Ideal KS stand-in (DEC-6 i); gadget KS=P7. phi(p)<n grouping deferred (P4c-3).
"""
from __future__ import annotations

import numpy as np

from .cts import cts_w_axis, cts_x_axis
from .params import GLParams
from .ring import Ring, RingElement
from .rlwe import Ciphertext, SecretKey


def slot_to_coeff(ct_ext_v: Ciphertext, uW: RingElement, uX: RingElement, sk,
                  par: GLParams, backend, rng) -> Ciphertext:
    """Full StC = cts_x_axis(uX) . (V->Y repack) . cts_w_axis(uW).
    Input ct_ext_v is the V-packed R^aux ciphertext (key 's', sk over R^aux).
    Each Y^j coeff of the result decodes (at Delta^3, no intermediate rescale) to
    U_X @ M_j @ U_W^T (forward DFT, RN §5.4). Returns the Y-packed Rp ciphertext."""
    if par.phi_p < par.n:
        raise NotImplementedError("slot_to_coeff phi(p)<n grouping is deferred to P4c-3")

    ct_w = cts_w_axis(ct_ext_v, uW, sk, par, backend, rng)

    n, phi = par.n, par.phi_p
    rp_parts = []
    for part in ct_w.parts:
        aux = part.to_coeffs()
        rp = np.zeros((n, n, phi), dtype=complex)
        rp[:, :n, :] = np.transpose(aux[:, :, :n], (0, 2, 1))
        rp_parts.append(RingElement.from_coeffs(rp, Ring.Rp, backend))

    ct_y = Ciphertext(parts=tuple(rp_parts), level=ct_w.level, key_type=ct_w.key_type)

    sxw = sk.s.to_coeffs()[:, :, 0]
    sk_rp_coeffs = np.zeros((n, n, phi), dtype=complex)
    sk_rp_coeffs[:, 0, :] = sxw
    sk_rp = SecretKey(s=RingElement.from_coeffs(sk_rp_coeffs, Ring.Rp, backend), sparse=None)

    return cts_x_axis(ct_y, uX, sk_rp, par, backend, rng)
