"""CoeffToSlot (CtS) -- homomorphic inverse DFT along X and W axes (RN §5, P4).

CtS turns the mod-raised coefficients into slot values so EvalMod can act
slot-wise. The (inverse) DFT is a matrix multiplication = a native GL operation;
because ct-pt matmul multiplies on the RIGHT (Y-axis), the X-axis (and W-axis)
multiplications need the TRANSPOSE TRICK (Hermitian transpose around the trace).

P4b implements the X-axis inverse DFT (Theorem 7). Key switching is realized by
the IDEAL stand-in rlwe.switch_ideal (DEC-6 i); gadget KS = P7. The W-axis
(Theorem 8, R^aux, phi(p)!=n branches) is P4c; StC is P4d.
"""
from __future__ import annotations

import numpy as np

from .params import GLParams
from .ring import Ring, RingElement
from .rlwe import Ciphertext, SecretKey, switch_ideal
from .gl_native_ops import hermitian


def cts_x_axis(ct_ext_y: Ciphertext, uX: RingElement, sk, par: GLParams,
               backend, rng) -> Ciphertext:
    """X-axis inverse DFT (Theorem 7) on the Y-packed ciphertext ct_ext_y
    (= sum_j ct_j^mr * Y^j, key 's'). Three steps (RN §5.2):
      1. Hermitian transpose ct_ext_y, then KS s* -> s(X,W)  [switch_ideal].
      2. star with uX (= encode of U_X^{-1}): Tr_Z(.* uX_bar)  [matmul_ct_pt].
      3. Hermitian transpose back, then KS s* -> s.
    The Y^j coefficient of the result then encrypts U_X^{-1} @ M^{mr(j)} (key 's',
    scale Delta^2). Returns the single R' ciphertext (caller extracts Y^j slices)."""
    hmap = {"X": ("Y", -1), "Y": ("X", -1), "W": ("W", -1)}
    sk_star = SecretKey(s=sk.s.conjugate().substitute(hmap), sparse=None)

    ct_h = hermitian(ct_ext_y)
    ct_trx = switch_ideal(ct_h, sk_star, sk, par, backend, rng)

    b, a = ct_trx.parts
    ct_cts_trx = Ciphertext(
        parts=(b.star(uX), a.star(uX)),
        level=ct_trx.level,
        key_type="s",
    )

    ct_back_h = hermitian(ct_cts_trx)
    return switch_ideal(ct_back_h, sk_star, sk, par, backend, rng)


def cts_w_axis(ct_cts_x, uW: RingElement, sk, par: GLParams, backend, rng):
    """W-axis inverse DFT (Theorem 8, R^aux), phi(p)==n (P4c). phi(p)!=n
    (toy-B pad / grouping) is P4c-2. Each V^j coeff -> M_j @ U_W^{-1T}."""
    hmap = {"X": ("X", -1), "W": ("V", -1), "V": ("W", -1)}
    sk_star = SecretKey(s=sk.s.conjugate().substitute(hmap), sparse=None)

    ct_h = hermitian(ct_cts_x, ring=Ring.Raux)
    ct_trw = switch_ideal(ct_h, sk_star, sk, par, backend, rng)

    b, a = ct_trw.parts
    ct_cts_trw = Ciphertext(
        parts=(b.matmul_aux(uW), a.matmul_aux(uW)),
        level=ct_trw.level,
        key_type="s",
    )

    ct_back_h = hermitian(ct_cts_trw, ring=Ring.Raux)
    return switch_ideal(ct_back_h, sk_star, sk, par, backend, rng)


def coeff_to_slot(ct_ext_y: Ciphertext, uX: RingElement, uW: RingElement, sk,
                  par: GLParams, backend, rng) -> Ciphertext:
    """Full CtS (P4c-2) = cts_w_axis . (Y->V repack, pad) . cts_x_axis.
    Input ct_ext_y is the Y-packed Rp ciphertext (= sum_j m_j^mr * Y^j, key 's',
    sk over Rp). Steps:
      1. ct_x = cts_x_axis(ct_ext_y, uX, sk)         -> R', Y^j = U_X^{-1} M^{mr(j)}.
      2. repack R'->R^aux: V^j <- Y^j coeff slice; pad V^n..V^{phi-1}=0 if phi>n
         (phi<n grouping is P4c-3, no current param). Derive the R^aux secret by
         re-embedding s(X,W) at V^0.
      3. ct_w = cts_w_axis(ct_v, uW, sk_raux)         -> R^aux, V^j = the above @ U_W^{-1T}.
    Each V^j (X,W)-slice decodes (at Delta^3, no intermediate rescale) to
    U_X^{-1} M^{mr(j)} U_W^{-1T} (full CtS, RN §5.2). Returns the R^aux ciphertext."""
    if par.phi_p < par.n:
        raise NotImplementedError("coeff_to_slot phi(p)<n grouping is deferred to P4c-3")

    ct_x = cts_x_axis(ct_ext_y, uX, sk, par, backend, rng)

    n, phi = par.n, par.phi_p
    raux_parts = []
    for part in ct_x.parts:
        rp = part.to_coeffs()
        aux = np.zeros((n, phi, phi), dtype=complex)
        aux[:, :, :n] = np.transpose(rp[:, :n, :], (0, 2, 1))
        raux_parts.append(RingElement.from_coeffs(aux, Ring.Raux, backend))

    ct_v = Ciphertext(parts=tuple(raux_parts), level=ct_x.level, key_type=ct_x.key_type)

    sxw = sk.s.to_coeffs()[:, 0, :]
    sk_aux_coeffs = np.zeros((n, phi, phi), dtype=complex)
    sk_aux_coeffs[:, :, 0] = sxw
    sk_raux = SecretKey(s=RingElement.from_coeffs(sk_aux_coeffs, Ring.Raux, backend), sparse=None)

    return cts_w_axis(ct_v, uW, sk_raux, par, backend, rng)
