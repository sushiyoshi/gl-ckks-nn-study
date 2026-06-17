"""ModRaise -- lift a q0-level ciphertext to the large modulus Q (RN §5.1, P6a).

Over R_Q the lifted ciphertext satisfies  b + a*s = m + e + q0*I  (>= m + q0*I),
where I are the integers introduced by ignoring the reduction mod q0. CtS then
moves these coefficients to slots and EvalMod removes the q0*I term.

NAIVE MODEL: the backend modulus is already the large Q; a q0-level ciphertext is
one whose (b,a) coefficients are centered mod q0 (from rlwe.encrypt_at). ModRaise
is then the centered-mod-q0 representative re-read at modulus Q -- structurally a
pass-through here; b+a*s evaluated mod Q already equals m + q0*I. The RNS version
(reconstruct the base-ring centered rep, embed into the full chain) is P7.
"""
from __future__ import annotations

import numpy as np

from .params import GLParams
from .ring import RingElement
from .rlwe import Ciphertext


def _center_q0(coeffs, q0: int):
    real = np.round(coeffs.real).astype(object)
    imag = np.round(coeffs.imag).astype(object)
    out_real = np.empty(real.shape, dtype=object)
    out_imag = np.empty(imag.shape, dtype=object)
    half = (q0 + 1) // 2
    for idx in np.ndindex(real.shape):
        r = int(real[idx]) % q0
        if r >= half:
            r -= q0
        im = int(imag[idx]) % q0
        if im >= half:
            im -= q0
        out_real[idx] = r
        out_imag[idx] = im
    return out_real.astype(float) + 1j * out_imag.astype(float)


def mod_raise(ct: Ciphertext, q0: int, par: GLParams, backend) -> Ciphertext:
    """Lift `ct` (coefficients centered mod q0) to modulus Q. Returns a key-'s'
    ciphertext whose decryption over R_Q is m + q0*I. Naive: ensure the parts are
    centered mod q0 reps and return (the backend already works mod Q)."""
    if ct.key_type != "s" or len(ct.parts) != 2:
        raise ValueError("mod_raise expects a two-part ciphertext with key_type 's'")
    parts = tuple(
        RingElement.from_coeffs(_center_q0(part.to_coeffs(), q0), part.ring, backend)
        for part in ct.parts
    )
    return Ciphertext(parts=parts, level=ct.level, key_type="s")


def i_norm_stats(ct: Ciphertext, m: RingElement, sk, q0: int) -> dict:
    """Measure I = ((b + a*s mod Q) - m) / q0 and report ||I||_inf. The
    sparse-secret encapsulation bound ||I||_inf <~ 1.81*sqrt(h_tilde) applies only
    under that optimization (P7/P9); dense ternary secrets give larger I."""
    raw = (ct.parts[0] + ct.parts[1] * sk.s).to_coeffs()
    I = np.round((raw - m.to_coeffs()) / q0)
    return {"i_norm_inf": int(np.abs(I).max())}
