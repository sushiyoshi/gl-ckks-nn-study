"""RLWE keygen / encrypt / decrypt over R'_q (P2 -- SKELETON, naive single q).

RLWE relation (RN §3):  b + a*s = m + e  (mod q),  ct = (b, a).
  secret s in R (Y-constant): an Rp RingElement supported only on Y^0,
    coeffs ternary {-1,0,1}+{-1,0,1}i.
  a uniform in R'_q ; e a small error (bounded coeffs).
  b = m - a*s + e.

decrypt picks the key form from ct.key_type:
  's'       (2 parts): m+e = parts[0] + parts[1]*s
  '(s,s2)'  (3 parts): m+e = parts[0] + parts[1]*s + parts[2]*s^2   (Hadamard tensor)

split_Y / pack_Y / pack_V and sparse-secret encapsulation are DEFERRED (P4+).
Codex implements the bodies; signatures + dataclasses are the fixed contract.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import GLParams
from .ring import Ring, RingElement


@dataclass(frozen=True)
class SecretKey:
    s: RingElement                 # in R (Y-constant), embedded in Rp
    sparse: RingElement | None = None   # s' for encapsulation (P4+); None in P2


@dataclass(frozen=True)
class Ciphertext:
    parts: tuple[RingElement, ...]      # (b, a) for 's'; (c0,c1,c2) for '(s,s2)'
    level: int
    key_type: str                       # 's' | '(s,s2)'  (P2 subset)


def keygen(par: GLParams, backend, rng, ring: Ring = Ring.Rp) -> SecretKey:
    """Sample the ternary secret s in R = (X,W), embedded into `ring`:
      Rp   -> support only Y^0 (coeffs[:, 0, :])
      Raux -> support only V^0 (coeffs[:, :, 0])   [P4c]
    The (X,W) values are the same secret; sparse=None (P2)."""
    real = rng.integers(-1, 2, size=(par.n, par.phi_p))
    imag = rng.integers(-1, 2, size=(par.n, par.phi_p))
    sxw = real + 1j * imag
    if ring is Ring.Rp:
        coeffs = np.zeros((par.n, par.n, par.phi_p), dtype=complex)
        coeffs[:, 0, :] = sxw
    elif ring is Ring.Raux:
        coeffs = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex)
        coeffs[:, :, 0] = sxw
    else:
        raise ValueError(f"keygen: unsupported ring {ring}")
    return SecretKey(s=RingElement.from_coeffs(coeffs, ring, backend), sparse=None)


def encrypt(m: RingElement, sk: SecretKey, par: GLParams, backend, rng,
            *, err_bound: int = 1) -> Ciphertext:
    """Fresh encryption: a uniform mod q, e bounded by err_bound, b = m - a*s + e.
    Returns key_type='s', level = par.num_levels."""
    q = int(backend.modulus)
    if m.ring is Ring.Rp:
        shape = (par.n, par.n, par.phi_p)
    elif m.ring is Ring.Raux:
        shape = (par.n, par.phi_p, par.phi_p)
    else:
        raise ValueError(f"encrypt: unsupported ring {m.ring}")

    a_real = rng.integers(-(q // 2), q // 2 + 1, size=shape)
    a_imag = rng.integers(-(q // 2), q // 2 + 1, size=shape)
    e_real = rng.integers(-err_bound, err_bound + 1, size=shape)
    e_imag = rng.integers(-err_bound, err_bound + 1, size=shape)

    a = RingElement.from_coeffs(a_real + 1j * a_imag, m.ring, backend)
    e = RingElement.from_coeffs(e_real + 1j * e_imag, m.ring, backend)
    b = m - (a * sk.s) + e
    return Ciphertext(parts=(b, a), level=par.num_levels, key_type="s")


def encrypt_at(m: RingElement, sk: SecretKey, q0: int, par: GLParams, backend, rng,
               *, err_bound: int = 1) -> Ciphertext:
    """q0-LEVEL encryption for bootstrapping (P6a): sample a uniform mod q0 and
    set b = m - a*s, all coefficients CENTERED mod q0 (in [-q0/2, q0/2)).
    decrypt mod q0 recovers m; mod_raise then lifts q0->Q to reveal m + q0*I.
    (The backend modulus Q is the 'large' modulus; q0 << Q is the input level.)
    `err_bound` is retained for API symmetry with encrypt; P6a's exact q0 model
    uses zero encryption error so the removed multiple I is integral."""
    if m.ring is Ring.Rp:
        shape = (par.n, par.n, par.phi_p)
    elif m.ring is Ring.Raux:
        shape = (par.n, par.phi_p, par.phi_p)
    else:
        raise ValueError(f"encrypt_at: unsupported ring {m.ring}")

    def _center_q0(coeffs):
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

    a_real = rng.integers(-(q0 // 2), q0 // 2 + 1, size=shape)
    a_imag = rng.integers(-(q0 // 2), q0 // 2 + 1, size=shape)
    _ = err_bound

    a = RingElement.from_coeffs(a_real + 1j * a_imag, m.ring, backend)
    b = m - (a * sk.s)

    b_q0 = RingElement.from_coeffs(_center_q0(b.to_coeffs()), m.ring, backend)
    a_q0 = RingElement.from_coeffs(_center_q0(a.to_coeffs()), m.ring, backend)
    return Ciphertext(parts=(b_q0, a_q0), level=par.num_levels, key_type="s")


def decrypt(ct: Ciphertext, sk: SecretKey) -> RingElement:
    """Apply the key form indicated by ct.key_type and return m+e (a RingElement)."""
    if ct.key_type == "s":
        if len(ct.parts) != 2:
            raise ValueError("key_type 's' requires two ciphertext parts")
        return ct.parts[0] + ct.parts[1] * sk.s
    if ct.key_type == "(s,s2)":
        if len(ct.parts) != 3:
            raise ValueError("key_type '(s,s2)' requires three ciphertext parts")
        s2 = sk.s * sk.s
        return ct.parts[0] + ct.parts[1] * sk.s + ct.parts[2] * s2
    if ct.key_type == "(s,s*,ss*)":
        if len(ct.parts) != 4:
            raise ValueError("key_type '(s,s*,ss*)' requires four ciphertext parts")
        hmap = {"X": ("Y", -1), "Y": ("X", -1), "W": ("W", -1)}
        s_star = sk.s.conjugate().substitute(hmap)
        return (
            ct.parts[0]
            + ct.parts[1] * sk.s
            + ct.parts[2] * s_star
            + ct.parts[3] * (sk.s * s_star)
        )
    raise ValueError(f"unsupported ciphertext key_type {ct.key_type!r}")


def switch_ideal(ct: Ciphertext, sk_src: SecretKey, sk_dst: SecretKey,
                 par: GLParams, backend, rng) -> Ciphertext:
    """IDEAL key switch (P4 naive stand-in for gadget KS): decrypt under sk_src,
    re-encrypt under sk_dst. Preserves the message, changes the decryption key
    form (DEC-6 i: KS semantics). NOT homomorphic (uses the secret); the gadget /
    digit KS (switch_small/switch_big, RLWE'/outer_product, no secret) lands in
    P7 (DEC-6 ii). `ct.key_type` is treated as 's' here (2-part)."""
    m = decrypt(ct, sk_src)
    out = encrypt(m, sk_dst, par, backend, rng)
    return Ciphertext(parts=out.parts, level=ct.level, key_type=out.key_type)
