"""GL native ciphertext operations (P3 -- SKELETON, naive backend, no NTT).

Each op is a THIN polynomial transform of the ciphertext parts. Key switching is
NOT performed (DEC-6 i): an op that changes the secret-key form returns a
ciphertext that decrypts under the SAME automorphism applied to the secret key.
P3 verifies semantics by decrypting with that transformed key; gadget/digit KS
(rlwe_prime / outer_product / switch_small / switch_big) is P7 (DEC-6 ii).

Key-form correspondence (RN §10 cheat sheet -- single source of truth):
  rotate X by d : X -> X^{x_gen^d}   (rows)      key: s with same map
  rotate Y by d : Y -> Y^{x_gen^d}   (cols)       key: s with same map
  rotate W by d : W -> W^{gamma^d}   (batch)      key: s with same map
  transpose     : (X,Y) -> (Y,X)                  key: s(Y,W)
  hermitian (R'): (i,X,Y,W) -> (-i,Y^-1,X^-1,W^-1) key: conj-then-same map on s
  conjugate     : i -> -i                         key: conj(s)
  matmul_ct_pt  : (b (*) mu, a (*) mu)            key: s (unchanged; Tr_Z R-linear)

matmul_ct_ct (Theorem 9, 4-component, key (s,s*,s.s*)) and the KS primitives are
DEFERRED (P3b / P7). They raise NotImplementedError here.
"""
from __future__ import annotations

from .params import GLParams
from .ring import Ring, RingElement
from .rlwe import Ciphertext


def _require_s(ct: Ciphertext) -> None:
    if ct.key_type != "s" or len(ct.parts) != 2:
        raise ValueError("P3 native ops expect two-part ciphertexts with key_type 's'")


def _map_parts(ct: Ciphertext, fn) -> Ciphertext:
    _require_s(ct)
    return Ciphertext(parts=tuple(fn(part) for part in ct.parts), level=ct.level, key_type="s")


def rotate(ct: Ciphertext, axis: str, delta: int, par: GLParams) -> Ciphertext:
    """Rotate along 'X' (rows), 'Y' (cols) via X/Y -> *^{x_gen^delta}, or 'W'
    (batch) via W -> W^{gamma^delta}. Returns key_type unchanged ('s'); the
    matching decryption key is the secret with the same substitution."""
    if axis in {"X", "Y"}:
        mult = pow(par.x_gen, int(delta), 4 * par.n)
    elif axis == "W":
        mult = pow(par.gamma, int(delta), par.p)
    else:
        raise ValueError(f"unknown rotation axis {axis!r}")
    return _map_parts(ct, lambda part: part.substitute({axis: (axis, mult)}))


def transpose(ct: Ciphertext) -> Ciphertext:
    """(X,Y)->(Y,X) on both parts. Decrypts under key s(Y,W)."""
    mapping = {"X": ("Y", 1), "Y": ("X", 1)}
    return _map_parts(ct, lambda part: part.substitute(mapping))


def hermitian(ct: Ciphertext, ring: Ring = Ring.Rp) -> Ciphertext:
    """Conj plus inversion/swap on both parts. Decrypts under the secret with
    the same conj+substitution (s*)."""
    if ring is Ring.Rp:
        mapping = {"X": ("Y", -1), "Y": ("X", -1), "W": ("W", -1)}
    elif ring is Ring.Raux:
        mapping = {"X": ("X", -1), "W": ("V", -1), "V": ("W", -1)}
    else:
        raise ValueError(f"hermitian: unsupported ring {ring}")
    return _map_parts(ct, lambda part: part.conjugate().substitute(mapping))


def conjugate(ct: Ciphertext) -> Ciphertext:
    """DEFERRED to P5. Bare coefficient conjugation (i->-i) is NOT a ring
    automorphism of Z[i][X]/<X^n-i>: phi(X^n - i) = X^n + i != 0, so
    phi(a*s) != phi(a)*phi(s) and no fixed key decrypts conjugate(ct) (DEC-5).
    The homomorphic conjugation EvalMod needs pairs i->-i with an inversion
    (e.g. f_bar(X^-1,Y^-1,W^-1)), which IS well-defined; it is specified and
    verified in P5 against EvalMod's requirement. RingElement.conjugate stays a
    building block (used inside hermitian, where the inversion compensates)."""
    raise NotImplementedError("conjugate is deferred to P5 (bare i->-i is not a ring automorphism; DEC-5)")


def matmul_ct_pt(ct: Ciphertext, pt: RingElement, par: GLParams) -> Ciphertext:
    """ct(m (*) mu) = (b (*) mu, a (*) mu) via the star kernel (RN §3, Th.6).
    key_type stays 's' (Tr_Z is R-linear and s in R). decode(decrypt) ~ A @ B^H
    at scale Delta^2 (caller decodes at Delta**2)."""
    _require_s(ct)
    if pt.ring is not Ring.Rp:
        raise ValueError("matmul_ct_pt expects an Rp plaintext")
    return Ciphertext(parts=(ct.parts[0].star(pt), ct.parts[1].star(pt)), level=ct.level, key_type="s")


def matmul_ct_ct(ctA: Ciphertext, ctB: Ciphertext, ks_keys=None) -> Ciphertext:
    """ct-ct matmul (Theorem 9, RN §3) -- P3b. Expanding (bA+aA s) (*) (bB+aB s)
    with the star kernel's involution (R-linear in arg1, conj-involution in arg2,
    s in R pulls out) gives a 4-COMPONENT ciphertext (d0..d3; C1: d3 not d4):
        d0 = bA (*) bB           (no key)
        d1 = aA (*) bB           (key s)
        d2 = bA (*) aB           (key s_star = conj(s)|X->Y^-1,W->W^-1)
        d3 = aA (*) aB           (key s . s_star)
      m = d0 + d1 s + d2 s_star + d3 (s s_star)  decodes to A @ B^H at Delta^2.
    key_type='(s,s*,ss*)'. Gadget KS back to 's' is DEFERRED to P7 (DEC-6 ii);
    ks_keys stays unused here. Implemented in P3b."""
    _require_s(ctA)
    _require_s(ctB)
    bA, aA = ctA.parts
    bB, aB = ctB.parts
    return Ciphertext(
        parts=(bA.star(bB), aA.star(bB), bA.star(aB), aA.star(aB)),
        level=min(ctA.level, ctB.level),
        key_type="(s,s*,ss*)",
    )
