"""Leveled homomorphic ops (P2 -- SKELETON, naive single q).

add / sub : elementwise on the 's' ciphertext parts; key_type unchanged.
hadamard  : TENSOR product only (no relinearization). Two 's' cts ->
            3-part '(s,s2)' ct:  (b0*b1, b0*a1 + a0*b1, a0*a1).
            The scale becomes Delta^2; the caller decodes at Delta^2.
            Relinearization back to 's' is key switching = P3+ (DEC-6).
rescale   : DEFERRED to P7. Dropping the last limb q_L is an RNS multi-limb
            operation; the naive single-modulus backend has no limb to drop.
            Raises NotImplementedError until the RNS backend lands.

Codex implements add/sub/hadamard; rescale stays NotImplemented.
"""
from __future__ import annotations

from .rlwe import Ciphertext


def _require_s(ct: Ciphertext) -> None:
    if ct.key_type != "s" or len(ct.parts) != 2:
        raise ValueError("P2 leveled op inputs must be two-part ciphertexts with key_type 's'")


def add(c0: Ciphertext, c1: Ciphertext) -> Ciphertext:
    _require_s(c0)
    _require_s(c1)
    return Ciphertext(
        parts=tuple(x + y for x, y in zip(c0.parts, c1.parts)),
        level=min(c0.level, c1.level),
        key_type="s",
    )


def sub(c0: Ciphertext, c1: Ciphertext) -> Ciphertext:
    _require_s(c0)
    _require_s(c1)
    return Ciphertext(
        parts=tuple(x - y for x, y in zip(c0.parts, c1.parts)),
        level=min(c0.level, c1.level),
        key_type="s",
    )


def hadamard(c0: Ciphertext, c1: Ciphertext) -> Ciphertext:
    """Tensor product (no relin). Inputs must be key_type 's'; output '(s,s2)'."""
    _require_s(c0)
    _require_s(c1)
    b0, a0 = c0.parts
    b1, a1 = c1.parts
    return Ciphertext(
        parts=(b0 * b1, b0 * a1 + a0 * b1, a0 * a1),
        level=min(c0.level, c1.level),
        key_type="(s,s2)",
    )


def rescale(ct: Ciphertext) -> Ciphertext:
    """DEFERRED to P7 (RNS limb drop). Naive single-q has no limb to remove."""
    raise NotImplementedError("leveled_ops.rescale is RNS-only; arrives in P7 (DEC-2 staircase)")
