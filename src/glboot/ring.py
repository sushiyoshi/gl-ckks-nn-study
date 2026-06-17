"""RingElement facade over coefficient backends.

The algebraic conventions are owned by the backend; this module keeps the
public API thin so later RNS/NTT backends can be swapped in without changing
call sites.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Ring(Enum):
    R = "R"
    Rp = "Rp"
    Raux = "Raux"


@dataclass(frozen=True)
class RingElement:
    ring: Ring
    backend: Any
    data: Any

    @classmethod
    def from_coeffs(cls, coeffs: Any, ring: Ring, backend: Any) -> "RingElement":
        return cls(ring=ring, backend=backend, data=backend.from_coeffs(coeffs, ring))

    def to_coeffs(self) -> Any:
        return self.backend.to_coeffs(self.data, self.ring)

    def centered_rep(self) -> Any:
        return self.backend.centered_rep(self.data)

    def conjugate(self) -> "RingElement":
        return RingElement(self.ring, self.backend, self.backend.conjugate(self.data))

    def substitute(self, mapping: dict[str, tuple[str, int]]) -> "RingElement":
        return RingElement(
            self.ring,
            self.backend,
            self.backend.automorphism(self.data, mapping, self.ring),
        )

    def __add__(self, other: "RingElement") -> "RingElement":
        self._check_compatible(other)
        return RingElement(self.ring, self.backend, self.backend.add(self.data, other.data))

    def __sub__(self, other: "RingElement") -> "RingElement":
        self._check_compatible(other)
        return RingElement(self.ring, self.backend, self.backend.sub(self.data, other.data))

    def __mul__(self, other: "RingElement") -> "RingElement":
        self._check_compatible(other)
        return RingElement(
            self.ring,
            self.backend,
            self.backend.mul(self.data, other.data, self.ring),
        )

    def star(self, other: "RingElement") -> "RingElement":
        """ct-pt matmul kernel a (*) b (Rp only); delegates to backend.star.
        decode(a (*) b)[l] = A^(l) @ B^(l)H (Theorem 2, DEC-3; RN §2/§3)."""
        self._check_compatible(other)
        return RingElement(self.ring, self.backend, self.backend.star(self.data, other.data))

    def matmul_aux(self, other: "RingElement") -> "RingElement":
        """R^aux Tr_U matmul (Raux only); delegates to backend.matmul_aux.
        decode_aux(a .aux b)[l] = A^(l) @ B^(l)H (Theorem 4, DEC-3; RN §4)."""
        self._check_compatible(other)
        return RingElement(self.ring, self.backend, self.backend.matmul_aux(self.data, other.data))

    def _check_compatible(self, other: "RingElement") -> None:
        if not isinstance(other, RingElement):
            raise TypeError(f"expected RingElement, got {type(other).__name__}")
        if self.ring is not other.ring:
            raise ValueError(f"ring mismatch: {self.ring} != {other.ring}")
        if self.backend is not other.backend:
            raise ValueError("backend mismatch")
