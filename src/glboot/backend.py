"""CoeffBackend abstraction (DEC-2) -- SKELETON ONLY for P0 (T0-5).

The three backends form the correctness/performance staircase (PLAN §1.5):
    NaiveZiBackend  (P1)  : single modulus, schoolbook, Z[i] held as (re,im)
    RnsSchoolbookBackend (P7) : multi-q, schoolbook (no NTT)
    RnsNttBackend   (P8)  : radix-2 i-twist + Rader/Bluestein (DEC-1 (b))

ALL backends MUST agree on the SAME ring semantics (X^n-i, Y^n-i, Phi_p(W/V),
i^2=-1) and the SAME centered-representative `to_coeffs`. The cross-backend test
(tests/glboot/test_cross_backend.py, added P7) is the single criterion that a
swap is correct. Keep this interface THIN: only ring-level primitives here.

Implementations are deferred to their phases; P0 fixes only the contract.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CoeffBackend(Protocol):
    """Pluggable coefficient backend. Storage/algorithm is private; semantics
    are fixed. See docs/DESIGN.md §3.1."""

    def from_coeffs(self, coeffs: Any, ring_spec: Any) -> Any:
        """Build backend-internal data from canonical Gaussian-int coefficients."""
        ...

    def to_coeffs(self, data: Any, ring_spec: Any) -> Any:
        """Return canonical CENTERED-representative coefficients (the cross-backend
        equality criterion). Must be identical across all backends."""
        ...

    def add(self, x: Any, y: Any) -> Any: ...
    def sub(self, x: Any, y: Any) -> Any: ...

    def mul(self, x: Any, y: Any, ring_spec: Any) -> Any:
        """Ring-reduced product (X^n-i, Y^n-i, Phi_p, i^2=-1)."""
        ...

    def automorphism(self, x: Any, mapping: dict, ring_spec: Any) -> Any:
        """Variable substitution incl. inversion (transpose / Hermitian).
        See RN §10 for the exact axis/sign mapping -- single source of truth."""
        ...

    def conjugate(self, x: Any) -> Any:
        """Complex conjugation i -> -i on Z[i]."""
        ...

    def centered_rep(self, x: Any) -> Any:
        """Centered representative (for ModRaise / ct split)."""
        ...


class _NotImplementedBackend:
    """Base raising NotImplementedError; concrete backends arrive per-phase."""
    _phase = "?"

    def _ni(self, name: str):
        raise NotImplementedError(
            f"{type(self).__name__}.{name} is implemented in phase {self._phase} "
            f"(see docs/PLAN.md §3 and docs/tasks/).")

    def from_coeffs(self, *a):   self._ni("from_coeffs")
    def to_coeffs(self, *a):     self._ni("to_coeffs")
    def add(self, *a):           self._ni("add")
    def sub(self, *a):           self._ni("sub")
    def mul(self, *a):           self._ni("mul")
    def automorphism(self, *a):  self._ni("automorphism")
    def conjugate(self, *a):     self._ni("conjugate")
    def centered_rep(self, *a):  self._ni("centered_rep")


class NaiveZiBackend(_NotImplementedBackend):
    """P1: single modulus / exact Z[i], schoolbook products, (re,im) storage."""
    _phase = "P1"

    def __init__(self, modulus: int, *, n: int = 4, p: int = 5):
        self.modulus = int(modulus)
        self.n = int(n)
        self.p = int(p)
        self.phi = self.p - 1

    def from_coeffs(self, coeffs: Any, ring_spec: Any) -> np.ndarray:
        arr = np.asarray(coeffs)
        expected = self._shape(ring_spec)
        if arr.shape != expected:
            raise ValueError(f"expected coeff shape {expected} for {ring_spec}, got {arr.shape}")
        out = np.empty(expected + (2,), dtype=object)
        real = np.rint(arr.real).astype(object)
        imag = np.rint(arr.imag).astype(object)
        it = np.ndindex(expected)
        for idx in it:
            out[idx + (0,)] = self._center_int(real[idx])
            out[idx + (1,)] = self._center_int(imag[idx])
        return out

    def to_coeffs(self, data: Any, ring_spec: Any) -> np.ndarray:
        data = self.centered_rep(data)
        expected = self._shape(ring_spec)
        if data.shape != expected + (2,):
            raise ValueError(f"expected backend shape {expected + (2,)}, got {data.shape}")
        out = np.empty(expected, dtype=complex)
        for idx in np.ndindex(expected):
            out[idx] = complex(int(data[idx + (0,)]), int(data[idx + (1,)]))
        return out

    def add(self, x: Any, y: Any) -> np.ndarray:
        return self._elementwise(x, y, lambda a, b: a + b)

    def sub(self, x: Any, y: Any) -> np.ndarray:
        return self._elementwise(x, y, lambda a, b: a - b)

    def mul(self, x: Any, y: Any, ring_spec: Any) -> np.ndarray:
        axes = self._axes(ring_spec)
        shape = self._shape(ring_spec)
        out = self._zero(shape)
        for idx1 in np.ndindex(shape):
            c1 = self._coeff(x, idx1)
            if c1 == (0, 0):
                continue
            for idx2 in np.ndindex(shape):
                c2 = self._coeff(y, idx2)
                if c2 == (0, 0):
                    continue
                exps = {var: idx1[pos] + idx2[pos] for pos, var in enumerate(axes)}
                self._add_reduced_monomial(out, axes, exps, self._zi_mul(c1, c2))
        return self.centered_rep(out)

    def automorphism(self, x: Any, mapping: dict, ring_spec: Any) -> np.ndarray:
        axes = self._axes(ring_spec)
        axis_set = set(axes)
        shape = self._shape(ring_spec)
        out = self._zero(shape)
        for idx in np.ndindex(shape):
            coeff = self._coeff(x, idx)
            if coeff == (0, 0):
                continue
            exps = {var: 0 for var in axes}
            for pos, src_var in enumerate(axes):
                target_var, mult = mapping.get(src_var, (src_var, 1))
                if target_var not in axis_set:
                    raise ValueError(f"target variable {target_var!r} is not in {ring_spec}")
                exps[target_var] += idx[pos] * int(mult)
            self._add_reduced_monomial(out, axes, exps, coeff)
        return self.centered_rep(out)

    def conjugate(self, x: Any) -> np.ndarray:
        out = np.array(x, dtype=object, copy=True)
        for idx in np.ndindex(out.shape[:-1]):
            out[idx + (1,)] = self._center_int(-int(out[idx + (1,)]))
        return out

    def centered_rep(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=object)
        out = np.empty(arr.shape, dtype=object)
        for idx in np.ndindex(arr.shape):
            out[idx] = self._center_int(arr[idx])
        return out

    def _shape(self, ring_spec: Any) -> tuple[int, ...]:
        name = self._ring_name(ring_spec)
        if name == "R":
            return (self.n, self.phi)
        if name == "Rp":
            return (self.n, self.n, self.phi)
        if name == "Raux":
            return (self.n, self.phi, self.phi)
        raise ValueError(f"unknown ring spec {ring_spec!r}")

    def _axes(self, ring_spec: Any) -> tuple[str, ...]:
        name = self._ring_name(ring_spec)
        if name == "R":
            return ("X", "W")
        if name == "Rp":
            return ("X", "Y", "W")
        if name == "Raux":
            return ("X", "W", "V")
        raise ValueError(f"unknown ring spec {ring_spec!r}")

    @staticmethod
    def _ring_name(ring_spec: Any) -> str:
        return getattr(ring_spec, "name", str(ring_spec))

    def _zero(self, shape: tuple[int, ...]) -> np.ndarray:
        out = np.empty(shape + (2,), dtype=object)
        out.fill(0)
        return out

    @staticmethod
    def _coeff(data: Any, idx: tuple[int, ...]) -> tuple[int, int]:
        return (int(data[idx + (0,)]), int(data[idx + (1,)]))

    def _elementwise(self, x: Any, y: Any, op) -> np.ndarray:
        x = np.asarray(x, dtype=object)
        y = np.asarray(y, dtype=object)
        if x.shape != y.shape:
            raise ValueError(f"shape mismatch: {x.shape} != {y.shape}")
        out = np.empty(x.shape, dtype=object)
        for idx in np.ndindex(x.shape):
            out[idx] = self._center_int(op(int(x[idx]), int(y[idx])))
        return out

    def _center_int(self, value: Any) -> int:
        q = self.modulus
        r = int(value) % q
        if r >= (q + 1) // 2:
            r -= q
        return r

    @staticmethod
    def _zi_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        ar, ai = a
        br, bi = b
        return (ar * br - ai * bi, ar * bi + ai * br)

    @staticmethod
    def _zi_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        return (a[0] + b[0], a[1] + b[1])

    @staticmethod
    def _zi_i_pow(power: int) -> tuple[int, int]:
        r = power % 4
        return ((1, 0), (0, 1), (-1, 0), (0, -1))[r]

    def _pow_terms(self, var: str, exp: int) -> list[tuple[int, tuple[int, int]]]:
        if var in ("X", "Y"):
            q, r = divmod(exp, self.n)
            return [(r, self._zi_i_pow(q))]
        if var in ("W", "V"):
            r = exp % self.p
            if r <= self.p - 2:
                return [(r, (1, 0))]
            return [(d, (-1, 0)) for d in range(self.phi)]
        raise ValueError(f"unknown variable {var!r}")

    def _add_reduced_monomial(
        self,
        out: np.ndarray,
        axes: tuple[str, ...],
        exps: dict[str, int],
        coeff: tuple[int, int],
    ) -> None:
        terms: list[tuple[tuple[int, ...], tuple[int, int]]] = [((), coeff)]
        for var in axes:
            expanded = []
            for prefix, c0 in terms:
                for degree, factor in self._pow_terms(var, exps.get(var, 0)):
                    expanded.append((prefix + (degree,), self._zi_mul(c0, factor)))
            terms = expanded
        for idx, c in terms:
            cur = self._coeff(out, idx)
            val = self._zi_add(cur, c)
            out[idx + (0,)] = self._center_int(val[0])
            out[idx + (1,)] = self._center_int(val[1])


class RnsSchoolbookBackend(_NotImplementedBackend):
    """P7: multi-q RNS, schoolbook (no NTT)."""
    _phase = "P7"


class RnsNttBackend(_NotImplementedBackend):
    """P8: radix-2 i-twist + Rader/Bluestein NTT (DEC-1 (b))."""
    _phase = "P8"
