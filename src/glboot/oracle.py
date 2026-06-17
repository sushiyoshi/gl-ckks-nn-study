"""Cleartext reference oracle (numpy) -- ground truth for all homomorphic tests.

This module computes, in the clear, the exact expected results that every
homomorphic operation must match after decrypt (PLAN §4, DESIGN §14). It is the
SECOND, numpy-based realization of the math independently frozen by
tests/glboot/vectors/gen_vectors.py (pure Python); the two must agree.

Conventions (single source of truth: docs/REFERENCE_NOTES.md §10, docs/B1):
  zeta = exp(2j*pi/(4n)), zeta_j = zeta^{5^j};  eta_l = eta^{gamma^l}
  Tr_Z(a) = n * [Z^0]a            (Lemma 1, DEC-3)
  Tr_W(a) = p*a_0 - sum_j a_j     (Lemma 2)
  slot matmul = A @ B^H           (Theorem 2, NO 1/n -- DEC-3/B1)
  Hermitian H(f) = conj_coeffs(f) then Z -> Z^{-1}  (V1 / DEC-5)

Requires numpy (and sympy only if extended). Install: pip install numpy sympy.
"""
from __future__ import annotations

import numpy as np

from .params import GLParams


# ---- root systems -------------------------------------------------------
def x_points(par: GLParams) -> np.ndarray:
    """zeta_j = zeta^{5^j}, j in [0,n).  zeta primitive (4n)-th root, zeta^n=+i."""
    zeta = np.exp(2j * np.pi / (4 * par.n))
    exps = [pow(par.x_gen, j, 4 * par.n) for j in range(par.n)]
    return zeta ** np.array(exps)


def w_points(par: GLParams) -> np.ndarray:
    """eta_l = eta^{gamma^l}, l in [0,phi(p)).  eta primitive p-th root."""
    eta = np.exp(2j * np.pi / par.p)
    exps = [pow(par.gamma, l, par.p) for l in range(par.phi_p)]
    return eta ** np.array(exps)


def _vander(points: np.ndarray, ncoeff: int) -> np.ndarray:
    """U[j, a] = points[j]**a  (decode matrix along one axis)."""
    return points[:, None] ** np.arange(ncoeff)[None, :]


# ---- encode / decode (tensor DFT over X, Y, W) --------------------------
def decode(coeffs: np.ndarray, par: GLParams, delta: float = 1.0) -> np.ndarray:
    """coeffs[a,b,d] (X,Y,W degrees) -> matrices M[l,j,k] = (1/delta) tau(m).

    M[l,j,k] = (1/delta) sum_{a,b,d} c[a,b,d] zX_j^a zX_k^b eW_l^d.
    """
    UX = _vander(x_points(par), par.n)            # (n, n)  UX[j,a] = zX_j^a
    UW = _vander(w_points(par), par.phi_p)        # (phi, phi)
    # contract a with UX (->j), b with UX (->k), d with UW (->l)
    M = np.einsum("abd,ja,kb,ld->ljk", coeffs, UX, UX, UW)
    return M / delta


def decode_aux(coeffs: np.ndarray, par: GLParams, delta: float = 1.0) -> np.ndarray:
    """R^aux decode (Theorem 4): coeffs[x,w,v] (X,W,V degrees) -> M[l,j,k].

    X is the BATCH axis (zeta_l), W,V are the matrix axes (eta_j, eta_k):
    M[l,j,k] = (1/delta) sum_{x,w,v} c[x,w,v] zeta_l^x eta_j^w eta_k^v.
    """
    UX = _vander(x_points(par), par.n)            # (n, n)   UX[l,x]
    UW = _vander(w_points(par), par.phi_p)        # (phi,phi)
    M = np.einsum("xwv,lx,jw,kv->ljk", coeffs, UX, UW, UW)
    return M / delta


def encode(matrices: np.ndarray, par: GLParams, delta: float) -> np.ndarray:
    """round(delta * tau^{-1}(M)) -> Gaussian-integer coeffs c[a,b,d].

    Inverse multi-DFT (per-axis inverse), then scale by delta and round real and
    imaginary parts independently to the nearest integer.
    """
    UXi = np.linalg.inv(_vander(x_points(par), par.n))
    UWi = np.linalg.inv(_vander(w_points(par), par.phi_p))
    c = np.einsum("ljk,aj,bk,dl->abd", matrices, UXi, UXi, UWi)
    c = delta * c
    return np.round(c.real) + 1j * np.round(c.imag)


# ---- trace (DEC-3 normalization) ----------------------------------------
def trace_Z(coeffs_along_Z: np.ndarray, n: int) -> np.ndarray:
    """Tr_Z = n * [Z^0]a  (Lemma 1). `coeffs_along_Z` has the Z axis FIRST."""
    return n * coeffs_along_Z[0]


def trace_W(coeffs_along_W: np.ndarray, p: int) -> np.ndarray:
    """Tr_W = p*a_0 - sum_j a_j  (Lemma 2). W axis FIRST."""
    return p * coeffs_along_W[0] - coeffs_along_W.sum(axis=0)


# ---- batched matrix multiplication (Theorem 2, slot level) --------------
def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Batched A @ B^H over l: out[l] = A[l] @ conj(B[l]).T  (NO 1/n, DEC-3)."""
    return np.einsum("ljt,lkt->ljk", A, np.conj(B))


# ---- Hermitian involution on Z[i][Z]/<Z^n - i> (V1 / DEC-5) -------------
def _z_mul(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    r = np.zeros(n, dtype=complex)
    for m1 in range(n):
        for m2 in range(n):
            d, co = m1 + m2, a[m1] * b[m2]
            while d >= n:
                d -= n
                co *= 1j          # Z^n = i
            r[d] += co
    return r


def _subst_Zinv(f: np.ndarray, n: int) -> np.ndarray:
    """Substitute Z -> Z^{-1} (= -i Z^{n-1}) and reduce by Z^n = i."""
    zinv = np.zeros(n, dtype=complex)
    zinv[n - 1] = -1j
    out = np.zeros(n, dtype=complex)
    zpow = np.zeros(n, dtype=complex)
    zpow[0] = 1.0
    for m in range(n):
        out += f[m] * zpow
        zpow = _z_mul(zpow, zinv, n)
    return out


def hermitian_Z(f: np.ndarray, n: int) -> np.ndarray:
    """H(f) = conj_coeffs(f) then Z -> Z^{-1}. Well-defined automorphism of
    Z[i][Z]/<Z^n - i>; satisfies Tr_Z(H(f)) = conj(Tr_Z(f)) (V1)."""
    return _subst_Zinv(np.conj(f), n)


def bare_inv_Z(f: np.ndarray, n: int) -> np.ndarray:
    """TRAP: Z -> Z^{-1} WITHOUT conjugation. NOT the Hermitian; gives
    Tr_Z = Tr_Z(f) (unconjugated). Use only to demonstrate the V1 failure."""
    return _subst_Zinv(f, n)


# ---- ModRaise / CtS reference -------------------------------------------
def mod_raise(coeffs: np.ndarray, q: int, Q: int):
    """Centered lift q->Q. Returns (m_plus_qI, I): I = round of removed multiple.
    Here coeffs are integer (Gaussian) coefficients already centered mod q."""
    cen = ((coeffs.real.astype(np.int64) + q // 2) % q) - q // 2
    cen_i = ((coeffs.imag.astype(np.int64) + q // 2) % q) - q // 2
    centered = cen + 1j * cen_i
    I = (coeffs - centered) / q
    return centered, I


def cts(M_mr: np.ndarray, par: GLParams) -> np.ndarray:
    """Reference CoeffToSlot target for one coefficient matrix M (shape (n, phi)):
    U_X^{-1} @ M @ U_W^{-1T}  (RN §5). Returns (n, phi)."""
    return uX_inv(par) @ M_mr @ uW_inv(par).T


# ---- DFT matrices + R (X,W) encode/decode (bootstrap, RN §4/§5) ----------
def uX_inv(par: GLParams) -> np.ndarray:
    """U_X^{-1}, U_X = [zeta^{5^i j}] (n x n)."""
    return np.linalg.inv(_vander(x_points(par), par.n))


def uW_inv(par: GLParams) -> np.ndarray:
    """U_W^{-1}, U_W = [eta^{gamma^i j}] (phi x phi)."""
    return np.linalg.inv(_vander(w_points(par), par.phi_p))


def decode_xw(coeffs: np.ndarray, par: GLParams, delta: float = 1.0) -> np.ndarray:
    """R = Z[i][X,W] decode: c[a,d] (X,W) -> M[alpha,beta] = (1/delta) sum
    c[a,d] zeta_alpha^a eta_beta^d.  Shape (n, phi)."""
    UX = _vander(x_points(par), par.n)            # UX[alpha,a]
    UW = _vander(w_points(par), par.phi_p)        # UW[beta,d]
    return np.einsum("ad,xa,bd->xb", coeffs, UX, UW) / delta


def encode_xw(M: np.ndarray, par: GLParams, delta: float) -> np.ndarray:
    """Inverse of decode_xw: M[alpha,beta] (n,phi) -> Gaussian-int coeffs c[a,d]."""
    UXi = uX_inv(par)
    UWi = uW_inv(par)
    c = delta * np.einsum("ab,xa,db->xd", M, UXi, UWi)
    return np.round(c.real) + 1j * np.round(c.imag)


# ---- comparison ----------------------------------------------------------
def assert_close(got: np.ndarray, expected: np.ndarray,
                 atol: float = 1e-6, rtol: float = 1e-6) -> None:
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected),
                               atol=atol, rtol=rtol)
