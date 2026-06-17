"""encode / decode between matrix slots and R' coefficients (P2 -- SKELETON).

tau : R' -> C^{phi x n x n},  m(zeta_j, zeta_k, eta_l) = M^(l)_{j,k}   (RN §1)
  zeta_j = zeta^{x_gen^j} (zeta a primitive 4n-th root, zeta^n = +i)
  eta_l  = eta^{gamma^l}  (eta a primitive p-th root)
encode = round(Delta * tau^{-1}(M)) into Gaussian-integer coeffs.

IMPLEMENTATION RULE (independence): build the Vandermonde DFT here directly from
GLParams (x_gen, gamma, n, p) -- do NOT import glboot.oracle. oracle.py is the
independently frozen ground truth; the P2 tests assert this module AGREES with it,
so the two code paths must stay separate (PLAN §4, the P0/P1 dual-realization rule).

Codex implements the bodies; the signatures below are the fixed contract.
"""
from __future__ import annotations

import numpy as np

from .params import GLParams
from .ring import Ring, RingElement


def _vander(points: np.ndarray, ncoeff: int) -> np.ndarray:
    """Decode matrix U[j,a] = points[j]**a."""
    return points[:, None] ** np.arange(ncoeff)[None, :]


def _x_points(par: GLParams) -> np.ndarray:
    zeta = np.exp(2j * np.pi / (4 * par.n))
    exps = np.array([pow(par.x_gen, j, 4 * par.n) for j in range(par.n)])
    return zeta ** exps


def _w_points(par: GLParams) -> np.ndarray:
    eta = np.exp(2j * np.pi / par.p)
    exps = np.array([pow(par.gamma, l, par.p) for l in range(par.phi_p)])
    return eta ** exps


def decode(m: RingElement, par: GLParams, delta: float = 1.0) -> np.ndarray:
    """tau(m)/Delta -> complex array M[l, j, k] of shape (phi_p, n, n).

    M[l,j,k] = (1/delta) sum_{a,b,d} c[a,b,d] zeta_j^a zeta_k^b eta_l^d,
    where c = m.to_coeffs() (centered Gaussian-int coeffs, shape (n, n, phi_p)).
    """
    coeffs = m.to_coeffs()
    UX = _vander(_x_points(par), par.n)
    UW = _vander(_w_points(par), par.phi_p)
    return np.einsum("abd,ja,kb,ld->ljk", coeffs, UX, UX, UW) / delta


def encode(matrices: np.ndarray, par: GLParams, delta: float, backend,
           ring: Ring = Ring.Rp) -> RingElement:
    """round(Delta * tau^{-1}(M)) -> RingElement on `ring` over `backend`.

    Inverse per-axis DFT of `matrices` (shape (phi_p, n, n)), scaled by delta,
    real and imaginary parts rounded independently to nearest integer.
    """
    matrices = np.asarray(matrices)
    expected = (par.phi_p, par.n, par.n)
    if matrices.shape != expected:
        raise ValueError(f"expected matrices shape {expected}, got {matrices.shape}")

    UXi = np.linalg.inv(_vander(_x_points(par), par.n))
    UWi = np.linalg.inv(_vander(_w_points(par), par.phi_p))
    coeffs = np.einsum("ljk,aj,bk,dl->abd", matrices, UXi, UXi, UWi)
    scaled = delta * coeffs
    gaussian_ints = np.round(scaled.real) + 1j * np.round(scaled.imag)
    return RingElement.from_coeffs(gaussian_ints, ring, backend)


def encode_dft_matrix(kind: str, par: GLParams, delta: float, backend) -> RingElement:
    """Encode a DFT/encoding matrix as an Rp plaintext for CtS/StC (RN §5, P4b/P4c).

    kind='uX_inv': U_X^{-1} into the (X,Y) slots, constant over the W batch
      (a(zeta_j, zeta_k) = (U_X^{-1})_{jk}); the result has W-support only at W^0.
    (kind 'uW_inv','uX','uW' arrive with their phases.)
    """
    if kind == "uX_inv":
        ux_inv = np.linalg.inv(_vander(_x_points(par), par.n))
        matrices = np.empty((par.phi_p, par.n, par.n), dtype=complex)
        for l in range(par.phi_p):
            matrices[l] = ux_inv
        return encode(matrices, par, delta, backend)

    if kind == "uX":
        ux = _vander(_x_points(par), par.n)
        matrices = np.empty((par.phi_p, par.n, par.n), dtype=complex)
        for l in range(par.phi_p):
            matrices[l] = ux
        return encode(matrices, par, delta, backend)

    if kind == "uW_inv":
        # U_W^{-1} into (W,V) slots, constant over the X batch (X^0 support):
        # plain inverse 2D DFT + round (parallel to uX_inv; no per-coeff fudging).
        uw_inv = np.linalg.inv(_vander(_w_points(par), par.phi_p))
        c2 = np.einsum("jk,wj,vk->wv", uw_inv, uw_inv, uw_inv)
        coeffs = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex)
        coeffs[0, :, :] = np.round((delta * c2).real) + 1j * np.round((delta * c2).imag)
        return RingElement.from_coeffs(coeffs, Ring.Raux, backend)

    if kind == "uW":
        # U_W into (W,V) slots, constant over the X batch (X^0 support).
        uw = _vander(_w_points(par), par.phi_p)
        uw_inv = np.linalg.inv(_vander(_w_points(par), par.phi_p))
        c2 = np.einsum("jk,wj,vk->wv", uw, uw_inv, uw_inv)
        coeffs = np.zeros((par.n, par.phi_p, par.phi_p), dtype=complex)
        coeffs[0, :, :] = np.round((delta * c2).real) + 1j * np.round((delta * c2).imag)
        return RingElement.from_coeffs(coeffs, Ring.Raux, backend)

    raise NotImplementedError(f"encoding.encode_dft_matrix({kind!r}) is deferred")
