"""R^aux batched matrix multiplication (Theorem 4/5, Corollary 3) -- P4a SKELETON.

R^aux = Z[i][X,W,V]/<X^n-i, Phi_p(W), Phi_p(V)>, trace Tr_U over R^aux[U]/<Phi_p(U)>.
X is the batch axis, W,V the matrix axes. This is the W-axis analogue of the
X-axis star kernel (Ring.Rp), used by CtS-W (Theorem 8, P4c).

NAIVE (P4a) = direct 4-variable (X,W,V,U) trace, correctness-first (mirrors how
Ring.Rp star uses the direct Tr_Z, not the NTT form). The Theorem 5 rank-1
O(phi^3) form ([W^j V^k]c = p[C_hat]_{jk} - [A_hat 1 (B_hat' 1)^T]_{jk}) and the
Corollary 3 NTT form C~=A~ B~^H are P8 optimizations (PLAN R4).
"""
from __future__ import annotations

from .params import GLParams
from .ring import Ring, RingElement


def matmul_aux(a: RingElement, b: RingElement, par: GLParams) -> RingElement:
    """Tr_U matrix mult over R^aux (Theorem 4):
    a .aux b = Tr_U( a(X,W,U) * b_bar(X^-1, V^-1, U^-1) ), Tr_U(g)=p*g_0 - sum_u g_u.
    decode_aux(a .aux b)[l] = A^(l) @ B^(l)H (DEC-3, no 1/n). Delegates to
    RingElement.matmul_aux (backend kernel). Implemented in P4a."""
    return a.matmul_aux(b)


def matmul_aux_ntt(a_ntt, b_ntt):
    """DEFERRED to P8: NTT form C~^(l) = A~^(l) B~^(l)H (Corollary 3)."""
    raise NotImplementedError("aux_ops.matmul_aux_ntt is the NTT form; arrives in P8 (Cor.3)")
