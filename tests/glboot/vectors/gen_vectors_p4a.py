"""Frozen P4a R^aux Tr_U matmul vectors (pure Python). Ground truth for
NaiveZiBackend.matmul_aux.

R^aux = Z[i][X,W,V]/<X^n-i, Phi_p(W), Phi_p(V)>; coeffs shape (n,phi,phi)=(X,W,V).
X is the BATCH axis (zeta_l), W,V are the matrix axes (eta_j, eta_k).

matmul_aux(a,b) := Tr_U( a(X,W,U) * b_bar(X^-1, V^-1, U^-1) )  (RN §4, Th.4),
  Tr_U(g) = p*g_0 - sum_{u} g_u   (Lemma 2, Phi_p trace).
  a(X,W,U)            : a with its V variable RENAMED to U.
  b_bar(X^-1,V^-1,U^-1): conj(b) with X->X^-1, W->V^-1, V->U^-1.

NAIVE = direct 4-variable (X,W,V,U) trace (correctness-first). The Th.5 rank-1
O(phi^3) form and the Cor.3 NTT form C~=A~ B~^H are P8 optimizations.

Slot identity verified here (Theorem 4, DEC-3, no 1/n):
  decode_aux(matmul_aux(a,b))[l] == decode_aux(a)[l] @ conj(decode_aux(b)[l]).T
Run:  python3 tests/glboot/vectors/gen_vectors_p4a.py
"""
import cmath, math, json, os, random

I = 1j
n, p = 4, 5
phi = p - 1
X_GEN, GAMMA = 5, 2
zeta = cmath.exp(2j * math.pi / (4 * n))
eta = cmath.exp(2j * math.pi / p)
zl = [zeta ** pow(X_GEN, l, 4 * n) for l in range(n)]      # X batch points
el = [eta ** pow(GAMMA, t, p) for t in range(phi)]          # W,V points


def ipow(k):
    return (1j) ** (k % 4)


def wexpand(e):
    """W/V/U^e under Phi_p: list of (degree, coef). W^p=1; W^{p-1}=-(1+..+W^{p-2})."""
    e %= p
    if e <= p - 2:
        return [(e, 1 + 0j)]
    return [(d, -1 + 0j) for d in range(phi)]


def matmul_aux(a, b):
    """a, b: (n,phi,phi) nested lists (X,W,V). Returns (n,phi,phi)."""
    # b_bar(X,V,U): conj(b), X->X^-1, W->V^-1, V->U^-1
    bbar = [[[0j] * phi for _ in range(phi)] for _ in range(n)]   # (X,V,U)
    for x in range(n):
        for w in range(phi):
            for v in range(phi):
                c = b[x][w][v].conjugate()
                if c == 0:
                    continue
                qx, rx = divmod(-x, n)
                f = c * ipow(qx)
                for vv, vc in wexpand(-w):       # W -> V^-1
                    for uu, uc in wexpand(-v):   # V -> U^-1
                        bbar[rx][vv][uu] += f * vc * uc
    # product a(X,W,U) * bbar(X,V,U) -> g(X,W,V,U), then Tr_U = p*g0 - sum_u
    g = [[[[0j] * phi for _ in range(phi)] for _ in range(phi)] for _ in range(n)]  # (X,W,V,U)
    for x1 in range(n):
        for w in range(phi):            # a's W (basis index, carried)
            for u1 in range(phi):       # a's U (= a's renamed V)
                ca = a[x1][w][u1]
                if ca == 0:
                    continue
                for x2 in range(n):
                    for v in range(phi):    # bbar's V (carried)
                        for u2 in range(phi):
                            cb = bbar[x2][v][u2]
                            if cb == 0:
                                continue
                            qx, rx = divmod(x1 + x2, n)
                            coef = ca * cb * ipow(qx)
                            for ud, uc in wexpand(u1 + u2):
                                g[rx][w][v][ud] += coef * uc
    out = [[[0j] * phi for _ in range(phi)] for _ in range(n)]
    for x in range(n):
        for w in range(phi):
            for v in range(phi):
                tot = sum(g[x][w][v][u] for u in range(phi))
                out[x][w][v] = p * g[x][w][v][0] - tot
    return out


def cx3(e):
    return [[[[e[x][w][v].real, e[x][w][v].imag] for v in range(phi)]
             for w in range(phi)] for x in range(n)]


def decode_aux(e):
    return [[[sum(e[x][w][v] * (zl[l] ** x) * (el[j] ** w) * (el[k] ** v)
                  for x in range(n) for w in range(phi) for v in range(phi))
              for k in range(phi)] for j in range(phi)] for l in range(n)]


def main():
    random.seed(4)

    def rand():
        return [[[complex(random.randint(-2, 2), random.randint(-2, 2)) for _ in range(phi)]
                 for _ in range(phi)] for _ in range(n)]

    a, b = rand(), rand()
    c = matmul_aux(a, b)
    out = dict(
        meta=dict(ring="Raux", n=n, p=p, phi=phi, axes="[X(n)][W(phi)][V(phi)]",
                  op="matmul_aux = Tr_U(a(X,W,U)*bbar(X^-1,V^-1,U^-1)), Tr_U=p*g0-sum",
                  note="decode_aux(matmul_aux(a,b))[l] = A^(l) @ B^(l)H (Th.4, DEC-3)."),
        a=cx3(a), b=cx3(b), matmul_aux_ab=cx3(c),
    )
    path = os.path.join(os.path.dirname(__file__), "aux_toy_a.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print("wrote", path)

    Ma, Mb, Mc = decode_aux(a), decode_aux(b), decode_aux(c)
    err = 0.0
    for l in range(n):
        for j in range(phi):
            for k in range(phi):
                ref = sum(Ma[l][j][t] * Mb[l][k][t].conjugate() for t in range(phi))
                err = max(err, abs(Mc[l][j][k] - ref))
    print(f"self-check  matmul_aux slot err = {err:.2e}")
    assert err < 1e-9


if __name__ == "__main__":
    main()
