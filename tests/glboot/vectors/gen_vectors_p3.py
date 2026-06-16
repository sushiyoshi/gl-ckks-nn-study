"""Frozen P3 ct-pt matmul (star-product) vectors (pure Python). Ground truth for
NaiveZiBackend.star.

a (*) b := Tr_Z( a(X,Z,W) * b_bar(Y^-1, Z^-1, W^-1) ),  Tr_Z = n*[Z^0]  (RN §2/§3).
  a(X,Z,W)            : a with its Y variable RENAMED to Z.
  b_bar(Y^-1,Z^-1,W^-1): conj(b) with X->Y^-1, Y->Z^-1, W->W^-1.

Slot identity verified here (decode is a ring hom, Theorem 2, DEC-3, NO 1/n):
  decode(a (*) b)[l] == decode(a)[l] @ conj(decode(b)[l]).T   (= A @ B^H)
Run:  python3 tests/glboot/vectors/gen_vectors_p3.py
"""
import cmath, math, json, os, random

I = 1j
n, p = 4, 5
phi = p - 1
X_GEN, GAMMA = 5, 2
zeta = cmath.exp(2j * math.pi / (4 * n))
eta = cmath.exp(2j * math.pi / p)
zl = [zeta ** pow(X_GEN, j, 4 * n) for j in range(n)]
el = [eta ** pow(GAMMA, l, p) for l in range(phi)]


def ipow(k):
    return (1j) ** (k % 4)


def wexpand(e):
    """W^e under Phi_p: list of (degree, coef). W^p=1; W^{p-1} = -(1+...+W^{p-2})."""
    e %= p
    if e <= p - 2:
        return [(e, 1 + 0j)]
    return [(d, -1 + 0j) for d in range(phi)]


def star(a, b):
    """a, b: (n,n,phi) nested lists (X,Y,W). Returns (n,n,phi)."""
    # b_bar(Y,Z,W): conj(b), X->Y^-1, Y->Z^-1, W->W^-1
    Vbar = [[[0j] * phi for _ in range(n)] for _ in range(n)]   # (Y,Z,W)
    for ax in range(n):
        for by in range(n):
            for d in range(phi):
                c = b[ax][by][d].conjugate()
                if c == 0:
                    continue
                qy, ry = divmod(-ax, n)
                qz, rz = divmod(-by, n)
                f = c * ipow(qy) * ipow(qz)
                for wd, wc in wexpand(-d):
                    Vbar[ry][rz][wd] += f * wc
    out = [[[0j] * phi for _ in range(n)] for _ in range(n)]    # (X,Y,W)
    for xu in range(n):
        for zu in range(n):           # a's Y axis acts as Z
            for wu in range(phi):
                cu = a[xu][zu][wu]
                if cu == 0:
                    continue
                for yv in range(n):
                    for zv in range(n):
                        for wv in range(phi):
                            cv = Vbar[yv][zv][wv]
                            if cv == 0:
                                continue
                            qz, rz = divmod(zu + zv, n)
                            if rz != 0:        # Tr_Z = n*[Z^0]
                                continue
                            coef = cu * cv * ipow(qz) * n
                            for wd, wc in wexpand(wu + wv):
                                out[xu][yv][wd] += coef * wc
    return out


def cx3(e):
    return [[[[e[a][b][d].real, e[a][b][d].imag] for d in range(phi)]
             for b in range(n)] for a in range(n)]


def decode(e):
    return [[[sum(e[a][b][d] * (zl[j] ** a) * (zl[k] ** b) * (el[l] ** d)
                  for a in range(n) for b in range(n) for d in range(phi))
              for k in range(n)] for j in range(n)] for l in range(phi)]


def main():
    random.seed(3)

    def rand():
        return [[[complex(random.randint(-2, 2), random.randint(-2, 2)) for _ in range(phi)]
                 for _ in range(n)] for _ in range(n)]

    a, b = rand(), rand()
    sab = star(a, b)
    out = dict(
        meta=dict(ring="Rp", n=n, p=p, phi=phi, axes="[X(n)][Y(n)][W(phi)]",
                  op="star = ct-pt matmul kernel Tr_Z(a(X,Z,W)*bbar(Y^-1,Z^-1,W^-1))",
                  note="decode(star(a,b))[l] = A^(l) @ B^(l)H (Th.2, DEC-3, no 1/n)."),
        a=cx3(a), b=cx3(b), star_ab=cx3(sab),
    )
    path = os.path.join(os.path.dirname(__file__), "star_toy_a.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print("wrote", path)

    # self-check: slot identity decode(star(a,b)) == A @ B^H (batched over l)
    Ma, Mb, Msab = decode(a), decode(b), decode(sab)
    err = 0.0
    for l in range(phi):
        for j in range(n):
            for k in range(n):
                ref = sum(Ma[l][j][t] * Mb[l][k][t].conjugate() for t in range(n))
                err = max(err, abs(Msab[l][j][k] - ref))
    print(f"self-check  star slot err = {err:.2e}")
    assert err < 1e-9


if __name__ == "__main__":
    main()
