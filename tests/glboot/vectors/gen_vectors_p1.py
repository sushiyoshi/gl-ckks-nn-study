"""Frozen P1 ring-operation vectors (pure Python). Ground truth for NaiveZiBackend.

Verified by slot consistency (decode is a ring homomorphism, RN §1):
  decode(a*b) == decode(a) (Hadamard) decode(b)
  decode(transpose(a))[l]_jk == decode(a)[l]_kj
  decode(hermitian(a))[l]_jk == conj(decode(a)[l]_kj)   (same batch l)
  decode(rotateX(a,1))[l]_jk == decode(a)[l]_{j+1,k}
Run:  python3 tests/glboot/vectors/gen_vectors_p1.py
"""
import cmath, math, json, os, random

I = 1j
n, p = 4, 5
phi = p - 1
X_GEN, GAMMA = 5, 2
xexp = [pow(X_GEN, j, 4 * n) for j in range(n)]
wexp = [pow(GAMMA, l, p) for l in range(phi)]
zeta = cmath.exp(2j * math.pi / (4 * n))
eta = cmath.exp(2j * math.pi / p)
zl = [zeta ** e for e in xexp]
el = [eta ** e for e in wexp]


def zeros():
    return [[[0j] * phi for _ in range(n)] for _ in range(n)]


def xpow(e):
    if e >= 0:
        q, r = divmod(e, n)
        res = [0j] * n
        res[r] = I ** q
        return res
    xinv = [0j] * n
    xinv[n - 1] = -I
    res = [0j] * n
    res[0] = 1 + 0j
    for _ in range(-e):
        new = [0j] * n
        for i1, c1 in enumerate(res):
            for i2, c2 in enumerate(xinv):
                dd, co = i1 + i2, c1 * c2
                while dd >= n:
                    dd -= n
                    co *= I
                new[dd] += co
        res = new
    return res


ypow = xpow


def wpow(e):
    e %= p
    res = [0j] * phi
    if e <= p - 2:
        res[e] = 1 + 0j
    else:  # e == p-1 : W^{p-1} = -(1+W+...+W^{p-2})
        for k in range(phi):
            res[k] = -1 + 0j
    return res


def reduce_mono(xa, ya, wd, coef, acc):
    vx, vy, vw = xpow(xa), ypow(ya), wpow(wd)
    for a in range(n):
        if vx[a] == 0:
            continue
        for b in range(n):
            if vy[b] == 0:
                continue
            for d in range(phi):
                if vw[d] != 0:
                    acc[a][b][d] += coef * vx[a] * vy[b] * vw[d]


def mul(e1, e2):
    acc = zeros()
    for a1 in range(n):
        for b1 in range(n):
            for d1 in range(phi):
                c1 = e1[a1][b1][d1]
                if c1 == 0:
                    continue
                for a2 in range(n):
                    for b2 in range(n):
                        for d2 in range(phi):
                            c2 = e2[a2][b2][d2]
                            if c2 != 0:
                                reduce_mono(a1 + a2, b1 + b2, d1 + d2, c1 * c2, acc)
    return acc


def conj_elt(e):
    return [[[e[a][b][d].conjugate() for d in range(phi)] for b in range(n)] for a in range(n)]


def transpose(e):
    out = zeros()
    for a in range(n):
        for b in range(n):
            for d in range(phi):
                out[b][a][d] += e[a][b][d]
    return out


def hermitian(e):
    acc = zeros()
    for a in range(n):
        for b in range(n):
            for d in range(phi):
                c = e[a][b][d].conjugate()
                if c != 0:
                    reduce_mono(-b, -a, -d, c, acc)  # X->Y^-1,Y->X^-1,W->W^-1
    return acc


def rotateX(e, delta):
    f = pow(5, delta, 4 * n)
    acc = zeros()
    for a in range(n):
        for b in range(n):
            for d in range(phi):
                c = e[a][b][d]
                if c != 0:
                    reduce_mono(a * f, b, d, c, acc)
    return acc


def cx3(e):
    return [[[[e[a][b][d].real, e[a][b][d].imag] for d in range(phi)] for b in range(n)] for a in range(n)]


def main():
    random.seed(2)

    def rand():
        return [[[complex(random.randint(-2, 2), random.randint(-2, 2)) for _ in range(phi)]
                 for _ in range(n)] for _ in range(n)]

    a, b = rand(), rand()
    out = dict(
        meta=dict(ring="Rp", n=n, p=p, phi=phi, axes="[X(n)][Y(n)][W(phi)]",
                  note="coeffs[a][b][d] = [re,im]; Gaussian ints. NaiveZiBackend "
                       "to_coeffs (centered) must equal these exactly."),
        a=cx3(a), b=cx3(b),
        mul_ab=cx3(mul(a, b)),
        conj_a=cx3(conj_elt(a)),
        transpose_a=cx3(transpose(a)),
        hermitian_a=cx3(hermitian(a)),
        rotateX_a_delta1=cx3(rotateX(a, 1)),
    )
    path = os.path.join(os.path.dirname(__file__), "ring_toy_a.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print("wrote", path)

    # self-check: ring homomorphism + transpose/hermitian/rotation slot relations
    def decode(e):
        return [[[sum(e[a][b][d] * (zl[j] ** a) * (zl[k] ** b) * (el[l] ** d)
                      for a in range(n) for b in range(n) for d in range(phi))
                  for k in range(n)] for j in range(n)] for l in range(phi)]

    Ma, Mb = decode(a), decode(b)
    Mab = decode(mul(a, b))
    e_hom = max(abs(Mab[l][j][k] - Ma[l][j][k] * Mb[l][j][k])
                for l in range(phi) for j in range(n) for k in range(n))
    Mt, Mh, Mr = decode(transpose(a)), decode(hermitian(a)), decode(rotateX(a, 1))
    e_t = max(abs(Mt[l][j][k] - Ma[l][k][j]) for l in range(phi) for j in range(n) for k in range(n))
    e_h = max(abs(Mh[l][j][k] - Ma[l][k][j].conjugate()) for l in range(phi) for j in range(n) for k in range(n))
    e_r = max(abs(Mr[l][j][k] - Ma[l][(j + 1) % n][k]) for l in range(phi) for j in range(n) for k in range(n))
    print(f"self-check  hom={e_hom:.1e}  transpose={e_t:.1e}  hermitian={e_h:.1e}  rotateX={e_r:.1e}")
    assert max(e_hom, e_t, e_h, e_r) < 1e-9


if __name__ == "__main__":
    main()
