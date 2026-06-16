"""Frozen reference-vector generator for P0 (pure Python, no numpy/sympy).

This is the AUTHORITATIVE ground truth for the cleartext oracle and for Codex
homomorphic tests. It re-derives every quantity with exact Python `complex`
arithmetic, independent of the numpy-based `glboot.oracle`, so the two cross-
check each other. Run:  python3 tests/glboot/vectors/gen_vectors.py

Conventions (see docs/REFERENCE_NOTES.md, docs/B1_trace_normalization.md):
  - zeta = exp(2*pi*I/(4n)),  zeta^n = +i   (iota sign = +I, fixed in params)
  - zeta_j = zeta^{5^j},  eta_l = eta^{gamma^l}
  - Tr_Z(a) = n*[Z^0]a  (Lemma 1);  Tr_W(a) = p*a0 - sum a_j  (Lemma 2)  [DEC-3]
  - Hermitian H(f) = conj_coeffs(f) then Z->Z^{-1} (well-defined on Z[i][Z]/<Z^n-i>)
  - V1 (DEC-5): Tr_Z(H(f)) == conj(Tr_Z(f)); bare Z->Z^{-1} (no conj) is the trap.
"""
import cmath, math, json, random, os

I = 1j


def primitive_root(pr):
    fac, m, d = [], pr - 1, 2
    while d * d <= m:
        if m % d == 0:
            fac.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        fac.append(m)
    for g in range(2, pr):
        if all(pow(g, (pr - 1) // q, pr) != 1 for q in fac):
            return g
    raise RuntimeError


def build(n, p):
    phi = p - 1
    x_gen = 5
    gamma = primitive_root(p)
    xexp = [pow(x_gen, j, 4 * n) for j in range(n)]
    wexp = [pow(gamma, l, p) for l in range(phi)]
    zeta = cmath.exp(2j * math.pi / (4 * n))
    eta = cmath.exp(2j * math.pi / p)
    zl = [zeta ** e for e in xexp]
    el = [eta ** e for e in wexp]
    return dict(n=n, p=p, phi=phi, x_gen=x_gen, gamma=gamma,
                xexp=xexp, wexp=wexp, zl=zl, el=el)


# ---- ring Z[i][Z]/<Z^n - i> (single contraction variable) ----
def smul(a, b, n):
    r = [0j] * n
    for m1, c1 in enumerate(a):
        for m2, c2 in enumerate(b):
            d, co = m1 + m2, c1 * c2
            while d >= n:
                d -= n
                co *= I
            r[d] += co
    return r


def spow(a, k, n):
    r = [1 + 0j] + [0j] * (n - 1)
    for _ in range(k):
        r = smul(r, a, n)
    return r


def subst_Zinv(f, n):
    zinv = [0j] * n
    zinv[n - 1] = -I  # Z^{-1} = -i Z^{n-1}
    r = [0j] * n
    for m, c in enumerate(f):
        zm = spow(zinv, m, n)
        for d in range(n):
            r[d] += c * zm[d]
    return r


def H_full(f, n):
    return subst_Zinv([c.conjugate() for c in f], n)


def B_bare(f, n):
    return subst_Zinv(f, n)


def traceZ(f, n):
    return n * f[0]


def traceZ_rootsum(f, zl):
    return sum(sum(c * (z ** m) for m, c in enumerate(f)) for z in zl)


def matvec(M, v):
    return [sum(M[r][c] * v[c] for c in range(len(v))) for r in range(len(M))]


def inv(M):
    m = len(M)
    A = [[M[r][c] for c in range(m)] + [1 if c == r else 0 for c in range(m)] for r in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        d = A[col][col]
        A[col] = [x / d for x in A[col]]
        for r in range(m):
            if r != col:
                f = A[r][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[col])]
    return [row[m:] for row in A]


def cx(z):
    return [z.real, z.imag]


def main():
    random.seed(0)
    par = build(4, 5)
    n, p, phi, zl, el = par["n"], par["p"], par["phi"], par["zl"], par["el"]
    UX = [[zl[j] ** a for a in range(n)] for j in range(n)]
    UXi = inv(UX)

    # V1 samples
    v1 = []
    for _ in range(8):
        f = [complex(random.randint(-5, 5), random.randint(-5, 5)) for _ in range(n)]
        tz = traceZ(f, n)
        v1.append(dict(
            f=[cx(c) for c in f],
            traceZ=cx(tz),
            traceZ_rootsum=cx(traceZ_rootsum(f, zl)),
            traceZ_Hfull=cx(traceZ(H_full(f, n), n)),
            traceZ_Bbare=cx(traceZ(B_bare(f, n), n)),
            conj_traceZ=cx(tz.conjugate()),
        ))

    # Theorem 2 (DEC-3): Tr_Z(a(X,Z) bbar(Y^-1,Z^-1)) slot == sum_t A_t conj(B_t), no 1/n
    A = [complex(random.randint(-3, 3), random.randint(-3, 3)) for _ in range(n)]
    B = [complex(random.randint(-3, 3), random.randint(-3, 3)) for _ in range(n)]
    ca, cb = matvec(UXi, A), matvec(UXi, B)
    cbbar = subst_Zinv([c.conjugate() for c in cb], n)
    trace_mm = traceZ(smul(ca, cbbar, n), n)
    th2 = dict(A=[cx(c) for c in A], B=[cx(c) for c in B],
               trace=cx(trace_mm),
               expected_ABh=cx(sum(A[t] * B[t].conjugate() for t in range(n))))

    # Lemma 2 (Phi_p trace)
    aW = [complex(random.randint(-4, 4), random.randint(-4, 4)) for _ in range(phi)]
    lem2 = dict(a=[cx(c) for c in aW],
                traceW_formula=cx(p * aW[0] - sum(aW)),
                traceW_rootsum=cx(sum(sum(c * (e ** m) for m, c in enumerate(aW)) for e in el)))

    out = dict(
        meta=dict(n=n, p=p, phi=phi, x_gen=par["x_gen"], gamma=par["gamma"],
                  x_exps=par["xexp"], w_exps=par["wexp"], iota_sign="+I (zeta^n=+i)",
                  primitive_root_257=primitive_root(257)),
        v1_hermitian=v1,
        theorem2_matmul=th2,
        lemma2_traceW=lem2,
        note="Generated by tests/glboot/vectors/gen_vectors.py (pure Python). "
             "Authoritative ground truth; glboot.oracle (numpy) must match within tol.",
    )
    path = os.path.join(os.path.dirname(__file__), "toy_a.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", path)
    print("V1 sample: traceZ_Hfull == conj(traceZ)?",
          all(abs(complex(*s["traceZ_Hfull"]) - complex(*s["conj_traceZ"])) < 1e-6 for s in v1))
    print("Theorem2 match (no 1/n)?",
          abs(complex(*th2["trace"]) - complex(*th2["expected_ABh"])) < 1e-6)


if __name__ == "__main__":
    main()
