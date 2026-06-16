"""Scheme parameters for one GL bootstrapping instance (P0, numpy-free).

Concrete values are computed/verified by the architect (see /tmp validation and
tests/glboot/vectors/gen_vectors.py):
  - gamma(5)=2, gamma(7)=3, primitive_root(257)=3
  - x_gen = 5 (generator of {k ≡ 1 mod 4} in Z*_{4n}); zeta^n = +i  (iota = +I)
  - level budget (L+1) from docs/B3_level_budget.md
Typenames/contracts: docs/DESIGN.md §1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce

from . import rns

# Fixed convention: the positive square root of -1 used everywhere (DEC-1).
# zeta = exp(2*pi*I/(4n)) gives zeta^n = +i; the NTT backend (P8) picks the
# per-limb iota matching this (+I) sign. Single source of truth.
IOTA_SIGN = "+I"
PRIME_BIT = 30          # q_i < 2**30  (int64 overflow safety, PLAN §1.3)


def primitive_root(pr: int) -> int:
    """Smallest primitive root mod prime `pr` (generator of Z_pr^*)."""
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
    raise ValueError(f"no primitive root found mod {pr}")


@dataclass(frozen=True)
class GLParams:
    """One GL bootstrapping parameter set. See docs/DESIGN.md §1."""
    name: str
    n: int                       # power-of-two matrix dim (X, Y axes)
    p: int                       # odd prime power (W, V axes)
    gamma: int                   # generator of (Z/pZ)^*
    x_gen: int                   # generator of X/Y power-index set (=5)
    primes: tuple[int, ...]      # NTT-friendly modulus chain {q_i}
    p_special: tuple[int, ...]   # special primes for key switching (P)
    delta_bits: int              # log2 of scaling factor Delta
    h: int | None                # Hamming weight of s (None = Uniform)
    h_tilde: int                 # Hamming weight of sparse secret s'
    iota_sign: str = IOTA_SIGN
    spec_target: bool = False    # True => full e2e not run (Table 1, C4)

    @property
    def phi_p(self) -> int:
        # valid for p prime (toy/Table1 use primes); extend for prime powers later
        return self.p - 1

    @property
    def modulus_cond(self) -> int:
        return 4 * self.n * self.p          # q_i ≡ 1 (mod 4np)  [RN Lemma 5]

    @property
    def Q(self) -> int:
        return reduce(lambda a, b: a * b, self.primes)

    @property
    def QP(self) -> int:
        return reduce(lambda a, b: a * b, self.primes + self.p_special)

    @property
    def num_levels(self) -> int:
        return len(self.primes) - 1

    def validate(self) -> None:
        cond = self.modulus_cond
        for q in self.primes + self.p_special:
            assert q < (1 << PRIME_BIT), f"{q} >= 2**{PRIME_BIT} (int64 risk)"
            assert q % cond == 1, f"{q} !≡ 1 (mod {cond})"
            assert rns.is_prime(q), f"{q} not prime"
        assert pow(self.gamma, self.p - 1, self.p) == 1
        assert all(pow(self.gamma, k, self.p) != 1 for k in range(1, self.p - 1))
        assert len(set(self.primes + self.p_special)) == len(self.primes) + len(self.p_special)


def _make(name, n, p, num_primes, num_special, *, h, h_tilde,
          delta_bits=PRIME_BIT, spec_target=False) -> GLParams:
    cond = 4 * n * p
    chain = gen = rns.gen_ntt_primes(num_primes + num_special, PRIME_BIT, cond)
    primes = tuple(chain[:num_primes])
    p_special = tuple(chain[num_primes:num_primes + num_special])
    par = GLParams(name=name, n=n, p=p, gamma=primitive_root(p), x_gen=5,
                   primes=primes, p_special=p_special, delta_bits=delta_bits,
                   h=h, h_tilde=h_tilde, spec_target=spec_target)
    par.validate()
    return par


def toy_a() -> GLParams:
    """n=4, p=5, phi=4 (=n). Primary toy: shortest path through Th.8 (phi=n).
    L+1 = 11 per docs/B3 (CtS 2 + EvalMod 4 + StC 2 + 3 output)."""
    return _make("toy_a", 4, 5, num_primes=11, num_special=3, h=None, h_tilde=4)


def toy_b() -> GLParams:
    """n=4, p=7, phi=6 (>n). Exercises Th.8 phi(p)>n padding branch."""
    return _make("toy_b", 4, 7, num_primes=13, num_special=3, h=None, h_tilde=4)


def table1_ours() -> GLParams:
    """n=64, p=257, phi=256. Table 1 'Ours'. SPEC TARGET: full e2e not run on
    this machine (C4); used for parameter/cost reconciliation only.
    L+1 ~ 25 (log2 Q ~ 748); QP adds special primes (log2 QP ~ 868)."""
    return _make("table1_ours", 64, 257, num_primes=25, num_special=4,
                 h=None, h_tilde=128, spec_target=True)
