"""RNS limb arithmetic foundations (P0 scope: prime generation + CRT).

P0 implements only the backend-independent number theory needed by `params`
and the cleartext oracle:
  - NTT-friendly prime generation (q < 2**bit, q ≡ 1 (mod 4*n*p))   [RN Lemma 5]
  - CRT reconstruct / decompose with centered representative         [RN §3, B1]

The vectorized per-limb int64 ops (Barrett, mul_mod, base_extend) belong to the
RNS backends (P7); their signatures live in docs/DESIGN.md §2 and are added then.
Keeping this module numpy-free lets `params` import anywhere.
"""
from __future__ import annotations

from functools import reduce

# Deterministic Miller-Rabin witnesses are sufficient for all 32-bit integers.
_MR_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    """Deterministic primality test (correct for n < 3.3e24, covers <2**30)."""
    if n < 2:
        return False
    for w in _MR_WITNESSES:
        if n % w == 0:
            return n == w
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_WITNESSES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gen_ntt_primes(num: int, bit: int, modulus_cond: int,
                   exclude: tuple[int, ...] = ()) -> list[int]:
    """Return `num` distinct primes q < 2**bit with q ≡ 1 (mod modulus_cond).

    modulus_cond = 4*n*p so that Z_q contains primitive (4n)-th and p-th roots of
    unity (RN Lemma 5 / NTT root structure). Primes are taken from just below
    2**bit downward (largest first) for a deterministic, reproducible chain.
    Requires bit <= 30 elsewhere (int64 overflow safety, PLAN §1.3 / DESIGN §16).
    """
    if modulus_cond % 2 == 0:
        # q ≡ 1 (mod modulus_cond) already forces q odd; fine.
        pass
    out: list[int] = []
    bound = 1 << bit
    q = ((bound - 1) // modulus_cond) * modulus_cond + 1
    if q >= bound:
        q -= modulus_cond
    excl = set(exclude)
    while len(out) < num and q > 1:
        if q not in excl and is_prime(q):
            out.append(q)
        q -= modulus_cond
    if len(out) < num:
        raise ValueError(
            f"only found {len(out)}/{num} primes < 2**{bit} with q ≡ 1 (mod {modulus_cond})")
    return out


def crt_reconstruct(residues: list[int], primes: tuple[int, ...]) -> int:
    """CRT-combine per-prime residues into the CENTERED representative in
    (-Q/2, Q/2], Q = prod(primes). Single integer (Python int)."""
    Q = reduce(lambda a, b: a * b, primes)
    x = 0
    for r, qi in zip(residues, primes):
        Mi = Q // qi
        x += (r % qi) * Mi * pow(Mi, -1, qi)
    x %= Q
    return x - Q if x > Q // 2 else x


def crt_decompose(value: int, primes: tuple[int, ...]) -> list[int]:
    """Split an integer into per-prime residues in [0, qi)."""
    return [value % qi for qi in primes]
