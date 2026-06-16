"""P0: RNS prime generation + CRT roundtrip (numpy-free). Acceptance: PLAN §3 P0."""
from __future__ import annotations

import random

from glboot import rns


def test_is_prime_small():
    assert rns.is_prime(2) and rns.is_prime(257) and rns.is_prime(1073741441)
    assert not rns.is_prime(1) and not rns.is_prime(0) and not rns.is_prime(1073741442)


def test_gen_ntt_primes_condition():
    cond = 4 * 4 * 5  # toy_a
    primes = rns.gen_ntt_primes(11, 30, cond)
    assert len(primes) == 11
    assert len(set(primes)) == 11
    for q in primes:
        assert q < (1 << 30)
        assert q % cond == 1
        assert rns.is_prime(q)


def test_gen_ntt_primes_exclude():
    cond = 4 * 4 * 5
    base = rns.gen_ntt_primes(3, 30, cond)
    more = rns.gen_ntt_primes(3, 30, cond, exclude=tuple(base))
    assert set(base).isdisjoint(more)


def test_crt_roundtrip_centered():
    primes = tuple(rns.gen_ntt_primes(4, 30, 80))
    Q = 1
    for q in primes:
        Q *= q
    rng = random.Random(7)
    for _ in range(1000):
        v = rng.randint(-(Q // 2), Q // 2)
        assert rns.crt_reconstruct(rns.crt_decompose(v, primes), primes) == v
