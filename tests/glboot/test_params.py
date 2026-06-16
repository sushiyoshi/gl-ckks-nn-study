"""P0: params correctness (numpy-free). Acceptance: PLAN §3 P0."""
from __future__ import annotations

from glboot import params, rns


def test_all_presets_validate(toy_a, toy_b, table1):
    for par in (toy_a, toy_b, table1):
        par.validate()  # primes ≡ 1 mod 4np, prime, < 2**30; gamma generator


def test_ntt_friendly_condition(toy_a, toy_b, table1):
    for par in (toy_a, toy_b, table1):
        cond = par.modulus_cond
        assert cond == 4 * par.n * par.p
        for q in par.primes + par.p_special:
            assert q % cond == 1
            assert q < (1 << params.PRIME_BIT)
            assert rns.is_prime(q)


def test_gamma_is_generator(toy_a, toy_b, table1):
    for par in (toy_a, toy_b, table1):
        seen = {pow(par.gamma, k, par.p) for k in range(par.p - 1)}
        assert len(seen) == par.p - 1  # generates all of Z_p^*


def test_primitive_root_257():
    assert params.primitive_root(257) == 3


def test_iota_sign_fixed(toy_a):
    assert toy_a.iota_sign == "+I"  # zeta^n = +i (DEC-1, single source of truth)


def test_level_budget_matches_B3(toy_a, table1):
    # docs/B3: toy_a L+1 = 11 (log2 Q ~ 330); table1 spec target log2 Q ~ 748
    assert len(toy_a.primes) == 11
    assert 320 <= toy_a.Q.bit_length() <= 340
    assert table1.spec_target is True
    assert 740 <= table1.Q.bit_length() <= 760
    assert 860 <= table1.QP.bit_length() <= 880
