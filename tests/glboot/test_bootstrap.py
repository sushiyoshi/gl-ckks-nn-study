"""P6 (M2a): GL bootstrap structural checkpoint.

Freezes the bootstrap STRUCTURE + the two refresh-core contracts, so P7 (M2b,
RNS+rescale) inherits validated structure and does not debug math + RNS + KS at
once (DEC-2 / DEC-10):
  1. ModRaise reveals m + q0*I (integral I)         -- the lift contract.
  2. EvalMod removes the q0*I term (slots v+q0*I -> v) -- the refresh heart.
Genuine full-precision e2e closure is M2b/P7 (naive single-Q cannot close,
DEC-10); bootstrap() raises NotImplementedError here.
"""
from __future__ import annotations

import numpy as np
import pytest

from glboot import bootstrap, encoding, eval_mod, functional as fn, mod_raise, oracle, rlwe
from glboot.backend import NaiveZiBackend
from glboot.ring import Ring, RingElement

Q0 = 2 ** 16
DELTA = 2 ** 14


@pytest.fixture
def backend(toy_a):
    return NaiveZiBackend(modulus=toy_a.primes[0])


def _cen(arr, q):
    r = np.round(arr.real).astype(np.int64) % q
    r = np.where(r >= (q + 1) // 2, r - q, r)
    im = np.round(arr.imag).astype(np.int64) % q
    im = np.where(im >= (q + 1) // 2, im - q, im)
    return r + 1j * im


def test_bootstrap_modraise_contract(toy_a, backend):
    """Step 1: ModRaise lifts q0 -> Q revealing m + q0*I (I integral)."""
    rng = np.random.default_rng(130)
    sk = rlwe.keygen(toy_a, backend, rng)
    M = rng.uniform(-1, 1, (toy_a.phi_p, toy_a.n, toy_a.n)) + 0j
    m = encoding.encode(M, toy_a, 2 ** 8, backend)
    mr = mod_raise.mod_raise(rlwe.encrypt_at(m, sk, Q0, toy_a, backend, rng), Q0, toy_a, backend)
    raw = (mr.parts[0] + mr.parts[1] * sk.s).to_coeffs()
    I = (raw - m.to_coeffs()) / Q0
    assert np.allclose(I, np.round(I))                    # integral
    assert np.abs(_cen(raw, Q0) - m.to_coeffs()).max() == 0   # centering recovers m


def test_bootstrap_evalmod_removes_q0I(toy_a, backend):
    """Step 3 (refresh heart): slots holding v + q0*I (post-CtS) -> EvalMod
    (mod q0) -> v. Valid in the small-message regime |v| << q0 (sine ~ linear)."""
    rng = np.random.default_rng(131)
    sk = rlwe.keygen(toy_a, backend, rng)
    q0, K = 1.0, 2
    v = rng.uniform(-0.05, 0.05, (toy_a.phi_p, toy_a.n, toy_a.n)) + 0j   # |v| << q0
    I = rng.integers(-K, K + 1, (toy_a.phi_p, toy_a.n, toy_a.n))
    ct = rlwe.encrypt(encoding.encode(v + q0 * I, toy_a, DELTA, backend), sk, toy_a, backend, rng)
    ap = fn.mod_reduction_approximator(q0=q0, K=K, degree=31)
    out = encoding.decode(rlwe.decrypt(
        eval_mod.evaluate_on_slots(ct, ap, sk, toy_a, backend, rng, delta=DELTA), sk), toy_a, DELTA)
    oracle.assert_close(out, v, atol=2e-2, rtol=0)


def test_bootstrap_genuine_closure_deferred_to_p7(toy_a, backend):
    """Genuine full-precision e2e closure is M2b/P7 (DEC-10): naive single-Q
    cannot close (rescale-limb absent)."""
    rng = np.random.default_rng(132)
    sk = rlwe.keygen(toy_a, backend, rng)
    m = encoding.encode(np.zeros((toy_a.phi_p, toy_a.n, toy_a.n), complex), toy_a, 2 ** 8, backend)
    ct = rlwe.encrypt_at(m, sk, Q0, toy_a, backend, rng)
    ap = fn.mod_reduction_approximator(q0=float(Q0), K=2, degree=31)
    with pytest.raises(NotImplementedError):
        bootstrap.bootstrap(ct, Q0, ap, sk, toy_a, backend, rng)
