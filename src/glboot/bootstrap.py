"""GL bootstrap orchestrator (RN §5): ModRaise -> CtS -> EvalMod -> StC.

M2 is split (DEC-10):
  M2a = P6 (here): freeze the bootstrap STRUCTURE + the two refresh-core contracts
        (ModRaise reveals m + q0*I; EvalMod removes the q0*I term) as decrypt
        checkpoints, so P7 inherits validated structure.
  M2b = P7: genuine end-to-end closure once RNS rescale absorbs the CtS/StC scale
        growth and keeps the EvalMod argument in range.

WHY NAIVE CANNOT CLOSE (DEC-10, confirmed by an adversarial grid search --
q0 in {64..16384}, Delta in {2..256}, K in {2..64}: 0/197 in-range candidates
reach recover_err < 0.25): the composite of (a) the q0*I range after ModRaise,
(b) CtS/StC DFT-plaintext rounding, and (c) NOT being able to drop a rescale limb
at a single modulus Q. The CtS coefficients-in-slots (~q0*I, ||I|| ~ a few for a
dense ternary secret) overshoot the EvalMod approximation interval, and raising
Delta to cut rounding pushes the message coeffs past q0/2 (breaks the q0-level
input). Only RNS rescale (P7) keeps every step near scale Delta and closes it.

The per-step contracts are also frozen in test_{mod_raise,cts_full,stc,eval_mod}.py.
"""
from __future__ import annotations

from .functional import Approximator
from .params import GLParams
from .rlwe import Ciphertext


def bootstrap(ct: Ciphertext, q0: int, approx: Approximator, sk, par: GLParams,
              backend, rng) -> Ciphertext:
    """Reference GL bootstrap ModRaise->CtS->EvalMod->StC. Genuine full-precision
    closure is M2b/P7 (naive single-Q cannot close, DEC-10). The structural and
    refresh-core contracts are frozen in test_bootstrap.py."""
    raise NotImplementedError(
        "genuine GL bootstrap closure is M2b/P7 (DEC-10): naive single-Q cannot "
        "close; RNS rescale (P7) is required to keep the EvalMod argument in range")
