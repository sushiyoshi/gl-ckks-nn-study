"""P0 V1 GATE (numpy-free) -- go/no-go on frozen ground truth.

DEC-5: the Hermitian involution (i->-i WITH Z->Z^{-1}) gives
Tr_Z(H(f)) = conj(Tr_Z(f)); the bare inversion (no conj) is the trap and equals
Tr_Z(f) (unconjugated), invisible to real-only data. These assertions on the
frozen vectors are the gate that must be green before homomorphic code starts.
"""
from __future__ import annotations


def _c(pair):
    return complex(pair[0], pair[1])


def test_meta_conventions(vec_toy_a):
    m = vec_toy_a["meta"]
    assert m["n"] == 4 and m["p"] == 5 and m["phi"] == 4
    assert m["x_gen"] == 5 and m["gamma"] == 2
    assert m["x_exps"] == [1, 5, 9, 13]
    assert m["w_exps"] == [1, 2, 4, 3]
    assert m["primitive_root_257"] == 3
    assert m["iota_sign"].startswith("+I")


def test_v1_hermitian_gate(vec_toy_a):
    """GATE: Tr_Z(H_full(f)) == conj(Tr_Z(f)) for complex f."""
    samples = vec_toy_a["v1_hermitian"]
    assert len(samples) >= 4
    for s in samples:
        assert abs(_c(s["traceZ_Hfull"]) - _c(s["conj_traceZ"])) < 1e-6


def test_v1_lemma1_equals_rootsum(vec_toy_a):
    for s in vec_toy_a["v1_hermitian"]:
        assert abs(_c(s["traceZ"]) - _c(s["traceZ_rootsum"])) < 1e-6


def test_v1_bare_inversion_is_the_trap(vec_toy_a):
    """The trap: bare Z->Z^{-1} gives unconjugated trace, and DIFFERS from the
    correct Hermitian whenever Im(Tr_Z) != 0. At least one sample must expose it."""
    exposed = False
    for s in vec_toy_a["v1_hermitian"]:
        assert abs(_c(s["traceZ_Bbare"]) - _c(s["traceZ"])) < 1e-6  # bare == unconj
        if abs(_c(s["traceZ_Bbare"]) - _c(s["conj_traceZ"])) > 1e-6:
            exposed = True
    assert exposed, "no complex sample distinguishes bare-inversion trap (need Im!=0)"


def test_theorem2_no_one_over_n(vec_toy_a):
    """DEC-3/B1: slot matmul == A·B^H with NO 1/n factor."""
    th2 = vec_toy_a["theorem2_matmul"]
    assert abs(_c(th2["trace"]) - _c(th2["expected_ABh"])) < 1e-6


def test_lemma2_trace_w(vec_toy_a):
    l2 = vec_toy_a["lemma2_traceW"]
    assert abs(_c(l2["traceW_formula"]) - _c(l2["traceW_rootsum"])) < 1e-6
