# DESIGN — GL-bootstrapping プロトタイプ モジュール/インターフェース仕様

> 本書は実装の契約（公開インターフェース）を定義する。Codex 委譲タスクはここのシグネチャをそのまま転記する。
> 言語：Python 3。**コード識別子・docstring は英語**。本文解説は日本語。
> パッケージルート：`src/glboot/`（`desilofhe` を import しない）。
> 数式・記号の典拠は `docs/REFERENCE_NOTES.md`（以下 RN）と論文 [956]/[1935]。

---

## 0. パッケージレイアウト

```
src/glboot/
  params.py        # GLParams, prime selection presets
  rns.py           # RNS limb arithmetic, Barrett, CRT, prime gen
  ring.py          # RingElement (R / R' / R^aux), products, involutions
  ntt.py           # radix-2 NTT, Rader/Bluestein prime-length NTT
  encoding.py      # canonical embedding encode/decode, scaling factor
  rlwe.py          # keygen, encrypt, decrypt, ct split
  leveled_ops.py   # add/sub/Hadamard/rescale
  gl_native_ops.py # trace matmul, transpose, Hermitian, rotation, key switch
  aux_ops.py       # R^aux Tr_U matmul (Th.4/5), R^aux Hermitian
  mod_raise.py     # ModRaise (q -> Q/QP), ||I|| stats
  eval_mod.py      # evaluate_on_slots(ct, approximator); mod-reduction instance
  cts.py           # CoeffToSlot (X-axis Th.7, W-axis Th.8)
  stc.py           # SlotToCoeff (inverse of CtS)
  bootstrap.py     # orchestrator (ModRaise->CtS->EvalMod->StC), Algorithm 1
  functional.py    # Approximator value object, SiLU/SwiGLU/mod-reduction builders
  oracle.py        # cleartext reference (numpy/SymPy ground truth)
tests/glboot/
  ...              # pytest, frozen toy reference vectors (JSON)
```

**データ表現の基本方針（DEC-2：backend パラメタ化）**
- **`RingElement = (ring_spec, backend, backend_data)`**。limb 形状や Z[i] の持ち方は **`RingElement` に焼き込まない**。
  内部表現は `CoeffBackend`（§3）が所有し、上位（GL native / bootstrap）は `RingElement` 演算 + 少数の backend 非依存プリミティブのみを呼ぶ。
- `ring_spec` は環ごとの軸次数：R→`(n, φ(p))`（X,W）, R'→`(n, n, φ(p))`（X,Y,W）, R^aux→`(n, φ(p), φ(p))`（X,W,V）。
- **Z[i] の持ち方は backend ごとに変わる（DEC-1）**：
  - `NaiveZiBackend` / `RnsSchoolbookBackend`：`Z[i]` を `(re,im)` 軸（長さ 2）で**直持ち**、積は `i^2=-1` の畳み込み（schoolbook）。
  - `RnsNttBackend`：per-limb で `i↦±ι` に CRT 分裂、`X^n−i→X^n∓ι`、ι 成分は twist+radix2 NTT。conjugation=2 成分 swap。
- 暗号文は `(b, a)` の 2 タプル（ct-ct/トレース中間は 3–4 タプル）。各成分が `RingElement`。

---

## 1. `params.py`

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class GLParams:
    """Scheme parameters for one GL bootstrapping instance.

    n: power-of-two matrix dimension (X, Y axes).
    p: odd prime power; phi_p = Euler totient(p) (W, V axes).
    gamma: generator of (Z/pZ)^* (root order for eta_l = eta^{gamma^l}).
    x_gen: generator of the X/Y power-index set (=5 for Z^n - i, RN Lemma 1).
    primes: NTT-friendly RNS moduli q_i, each ~<2^30 and q_i ≡ 1 (mod 4*n*p).
    p_special: extra special primes for key switching (modulus P).
    delta_bits: log2 of scaling factor Delta (≈ a working prime).
    h, h_tilde: Hamming weights of secret s and sparse secret s'.
    """
    n: int
    p: int
    gamma: int
    x_gen: int            # = 5
    primes: tuple[int, ...]
    p_special: tuple[int, ...]
    delta_bits: int
    h: int | None         # None = Uniform (Table 1 "Ours")
    h_tilde: int

    @property
    def phi_p(self) -> int: ...
    @property
    def Q(self) -> int: ...          # prod(primes)
    @property
    def QP(self) -> int: ...         # prod(primes + p_special)
    @property
    def num_levels(self) -> int: ... # len(primes) - 1

def toy_a() -> GLParams: ...   # n=4, p=5, phi=4 (=n), gamma=2
def toy_b() -> GLParams: ...   # n=4, p=7, phi=6 (>n), gamma=3
def table1_ours() -> GLParams: ...  # n=64, p=257, phi=256
```

---

## 2. `rns.py`

```python
import numpy as np

def gen_ntt_primes(num: int, bit: int, modulus_cond: int,
                   exclude: tuple[int, ...] = ()) -> list[int]:
    """Generate `num` distinct primes < 2**bit with q ≡ 1 (mod modulus_cond).

    modulus_cond = 4*n*p so that Z_q contains primitive (4n)-th and p-th roots
    of unity (RN Lemma 5 / NTT root structure). Used for the modulus chain.
    """

def barrett_setup(q: int) -> tuple[int, int]: ...
def barrett_reduce(x: np.ndarray, q: int, mu: tuple[int, int]) -> np.ndarray:
    """Vectorized Barrett reduction of int64 array x into [0, q)."""

def mul_mod(a: np.ndarray, b: np.ndarray, q: int, mu) -> np.ndarray:
    """Elementwise (a*b) mod q with overflow-safe int64 (requires q < 2**30)."""

def crt_reconstruct(limbs: np.ndarray, primes: tuple[int, ...]) -> np.ndarray:
    """CRT-combine per-limb residues into centered representative (object int)."""

def crt_decompose(values, primes: tuple[int, ...]) -> np.ndarray:
    """Split integer values into per-limb int64 residues, shape (len(primes),*)."""

def base_extend(limbs: np.ndarray, from_primes, to_primes) -> np.ndarray:
    """RNS base extension (for rescale / key switch / ModRaise)."""
```

**契約**：`crt_reconstruct ∘ crt_decompose = id`（中心化代表）。`mul_mod` は `q<2^30` 前提で `int64` 内で完結。

---

## 3. `backend.py`（`CoeffBackend`, DEC-2）+ `ring.py`（`RingElement`）

### 3.1 `CoeffBackend` 抽象（薄い IF）
```python
from typing import Protocol

class CoeffBackend(Protocol):
    """Pluggable coefficient backend. Implementations must agree on the SAME
    ring semantics (X^n - i, Y^n - i, Phi_p(W/V), i^2 = -1) and the SAME
    centered-representative convention; only the internal storage/algorithm
    differs. Keep this interface THIN."""
    def from_coeffs(self, coeffs, ring_spec): ...      # build backend data
    def to_coeffs(self, data, ring_spec): ...          # centered representative
    def add(self, x, y): ...
    def sub(self, x, y): ...
    def mul(self, x, y, ring_spec): ...                # ring-reduced product
    def automorphism(self, x, mapping, ring_spec): ... # var subst incl. inversion
    def conjugate(self, x): ...                        # i -> -i on Z[i]
    def centered_rep(self, x): ...                     # for ModRaise / ct split
    # NTT-form toggle is backend-private; not exposed here.
```

実装 3 種（staircase, DEC-2）。**3 backend は同一の `to_coeffs`（中心化代表）・同一の環意味論を返す。**
- `NaiveZiBackend` … 単一 q（or 厳密 Z[i]）schoolbook。P1–P6。`i` は `(re,im)` 直持ち。
- `RnsSchoolbookBackend` … 多 q・schoolbook（NTT なし）。P7 で差し替え。
- `RnsNttBackend` … radix-2 i-twist + Rader/Bluestein, DEC-1 (b) の 2 成分 NTT。P8 で差し替え。

**cross-backend 契約**：同じ入力に対し `to_coeffs` 出力が backend 間で一致（差し替え正しさの単一基準）。

### 3.2 `ring.py`（backend に委譲）
```python
from enum import Enum

class Ring(Enum):
    R = "R"        # Z[i][X,W]/<X^n-i, Phi_p(W)>
    Rp = "Rp"      # R' : + Y axis, <Y^n - i>
    Raux = "Raux"  # + V axis, <Phi_p(V)>

class RingElement:
    """Multivariate polynomial over Z[i], reduced by the ring's defining
    relations. Storage is delegated to a CoeffBackend (DEC-2).

    ring_spec: per-ring axis dims; backend: CoeffBackend; backend_data: opaque.
    The same RingElement code runs on any backend; only backend_data differs.
    """
    def __add__(self, other): ...     # -> backend.add
    def __mul__(self, other):
        """Ring-reduced product (X^n-i, Y^n-i, Phi_p, i^2=-1) -> backend.mul.
        naive: schoolbook; ntt: per-limb i-split + radix2/Rader."""
    def conjugate(self) -> "RingElement":        # -> backend.conjugate (i -> -i)
    def substitute(self, mapping: dict) -> "RingElement":
        """Variable substitution, e.g. {'X':'Y','Y':'X'} (transpose) or
        inversion X -> X^{-1}. Induced R-algebra hom (RN §0) -> backend.automorphism."""

def involution_bar(a: RingElement, vars: tuple[str, ...]) -> RingElement:
    """v_bar(...) = conj(a) with listed vars inverted, e.g.
    ct-pt: vars=('Y','Z','W') -> conj(a)(Y^-1,Z^-1,W^-1)  (RN §3 / Th.6).
    R^aux: vars=('X','V','U').  Single source of truth for sign/axis (RN §10)."""

def trace_Z(a: RingElement, axis: str) -> RingElement:
    """Power-trace over the named contraction axis. ADOPTED normalization
    (DEC-3, §3 convention, B1): Tr_Z = n*[Z^0] for X^n-i (RN Lemma 1);
    Tr_U = p*a_0 - sum a_j for Phi_p (RN Lemma 2/3). Computed via the
    matrix-mult / coefficient form (Th.3/Th.5/Cor.2) so the SLOT result is the
    clean product A B^H (no 1/n). DO NOT use the §2.2 [Z^0]/(1/n) convention."""
```

**契約**：`__mul__` は定義関係を尊重。`trace_Z` は Cor.1 により mod q（各 limb）で計算可、**DEC-3 正規化を厳守**（B1）。

---

## 4. `ntt.py`

```python
def ntt_radix2(coeffs: np.ndarray, q: int, root: int, inverse: bool=False) -> np.ndarray:
    """Length-2^k NTT over Z_q (X, Y axes). root = primitive 2^k-th root mod q."""

def ntt_prime(coeffs: np.ndarray, q: int, root: int, p: int,
              inverse: bool=False, method: str="rader") -> np.ndarray:
    """Length-p / length-phi(p) NTT for the W, V axes.
    method='rader' (preferred when p-1 is 2-power, e.g. p=257) or 'bluestein'.
    Must match naive DFT exactly (Phase 1 acceptance)."""

def negacyclic_with_i(coeffs, q, root) -> np.ndarray:
    """Transform respecting X^n - i (not X^n +/-1): n-th roots are 4n-th roots
    of unity, points zeta_j = zeta^{5^j} (RN §1)."""
```

---

## 5. `encoding.py`

```python
def decode(m: RingElement, delta: float) -> np.ndarray:
    """tau(m)/Delta : R' -> complex array shape (phi_p, n, n) = (M^(l))_l.
    m(zeta_j, zeta_k, eta_l) = M^(l)_{j,k}  (RN §1)."""

def encode(matrices: np.ndarray, params: GLParams, delta: float,
           ring: Ring = Ring.Rp) -> RingElement:
    """round(Delta * tau^{-1}(matrices)) into RNS limbs. Inverse multi-DFT."""

def encode_dft_matrix(kind: str, params: GLParams) -> RingElement:
    """Encode U_X^{-1}, U_W^{-1} (for CtS) or U_X, U_W (for StC) as plaintexts.
    kind in {'uX_inv','uW_inv','uX','uW'} (RN §5)."""
```

**契約**：`encode∘decode = id`（丸め誤差内, Phase 0/2）。点順序 `zeta_j=zeta^{5^j}`, `eta_l=eta^{gamma^l}` を厳守。

---

## 6. `rlwe.py`

```python
@dataclass
class SecretKey:
    s: RingElement          # in R (constant in Y)
    sparse: RingElement | None  # s' for encapsulation (Hamming weight h_tilde)

@dataclass
class Ciphertext:
    parts: tuple[RingElement, ...]   # (b, a) ; len 3/4 for ct-ct / trace temps
    level: int
    key_type: str   # 's' | 's*' | '(s,s2)' | '(s,s*,ss*)'

def keygen(params: GLParams, rng) -> SecretKey: ...
def encrypt(m: RingElement, sk: SecretKey, params, rng) -> Ciphertext:
    """(b,a) with b + a*s = m + e (mod q)  (RN §3)."""
def decrypt(ct: Ciphertext, sk: SecretKey) -> RingElement:
    """Apply the appropriate key form (s, s*, ss*) per ct.key_type."""
def split_Y(ct: Ciphertext) -> list[Ciphertext]:
    """ct over R'_q -> n independent ct_j=([Y^j]b,[Y^j]a) over R_q (RN §3,§5)."""
def pack_Y(cts: list[Ciphertext]) -> Ciphertext:   # inverse of split_Y
def pack_V(cts: list[Ciphertext]) -> Ciphertext:   # pack into R^aux via V (Th.8 Step1)
```

---

## 7. `leveled_ops.py`

```python
def add(c0: Ciphertext, c1: Ciphertext) -> Ciphertext: ...
def sub(c0, c1) -> Ciphertext: ...
def hadamard(c0, c1, relin_key) -> Ciphertext:
    """ct(m*mu) = (b*beta, a*beta+b*alpha, a*alpha) then relinearize (RN §3)."""
def rescale(ct: Ciphertext) -> Ciphertext:
    """Drop the last limb q_L and base-correct remaining limbs; level -= 1."""
```

---

## 8. `gl_native_ops.py` （Algorithm 2 / Theorem 1,2,3,6,9）

```python
def matmul_ct_pt(ct: Ciphertext, pt: RingElement, params) -> Ciphertext:
    """ct(m ⊛ mu): u ⊛ v = Tr_Z(u(X,Z,W)*v_bar(Y^-1,Z^-1,W^-1)) (RN §3, Th.6).
    Native right-multiplication along Y. decrypt ≈ M @ Mu^H (Th.1)."""

def matmul_ct_ct(ctA: Ciphertext, ctB: Ciphertext, ks_keys) -> Ciphertext:
    """4-component trace; key (s, s*, s*s*) then key switch (Th.9, RN §3)."""

def transpose(ct: Ciphertext, ks_big) -> Ciphertext:
    """(X,Y)->(Y,X); key s(Y,W); Switch_big (RN §3,§10)."""
def hermitian(ct: Ciphertext, ks_big, ring: Ring = Ring.Rp) -> Ciphertext:
    """R':  (i,X,Y,W)->(-i,Y^-1,X^-1,W^-1).
    R^aux: (i,X,W,V)->(-i,X^-1,V^-1,W^-1) (RN §10)."""
def rotate(ct: Ciphertext, axis: str, delta: int, ks_small) -> Ciphertext:
    """axis 'X':X->X^{5^d} (rows), 'Y':cols, 'W':W->W^{gamma^d} (batch) (RN §3)."""

def conjugate(ct: Ciphertext, ks_conj) -> Ciphertext:
    """Homomorphic complex conjugation. Required by EvalMod to extract the
    imaginary part / pre-scale of the scaled-sine path (RN §5.3, DEC-7).
    ⚠ DEC-9 (P3 ruling): BARE i->-i is NOT a ring automorphism of Z[i][X]/<X^n-i>
    (phi(X^n-i)=X^n+i!=0), so no fixed key decrypts it -- the speculative P3
    coeff-level test was unsound. The well-defined conjugation pairs i->-i with an
    inversion (f_bar(X^-1,Y^-1,W^-1), the involution *), which preserves the ideal
    (X^-n+i=0). DEFINED + verified in P5 against EvalMod's requirement, NOT P3.
    RingElement.conjugate stays a building block (used inside hermitian, where the
    accompanying inversion compensates the sign)."""

# --- key switching primitives ---
def rlwe_prime(sprime: RingElement, sk, params, ring) -> list[Ciphertext]:
    """RLWE'_s(s') = (ct(g_0 s'),...,ct(g_{dg-1} s')) ; modulus qP (RN §3)."""
def outer_product(a: RingElement, rlwe_p: list[Ciphertext]) -> Ciphertext:
    """a ⊙ RLWE'(s') = <h(a), RLWE'(s')> = ct(a s')  (digit/RNS decomposition)."""
def switch_small(ct, ksk) -> Ciphertext:   # source key in R
def switch_big(ct, ksk) -> Ciphertext:     # source key in R'
```

---

## 9. `aux_ops.py` （Theorem 4/5, Corollary 3）

```python
def matmul_aux(a: RingElement, b: RingElement, params) -> RingElement:
    """Tr_U matrix mult over R^aux. Th.5 coefficient form:
    [W^j V^k]c = p*[C_hat]_{jk} - [A_hat 1 (B_hat' 1)^T]_{jk}
    = one phi(p)^3 matmul + a rank-1 outer product (RN §4)."""

def matmul_aux_ntt(a_ntt, b_ntt) -> np.ndarray:
    """NTT form: C~^(l) = A~^(l) B~^(l)H  (Cor.3, same as Z^n-i case)."""
```

**契約**：Cor.3 の `C̃=Ã·B̃^H` が NTT 形で一致（Phase 4 受け入れ）。rank-1 補正で `O(φ(p)^3)` を維持。

---

## 10. `mod_raise.py`

```python
def mod_raise(ct: Ciphertext, to_special: bool = False) -> Ciphertext:
    """Lift modulus q -> Q (or QP if to_special). Use centered representatives
    in [-q/2,q/2); over R_Q: b + a*s = m + e + q*I ≈ m + q*I (RN §5.1).
    RNS: reconstruct base-ring centered rep, embed into full chain."""

def i_norm_stats(ct_before, ct_after, sk) -> dict:
    """Measure ||I||_inf; assert ≲ 1.81*sqrt(h_tilde) under sparse secret."""
```

---

## 11. `eval_mod.py` + `functional.py` （functional hook の中核）

```python
# functional.py
from dataclasses import dataclass

@dataclass(frozen=True)
class Approximator:
    """Injected continuous-value function evaluator for EvalMod generalization.

    func_name: 'mod_reduction' | 'silu' | 'swiglu' | ...
    basis: 'chebyshev' | 'minimax'
    degree: int
    interval: tuple[float, float]      # input range the approx is valid on
    coeffs: tuple[float, ...]          # in the chosen basis
    double_angle_steps: int            # cos doubling stages (scaled-sine path)
    depth_budget: int                  # multiplicative depth (level mgmt)
    """
    func_name: str
    basis: str
    degree: int
    interval: tuple[float, float]
    coeffs: tuple[float, ...]
    double_angle_steps: int
    depth_budget: int

def mod_reduction_approximator(q0: float, degree: int = 49,
                               double_angle_steps: int = 0) -> Approximator:
    """scaled sine (q0/2pi) sin(2pi x/q0) as a DIRECT minimax approx (DEC-7):
    basis='minimax', degree=49, NO arcsine composition. A pre-scale stage
    (x -> x/q0 into the approx interval) is part of the EvalMod pipeline,
    captured by `interval` + a leading scale. double_angle_steps optional."""
def silu_approximator(interval, degree) -> Approximator: ...
def swiglu_approximator(interval, degree) -> Approximator: ...

# eval_mod.py
def evaluate_on_slots(ct: Ciphertext, approx: Approximator,
                      relin_key, ks_conj, params) -> Ciphertext:
    """Homomorphically evaluate `approx` on the slots of ct.
    Pre-scale (+ conjugate for imaginary part, C2) -> BSGS poly eval
    (+ double-angle); uses Switch_small (base ring R). The CKKS-style modular
    reduction is ONE instance (approx.func_name='mod_reduction'). n independent
    ciphertexts evaluate in parallel (RN §5.3, §8). IF fixed in P5 (DEC-7/8)."""
```

**設計意図（DEC-7/8）**：mod 縮約と SiLU/SwiGLU を**同一 API**で扱う。`Approximator` 注入 IF は **P5 で確定**（P9 に後回ししない）。`bootstrap` は `approx.depth_budget`/`interval` を level 管理に使う。inside-out modular reduction は将来 `func_name`/strategy を増やして差し込む。

**EvalMod 精度の第一 oracle = numpy cleartext 評価**（scaled-sine / minimax を平文評価し `decrypt` と突合）。**desilofhe 突合は真に optional（C3, skipif）**。

---

## 12. `cts.py` / `stc.py`

```python
# cts.py
def cts_x_axis(cts_mr: list[Ciphertext], uX_inv: RingElement,
               ks_keys, params) -> list[Ciphertext]:
    """X-axis inverse DFT (Th.7): pack along Y -> Hermitian transpose+switch ->
    Tr_Z(ct(X,Z,W)*uX_bar(Y^-1,Z^-1)) -> transpose back.
    Each Y^j coeff = U_X^{-1} @ M^{mr(j)} (RN §5.2 / Phase 5)."""

def cts_w_axis(cts_x: list[Ciphertext], uW_inv: RingElement,
               ks_keys, params) -> list[Ciphertext]:
    """W-axis inverse DFT (Th.8): pack into R^aux via V -> Hermitian transpose ->
    Tr_U(ct(X,W,U)*uW_bar(V^-1,U^-1)) -> reverse Hermitian transpose.
    Handles phi(p) ==/>/< n (pad with (0,0) / split into ceil(n/phi(p))).
    Each V^j coeff = U_X^{-1} @ M^{mr(j)} @ U_W^{-1T} (RN §5.2 / Phase 6)."""

def coeff_to_slot(ct: Ciphertext, encs, ks_keys, params) -> list[Ciphertext]:
    """Full CtS = cts_w_axis ∘ cts_x_axis ∘ split_Y."""

# stc.py
def slot_to_coeff(cts: list[Ciphertext], encs, ks_keys, params) -> Ciphertext:
    """Inverse of CtS: DFT W-axis then X-axis; U_X @ M^{mod} @ U_W^T (RN §5.4)."""
```

---

## 13. `bootstrap.py`

```python
@dataclass
class BootstrapKeys:
    ksk_s_to_sprime: list[Ciphertext]      # R'^{2dg}
    ksk_sprime_star_to_s: list[Ciphertext] # R'^{2dg}
    ksk_aux_star_to_s: list[Ciphertext]    # (R^aux)^{2dg}
    uX_inv: RingElement; uW_inv: RingElement
    uX: RingElement; uW: RingElement

def bootstrap(ct: Ciphertext, keys: BootstrapKeys, params,
              approx: Approximator | None = None,
              optimized: bool = False) -> Ciphertext:
    """Reference bootstrap: ModRaise -> CtS -> EvalMod -> StC (RN §5).
    approx=None => mod_reduction_approximator (standard refresh).
    approx=<silu/swiglu> => functional bootstrap (Phase 9).
    optimized=True => Algorithm 1 (4->3 KS, lazy KS, ModRaise->QP, sparse
    encapsulation) — must be function-equivalent to the reference (Phase 8)."""

def bootstrap_cost_breakdown(...) -> dict:
    """Per-step amortized time / level / KS-count (Table 2/3 analogue)."""
```

---

## 14. `oracle.py` （cleartext 参照, 全テストの ground truth）

```python
def oracle_encode(matrices: np.ndarray, params) -> np.ndarray:
    """Reference inverse multi-DFT to R' coefficients (numpy/SymPy)."""
def oracle_decode(coeffs: np.ndarray, params) -> np.ndarray: ...
def oracle_trace_Z(coeffs, axis, params) -> np.ndarray:
    """Reference power-trace (RN Lemma 1/2/3)."""
def oracle_matmul(A, B) -> np.ndarray:        # batched A @ B^H (Th.1)
def oracle_mod_raise(m, q, Q) -> tuple[np.ndarray, np.ndarray]:  # returns m+qI, I
def oracle_cts(M_mr, params) -> np.ndarray:   # U_X^{-1} M U_W^{-1T}
def oracle_bootstrap(m, params, approx=None) -> np.ndarray:
    """End-to-end cleartext expectation for any homomorphic bootstrap test."""

def assert_close(homomorphic_decoded, oracle_value, atol, rtol) -> None: ...
def algebraic_identity_checks() -> None:
    """SymPy symbolic asserts (toy): Th.6, Th.7/8, Cor.1/2/3,
    Tr_Z(f(Z^-1))=Tr_Z(f(Z)) (RN §2, §5)."""
```

---

## 15. テストハーネス（`tests/glboot/`）

- `conftest.py`：`toy_a()/toy_b()/table1_ours()` fixture, 共通 rng seed。
- 各 Phase に対応する test モジュール。**全ホモmorphic演算テストは `decrypt → oracle.assert_close`**。
- **凍結テストベクタ**：toy 期待値（encode/trace/各演算）を `tests/glboot/vectors/*.json` に保存。Codex タスク完了条件＝該当 vector test が緑。
- `test_algebra_identities.py`：SymPy 恒等式（軸/involution/符号の単一真実源 = RN §10）。
  - **V1 ゲート（P0, DEC-5）**：i↦−i 込み Hermitian で `Tr_Z(f(Z⁻¹))=Tr_Z(f(Z))`。緑が後続の前提。
- `test_noise_regression.py`：`‖m+e‖∞ < q/2` 監視, `log2 ε^-1` 記録。
- **`test_cross_backend.py`（DEC-2 staircase）**：同一入力に対し 3 backend の `to_coeffs` 一致、
  および P1–P6 のホモmorphicテストを **backend パラメタ化**して P7/P8 差し替え後も緑であることを保証（差し替え正しさの単一基準）。
- desilofhe 突合テストは `@pytest.mark.skipif(not has_desilofhe)`（C3, optional）。

---

## 16. 命名・規約

- 暗号文中間変数は論文表記に対応：`ct_ext_y`, `ct_tr_x`, `ct_cts_tr_x`, `ct_ext_v`, `ct_tr_w` 等（RN §5）。
- 軸/involution/点順序は **RN §10 早見表が単一の真実源**。コード内に独自の符号規約を作らない。
- すべての公開関数に **論文参照（Theorem/Lemma 番号 + RN 節）を docstring に明記**。
- RNS 不変条件（`q_i<2^30`, `q_i≡1 mod 4np`, 積直後 reduce）は `rns.py` の assert と test で常時検証。
