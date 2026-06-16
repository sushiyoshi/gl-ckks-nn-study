# B1 — Trace 正規化規約（DEC-3 確定文書）

> 目的：論文 [956] が混在させる 2 つの trace 規約のうち**採用する 1 つを固定**し、`Tr_Z` の n（`Φp` 軸は p）が
> **どの段で入り、どこで吸収されるか**を ct-pt 行列乗算・CtS・EvalMod の各経路について追跡する。
> 典拠：`docs/REFERENCE_NOTES.md`（RN）§2/§3。本書は backend 非依存（P0–P1 で確定）。
> **コードからの参照：`trace_Z` / `matmul_ct_pt` / `cts` の docstring は本書を指す。**

---

## 1. 採用規約（§3 = generalized power-trace）

論文には 2 規約がある：

| | trace 定義 | slot 形（行列積） | 係数形 |
|---|---|---|---|
| §2.2 (Theorem 1) — **未使用** | `Tr_Z := [Z^0]a`（n なし） | `c = (1/n)[A B^H]` | — |
| **§3 (Th.2/3, Lemma 1) — 採用** | **`Tr_Z := n·[Z^0]a`** | **`c = [A B^H]`（1/n なし）** | **`[X^jY^k]c = n·[Â B̂'^T]`** |

**採用：§3 規約。** `Φp` 軸（`Tr_U`）も同様に Lemma 2/3 を literal に採用：

| 軸 | trace（literal 実装） | slot 形 | 係数形 |
|---|---|---|---|
| `X^n − i`（Z, n=2冪） | `Tr_Z(a) = n·[Z^0]a`（Lemma 1） | `[A^(ℓ) B^(ℓ)H]_{jk}`（Th.2） | `n·[Â B̂'^T]_{jk}`（Th.3） |
| `Φp(U)`（U, p 素数） | `Tr_U(a) = p·a_0 − Σ_{j} a_j`（Lemma 2） | `[A^(ℓ) B^(ℓ)H]_{jk}`（Th.4） | `p·[Ĉ] − [Â1(B̂'1)^T]`（Th.5, rank-1 補正） |

> ⚠ §2.2 の `[Z^0]` / `(1/n)` 版は **コードから一切使わない**（RN §3 にも明記）。

---

## 2. n（p）はどこで入り、どこで吸収されるか — 核心命題

**命題（B1-core）**：trace を Lemma 1/2 の**定義どおり**（`X^n−i` は ×n、`Φp` は ×p − Σ）に実装すれば、
**slot 形の行列積は常にクリーンな `A B^H`（1/n なし・余分な p なし）になる。** n（p）の係数は
trace 計算（係数領域）の中に入り、**それ自体が slot をクリーンにする**。**別途 n で割る箇所は存在しない。**

- もし §2.2 の `[Z^0]`（n なし）で実装すると slot が `(1/n)A B^H` になり、どこかで ×n が必要になる。
  → 規約混在の温床。**これを禁じるのが DEC-3。**
- 実装上の単一ルール：**`trace_Z`/`trace_U` は Lemma 1/2 を literal に返すだけ。呼び出し側で n も 1/n も掛けない。**

導出（`X^n−i` の場合）：`a=enc(A;Δ)`（i.e. `a(ζ_j,ζ_k,η_ℓ)=Δ·A^(ℓ)_{jk}`）, `b=enc(B;Δ)` とすると、
`c = Tr_Z(a(X,Z,W)·b̄(Y^{-1},Z^{-1},W^{-1}))` の slot 値は Theorem 2 より
`c(ζ_j,ζ_k,η_ℓ) = [(ΔA^(ℓ))(ΔB^(ℓ))^H]_{jk} = Δ²·[A^(ℓ)B^(ℓ)H]_{jk}`。
よって `c = enc(A B^H; Δ²)`、`decode(c; Δ²) = A B^H`。係数領域では Theorem 3 の `n·[Â B̂'^T]` がこの `Δ²A B^H` を与える。

---

## 3. Δ スケーリングとの相互作用（経路別追跡）

記法：`enc(M;Δ)` は slot 値が `Δ·M` の暗号文/平文。rescale は 1 limb（≈ `Δ ≈ q_i`）を消費し scale を `Δ²→Δ` に戻す。

| 経路 | 演算 | 入力 scale | trace 後 scale | rescale 後 | n/p の所在 | level 消費 |
|---|---|---|---|---|---|---|
| **ct-pt 行列乗算**（Th.6） | `ct(M;Δ) ⊛ pt(Mu;Δ)` | Δ, Δ | `enc(M Mu^H; Δ²)` | `enc(M Mu^H; Δ)` | `Tr_Z` 内 ×n（Lemma 1） | 1 |
| **CtS-X**（Th.7） | `m^mr(;Δ)` を `u_X=enc(U_X^{-1};Δ)` と trace | Δ, Δ | `enc(U_X^{-1}M; Δ²)` | `enc(U_X^{-1}M; Δ)` | `Tr_Z` 内 ×n | 1 |
| **CtS-W**（Th.8, R^aux） | `cts_x(;Δ)` を `u_W=enc(U_W^{-1};Δ)` と `Tr_U` | Δ, Δ | `enc(M U_W^{-1T}; Δ²)` | `enc(…; Δ)` | `Tr_U` 内 (×p − Σ, rank-1) | 1 |
| **EvalMod**（slot-wise） | 多項式（BSGS+double-angle） | Δ | 各乗算で Δ→Δ² | 乗算ごと rescale | **n/p なし**（trace 不在） | §B3 |
| **StC**（CtS の逆） | DFT 方向 `U_X, U_W` | Δ, Δ | Δ² | Δ | trace 内 ×n / ×p | 2 |
| **ModRaise** | q→Q lift | — | **scale 不変**（係数 m+q0I を持ち上げるだけ） | — | なし | 0 |

**結論（B1 の Δ 規約）**：
1. **trace を含む各 ct-pt 行列乗算は scale を `Δ→Δ²` にし、直後に 1 回 rescale して `Δ` に戻す**（CKKS と同一作法）。
2. n（p）は `trace_Z`/`trace_U` の内部のみ。呼び出し側・decode 側に n の補正は**入れない**。
3. ModRaise は scale 中立。EvalMod は trace を含まないので n/p と無関係、scale 管理は標準 CKKS。

---

## 4. 精度上の注意（規約とは別の実務）

- `U_X^{-1}`（および `U_W^{-1}`）の成分は大きさ `~1/n`（resp. `~1/φ(p)`）。`enc(U_X^{-1};Δ)` の値は `~Δ/n`。
  本番 n=64, φ(p)=256 では `Δ` を十分大きく取らないと量子化誤差が出る。→ **`Δ` 下限は B3 の精度予算で決める**（P5 で `log2 ε^-1` を見て調整）。
- これは**正規化（n の所在）とは独立**の論点。n の所在は §2/§3 で確定済み、`Δ` の大きさは精度予算側。

---

## 5. テスト（P0 で固定）

- `oracle.trace_Z` / `oracle.matmul` は **§3 規約**（slot=`A B^H`, 1/n なし）で実装。
- 単体：`Tr_Z(a)=n·[Z^0]a`（Lemma 1）と `Tr_U(a)=p·a_0−Σa_j`（Lemma 2）を toy で SymPy 厳密照合。
- 経路：`decode(matmul_ct_pt(enc(A;Δ),enc(B;Δ)); Δ²) == A B^H`（1/n なし）を toy で数値照合。
- 退行ガード：Codex が誤って 1/n や ×n を呼び出し側に入れた場合、上記 slot 照合がずれて検出される。
