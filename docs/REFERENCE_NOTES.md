# REFERENCE_NOTES — GL-bootstrapping 実装のための一次資料要約

> 目的：実装に必要な定義・定理・数式・パラメータを、論文の参照箇所つきで一箇所に集約する。
> 本文は日本語、識別子・記号は英語/論文表記。**論文の符号・involution・軸を勝手に簡略化しない**ためのリファレンス。
> 一次ソース：`paper/2026-956.pdf`（本命, 以下 [956]）, `paper/2025-1935.pdf`（原 GL [27], 以下 [1935]）。
> 実装スタックは確定済み：**Python 3 + numpy(数値) + SymPy(記号検証)、CPU 単一マシン、最初から RNS**（`PLAN.md` §1 参照）。

---

## 0. 記号と前提（[956] §2.1, §2.2 / pp.6-8）

- Gaussian 整数 `Z[i] = {a+bi}` ≅ `Z[I]/<I^2+1>`。`ā` は複素共役。
- `q ∈ Z_{>0}`, `Z_q := Z/qZ`。`[[a]]` は中心化代表（`(a+qZ) ∩ [-q/2, q/2)`）。
- `n` は **2 の冪**、`p` は **奇素数冪**。`γ` は巡回群 `Z_p^*` の生成元（簡単のため `Z_p^*` が巡回と仮定）。
- 係数抽出：`[Z^i]h` は多項式 `h` の `Z^i` 係数。
- 多変数置換：`f(U,V,...)` は `f(X,Y,...)` に `(X,Y,...) ↦ (U,V,...)` を施した像（誘導される R-代数準同型）。

### 環（[956] §1.2 p.3, §2.1 p.6, §3.3 p.17）
- **R'**（平文空間, GL 本体）：`R' = Z[i][X,Y,W] / <X^n − i, Y^n − i, Φp(W)>`。
  - `Φp` は p 次円分多項式。`X`=行, `Y`=列, `W`=バッチ次元。
- **R**（鍵が住む環）：`R = Z[i][X,W] / <X^n − i, Φp(W)>`。`s ∈ R`（Y に依存しない）。
- **R^aux**（非 2 冪行列演算/W 軸 DFT 用補助環）：`R^aux = Z[i][X,W,V] / <X^n − i, Φp(W), Φp(V)>`。
  - `V` は `W` 次元に対し `Y` が `X` 次元に対して果たす役割を担う補助変数。
- 下付き `q`：`R_q = R/qR` など。**mod q は係数ごと**。
- セキュリティは `Z[X]/<Φ_{4np}(X)>` 上の RLWE 仮定（[956] p.8, [38,27]）。

---

## 1. Slots と canonical embedding（decode/encode）（[956] §1.2 p.3, §2.2 p.7）

- 平文 `m ∈ R'` は `φ(p)` 枚の `n×n` 複素行列 `(M^(0),...,M^(φ(p)−1))` を符号化：
  ```
  m(ζ_j, ζ_k, η_ℓ) = M^(ℓ)_{j,k},   j,k ∈ [0,n),  ℓ ∈ [0,φ(p))
  ```
- ルートの並び（**点順序が重要**）：
  - `ζ` は原始 **4n 乗根**、`ζ_j := ζ^{5^j}`（5 は power index set の生成元）。
  - `η` は原始 **p 乗根**、`η_ℓ := η^{γ^ℓ}`（γ は `Z_p^*` の生成元）。
- decode `τ : R' → C^{n×n×φ(p)}`（canonical embedding, 多次元 DFT の変種; 環準同型）。
- encode は `τ^{-1}` の後に R'_q へ丸め：精度のため scaling factor Δ を使う（[956] Remark 1, p.7）。
  ```
  encode((M^(ℓ))_ℓ; Δ) := round( Δ · τ^{-1}((M^(ℓ))_ℓ) ) ∈ R'_q
  decode(m; Δ) := (1/Δ) · τ(m)
  ```
- **Remark 1**: encode/decode は inverse-DFT / DFT に対応。FFT で高速化可能。

### Z[i] の表現（DEC-1 = (b) 採用, **NTT backend のみ**）
- 各 limb で `i ↦ ι = √−1 mod q_i`。`q_i ≡ 1 (mod 4np) ⟹ q_i ≡ 1 (mod 4)` ゆえ ι が存在し、
  `Z_{q_i}[i]/<i^2+1> ≅ Z_{q_i} × Z_{q_i}`（`i ↦ ±ι`）に CRT 分裂。`X^n − i` も `X^n ∓ ι` に分裂し標準 NTT に帰着。
- **`i=ι` 成分**：長さ n 変換 = **係数 twist `a_t ↦ a_t·ζ₀^t` + 原始 n 乗根 `ζ₀⁴` の radix-2 NTT**（`X^n−i` 専用 NTT を別実装しない）。点順序 `ζ_j=ζ^{5^j}` は出力の置換（`5≡1 mod 4` ゆえ ι 成分に乗る）。
- **`i=−ι` 成分**：ι 成分の複素共役（`j≡3 mod 4` の点）。実データ/Hermitian では冗長。**conjugation `i↦−i` = 2 成分の swap**（自明操作）。
- **ι の符号**（2 つの根のどちらを正とするか）を `params` で固定し全モジュールで一貫させ、`oracle` の点順序と突合するテストを 1 本入れる。
- **適用範囲は NTT backend（P8）のみ**。naive/schoolbook backend は Z[i] を `(re,im)` で直持ち。W,V（Φp）軸はこの議論と直交し Rader/Bluestein のまま。

---

## 2. Trace（代数的トレース）（[956] §3.1, pp.12-14 / 証明 Appendix B pp.35-38）

- **Def 1 (Trace via automorphisms)** : R-代数 S, 有限部分群 `G ⊂ Aut_R(S)` に対し
  `Tr^G_{S/R}(x) := Σ_{σ∈G} σ(x)`。値は固定部分代数 `S^G` に入る。
- **Def 2 (Power-trace)** : `S = R[Z]/<f(Z)>`, power 自己同型群 `G_pow = {σ : σ(Z)=Z^k}`。
  `Tr_Z(a) := Σ_{σ∈G_pow} σ(a) = Σ_{k∈I_pow} a(Z^k)`。
- **Lemma 1** (`Z^n − i`, n=2冪) : `G_pow ≅ I_pow = {k∈Z*_{4n} : k≡1 mod 4}`。
  **`Tr_Z(a) = n · [Z^0]a`**（定数項の n 倍）。`n∈R^*` なので非零定数で消えない。
- **Lemma 2** (`Φp(Z)`, p 素数) : `G_pow ≅ Z_p^*`。`Tr_Z(a) = p·a_0 − Σ_{j=0}^{φ(p)−1} a_j`（`a = Σ a_j Z^j`）。
- **Lemma 3** (`Φ_{p^k}(Z)`, 素数冪) : `Tr_Z(a) = p^k·a_0 − p^{k−1} Σ_{t=0}^{p−2} a_{t p^{k−1}}`。
- **Lemma 4** (Trace は準同型と可換) : `ψ_S(Tr_Z(a)) = Tr_Z(ψ_S(a))`。
- **Lemma 5** (Trace = 根上の和) : `f` が `R` 上で相異なる根 `Ω={ζ^k}` に分解するとき `Tr_Z(a) = Σ_{ω∈Ω} a(ω)`。
- ⚠ **DEC-5 の根拠（CtS Step 3 の要）**：`I_pow = {k≡1 mod 4} ⊂ Z*_{4n}` は **`k↦−k` で閉じない**（`−k≡3 mod 4`）。
  ゆえに**素の `Z↦Z^{-1}` は power automorphism ではなく**、`Tr_Z(f(Z^{-1}))=Tr_Z(f(Z))` は **Hermitian の `i↦−i` が効いて初めて成立**する。
  bare 反転で実装すると CtS Step 3（transpose back）が破綻する。→ V1 ゲート（P0）は **i↦−i 込み**でアサートする。
- **Corollary 1** (Trace は mod q と可換) : `[Tr_Z(a)]_q = Tr_Z([a]_q)`、かつ `‖Tr_Z(a)‖∞ < q/2` なら復元可能。
  → **暗号文（R_q 上）で trace を計算してよい根拠。RNS の各 limb で独立に trace を取れる。**
- **Corollary 2** (NTT 形式でも行列乗算で trace) : NTT 行列 `Ã, B̃, C̃` で `C̃^(ℓ) = Ã^(ℓ) B̃^(ℓ)H`。
  → **NTT 形式/非 NTT 形式どちらでも trace の計算コストは同じ**（(I)NTT 変換を避けられる）。

### Trace = 行列乗算（[956] Theorem 3, p.16）
- involution `b*(X,Y,W) := b̄(X^−1, Y^−1, W^−1)`。
- 係数行列 `[Â]_{jℓ} = [X^j Y^ℓ]a`, `[B̂']_{kℓ} = [X^k Y^{−ℓ}]b*`。
- `c(X,Y,W) = Tr_Z(a(X,Z,W)·b*(Y,Z,W))` に対し **`[X^j Y^k]c = n·[Â B̂'^T]_{jk}`**。

---

## 3. GL leveled スキーム本体（[956] §2.2 / [1935] 一次ソース）

### 行列乗算 (Theorem 1/2, pp.7,15) — **採用規約 = §3（DEC-3）**
- `c = Tr_Z( a(X,Z,W) · b̄(Y^−1, Z^−1, W^−1) )`、`a(ζ_j,ζ_k,η_ℓ)=A^(ℓ)_{jk}` etc.
- **採用（Theorem 2, §3, power-trace `Tr_Z=n·[Z^0]`）：`c(ζ_j,ζ_k,η_ℓ) = [A^(ℓ) B^(ℓ)H]_{jk}`（1/n なし）**。
- 係数形（Theorem 3）：**`[X^j Y^k]c = n · [Â B̂'^T]_{jk}`（n あり）**。→ n は**係数領域の trace 計算**に入り、slot 形を `A B^H`（1/n なし）にする。
- ⚠ **未使用の別規約（§2.2 Theorem 1）**：`Tr_Z := [Z^0]`（n なし）, `c = (1/n)[A^(ℓ)B^(ℓ)H]`。
  論文はこの 2 規約を混在させている。**本実装はコードから一切使わない**（B1 = `docs/B1_trace_normalization.md` 参照）。

### 暗号化（[956] §2.2 p.8）
- `ct_s(m) = (b,a) ∈ (R'_q)^2`, `b + a·s = m + e (mod q)`, `s∈R`。
- `s ← χ_key`, `e ← χ_err`, `a` uniform。`s∈R` なので **n 個の独立 RLWE over R**：
  `ct_s^{(j)}(m^{(j)}) = ([Y^j]b, [Y^j]a) ∈ R_q^2`。

### ct-pt 行列乗算 ⊛（[956] §2.2 p.8, Theorem 6 p.19）
- `u ⊛ v := Tr_Z( u(X,Z,W) · v̄(Y^−1, Z^−1, W^−1) )`。
- `ct_s(m ⊛ μ) = (b ⊛ μ, a ⊛ μ)`、復号鍵は `s(X,W)` のまま（Tr_Z は R-線形）。
- **Theorem 6 (Homomorphic Trace, ct-pt)** : `d0 = b(X,Z,W)·μ̄(Y^−1,Z^−1,W^−1)`,
  `d1 = a(X,Z,W)·μ̄(...)`、`(Tr_Z(d0), Tr_Z(d1))` が `Tr_Z(m(X,Z,W)·μ̄(Y^−1,Z^−1,W^−1))` を暗号化。

### ct-ct 行列乗算（[956] Theorem 9, Appendix A p.34）
- 4 成分 `(Tr_Z(d0..d3))`、復号鍵 `(s, s*, s·s*)`、`s* = s̄(X^−1,Y^−1,W^−1)`。

### add / Hadamard（[956] §2.2 p.8）
- `ct(m+μ) = (b+β, a+α)`。`ct(m·μ) = (b·β, a·β+b·α, a·α)`（鍵 `(s, s^2)`）。

### rotation / transpose / Hermitian（[956] §2.2 p.9）
- 行回転：`X → X^{5^δ}`、列回転：`Y → Y^{5^δ}`、バッチ間回転：`W → W^{γ^δ}`（自己同型）。
- transpose：`(X,Y) → (Y,X)`、鍵 `s(Y,W)`、`trans(a)`。
- Hermitian transpose：`(i,X,Y,W) → (−i, Y^−1, X^−1, W^−1)`、鍵 `s* = s̄(X^−1,Y^−1,W^−1)`、`Herm(a)`。

### key switching（[956] §2.2 pp.9-10）
- decomposition `g=(g_0,...,g_{dg−1})`, `h:Z→Z^{dg}`, `‖h(a)‖≤B`, `<h(a),g>=a`。
  - **RNS 実装では `g` は RNS/digit decomposition（各 limb もしくは limb 群を基底に）で構成する**（[12,20,19,18,36]）。
- `RLWE'_s(s') = (ct(g_0 s'),...,ct(g_{dg−1} s'))`、外積 `a ⊙ RLWE'(s') = <h(a), RLWE'(s')> = ct(a s')`。
- ノイズ抑制のため modulus を `qP` に一時昇格 → 外積 → `Switch` で scale down（modulus switching）。
- **Switch_small** : source 鍵 ∈ R（rotation, Hadamard 用）。`ksk ∈ R_{qP}^{2dg}`。
- **Switch_big** : source 鍵 ∈ R'（行列乗算, transpose 用）。`ksk ∈ R'_{qP}^{2dg}`。

### rescale（[956] §2.2 p.11）
- `rescale : Z_q → Z_{q/q_j}, a ↦ ⌊a/q_j⌉`。`q_j ≈ Δ` で線形ノイズ成長。Level を消費。
- **RNS 実装では rescale = 末尾 limb `q_L` の除去 + 残り limb への基底変換**（CKKS RNS の rescale と同型）。

---

## 4. 非 2 冪行列演算と R^aux（[956] §3.3, pp.17-18 / 証明 Appendix B）

- `R^aux = Z[i][X,W,V] / <X^n − i, Φp(W), Φp(V)>`、trace は `Tr_U` over `R^aux[U]/<Φp(U)>`。
- **Theorem 4 (R^aux でのバッチ行列乗算)** :
  `c(X,W,V) = Tr_U( a(X,W,U) · b̄(X^−1, V^−1, U^−1) )`,
  `a(ζ_ℓ,η_j,η_k)=A^(ℓ)_{jk}`、各 `A^(ℓ),B^(ℓ) ∈ M_{φ(p)}(C)`。
  **`c(ζ_ℓ,η_j,η_k) = [A^(ℓ) B^(ℓ)H]_{jk}`**。
- **Theorem 5 (rank-1 補正項つき)** : 係数 `[Â]_{jℓ}=[W^j V^ℓ]a`, `[B̂']_{kℓ}=[W^k V^{−ℓ}]b*`、
  `Ĉ = Â B̂'^T`、`1` は長さ φ(p) の全 1 ベクトルとして
  **`[W^j V^k]c = p·[Ĉ]_{jk} − [Â1·(B̂'1)^T]_{jk}`**。
  → **1 回の行列積 `O(φ(p)^3)` + rank-1 外積 `O(φ(p)^2)`**。総計 `O(φ(p)^3)`。
  奇素数冪 `p=r^k` は Lemma 3 により rank-`r^{k−1}` 補正（依然 `O(φ(p)^3)`）。
- **Corollary 3** : NTT 形式では `C̃^(ℓ) = Ã^(ℓ) B̃^(ℓ)H`（`Z^n−i` と同形）。
- **重要オーバーヘッド**：R^aux 演算は実測で R' の **約 8 倍**遅い（[956] §5.2 p.29）。
  φ(p) 長 NTT を **Rader's FFT** で実装→内部で 2 個の 2 冪 NTT を行うため。

---

## 5. Bootstrapping 手続き（[956] §4, pp.21-25）

GL 暗号文 `ct=(b,a)∈R_q^2` を Y 軸で `n` 個の独立暗号文 `ct_j=([Y^j]b,[Y^j]a)∈R_q^2` に分解し、各 `ct_j` を独立に bootstrap。GHS/CKKS 流の 4 ステップ：

### (1) ModRaise（[956] §4.1 p.21）
- 中心化代表 `[-q/2,q/2)` で `q → Q ≫ q` に lift。`R_Q` 上で `b + a·s = m + e + qI ≈ m + qI`。
- `I` は mod q を無視したことで生じる整数。`‖I‖∞` の統計的上界（[14,9,35]）。
- sparse-secret encapsulation 併用時 **`‖I‖∞ ≲ 1.81√h̃`**（高確率, [9,10]）。
- **RNS 実装の要点**：中心化代表は最下位 limb の base ring 表現から復元し、全 limb（modulus chain 全体 = Q）へ埋め込む。

### (2) CtS = CoeffToSlot（[956] §4.2, pp.22-24）
目標：`U_X^{-1} M^{mr(j)} U_W^{-1T} = [[X^α W^β] m^{mr}_j]`（X, W 両軸の inverse DFT）。
- DFT 行列：`U_X = [ζ^{5^i·j}]_{0≤i,j<n}`, `U_W = [η^{γ^i·j}]_{0≤i,j<φ(p)}`。encode 行列はそれぞれ `U_X^{-1}, U_W^{-1}`。
- ct-pt 行列乗算は **Y 軸（右からの）乗算**なので、X 軸・W 軸の乗算には **transpose trick** を使う。

- **Theorem 7 (X 軸 inverse DFT)** : `c=Tr_Z(a(X,Z)·m(Z,W))`, `a(ζ_j,ζ_k)=A_{jk}` ⇒ `Ψ_{X,W}(c)=AM`。
  - Step 1: n 個の `ct^{mr}_j` を `ct^{ext.y} = Σ ct^{mr}_j Y^j ∈ (R'_Q)^2` にパック → Hermitian transpose + Switch → `ct^{tr.x}`（`m̄^{ext.y}(Y^−1,X^−1,W^−1)` を暗号化）。
  - Step 2: `ct^{cts.tr.x} = Tr_Z( ct^{tr.x}(X,Z,W) · ū_X(Y^−1,Z^−1) )`（`u_X` は `U_X^{-1}` の encode）。
  - Step 3: Hermitian transpose で戻す。`Tr_Z(f(Z^−1))=Tr_Z(f(Z))` を利用。各 `Y^j` 係数が `U_X^{-1}·M^{mr(j)}`。

- **Theorem 8 (W 軸 inverse DFT)** : 補助変数 V で R^aux にパック。`a(η_j,η_k)=A_{jk}`, `c=Tr_U(a(W,U)·m(X,U))` ⇒ `Ψ_{X,W}(c)=M A^T`。
  - Step 1: n 個の `ct^{cts.x}_j` を `ct^{ext.v} = Σ ct^{cts.x}_j V^j ∈ (R^aux_Q)^2` にパック → Hermitian transpose（`s̄(X^−1,V^−1)→s(X,W)` へ Switch）→ `ct^{tr.w}`。
  - Step 2: `ct^{cts.tr.w} = Tr_U( ct^{tr.w}(X,W,U) · ū_W(V^−1,U^−1) )`（`u_W` は `U_W^{-1}` の encode）。
  - Step 3: reverse Hermitian transpose `(i,X,W,V)→(−i,X^−1,V^−1,W^−1)`。各 `V^j` 係数が `U_X^{-1}·M^{mr(j)}·U_W^{-1T}`。
  - **φ(p)≠n の扱い**：(1) `φ(p)=n` 上記の通り。(2) `φ(p)>n` 自明暗号文 `(0,0)` で φ(p) までパディング。(3) `φ(p)<n` 入力を `⌈n/φ(p)⌉` グループに分割。
    別法：k 個の `R'_q` 暗号文をバッチし `⌈km/φ(p)⌉` 回の W 軸 trace。

### (3) EvalMod（[956] §4.3 p.25）
- 各スロットで近似 mod 縮約 `x ↦ [x]_q`。scaled sine `(q0/2π)sin(2πx/q0)` 等を多項式近似。
- 暗号文は base ring `R` に住む（拡張/補助環でない）→ relin 鍵に **Switch_small**。
- n 個の独立暗号文に対し**完全並列化可能**。実装は Chebyshev 基底 + BSGS + double-angle。
- **本研究の差し替え点**：この step を「任意の連続値関数 f の近似評価」に一般化する（`PLAN.md` §8 / functional hook）。mod 縮約はその 1 インスタンス。

### (4) StC = SlotToCoeff（[956] §4.4 p.25）
- CtS の逆。W 軸→X 軸へ DFT。各暗号文で `U_X · M^{mod} · U_W^T`。

---

## 6. 最適化（Algorithm 1, [956] §5.1 pp.26-27）

| 最適化 | 内容 | 効果 |
|---|---|---|
| 4→3 key switch | X 軸（Y 軸でなく）でパーティション→初回 X 軸 inverse DFT の KS を除去。CtS/StC は Y 軸/W 軸の encode/decode と解釈 | KS 4→3 |
| lazy key switching | 2 回目 KS を初回 Hermitian transpose に統合 | KS −1 |
| ModRaise to QP | mod-raised ct と encode 行列の trace を KS なしで計算、modulus を QP に昇格→行列積後 P で rescale | level −1 |
| sparse-secret encapsulation | `s→s'`(低 Hamming 重み h̃)→ModRaise→`s'→s` に戻す | `‖I‖∞` 縮小→EvalMod コスト減 |

- **Algorithm 1** の鍵：`ksk_{s→s'} ∈ R'^{2dg}`, `ksk_{s'*→s} ∈ R'^{2dg}`, `ksk^aux_{s'*→s} ∈ (R^aux)^{2dg}`。
- 出力は Y 軸/W 軸で encode された n 個の暗号文。EvalMod 後、StC は逆順で適用（最後の Hermitian transpose は省略可）。

---

## 7. パラメータと実測（[956] §5.2, Table 1-3, pp.28-29）

### Table 1（本番設定）
| Set | Coeff Count | n | p | h | h̃ | log2 Q | log2 QP |
|---|---|---|---|---|---|---|---|
| **Ours (GL)** | 2×64×64×256 | **64** | **257** (φ=256) | Uniform | **128** | **748** | **868** |
| I (CKKS/Lattigo) | 32768 | 16384 | - | 192 | 32 | 746 | 868 |
| II (CKKS/Lattigo) | 65536 | 32768 | - | 192 | 32 | 1416 | 1721 |

- スロット数 `n^2·φ(p) = 64·64·256 = 2^20`。128-bit security（[8] ternary secret）。
- **RNS への含意**：`log2 Q ≈ 748` → ~30bit 素数なら **約 25 limb**。各素数は `q_i ≡ 1 (mod 4np) = 1 (mod 65792)`（n=64,p=257）を満たし、`Z_{q_i}` 内に原始 4n 乗根・p 乗根が存在（Lemma 5 / NTT 条件）。`QP ≈ 868` で KS 時に +4 limb 程度。

### Table 2（コスト内訳, Ours）
| Step | Amort. (ms) | % |
|---|---|---|
| ModRaise | 13.18 | 0.2 |
| CoeffToSlot | 1128.56 | 17.2 |
| **EvalMod** | **5230.28** | **79.7** |
| SlotToCoeff | 190.31 | 2.9 |
- 出力精度 `log2 ε^-1 = 17.61`。EvalMod は degree-49 多項式。

### Table 3 / §5.2
- 行列乗算は transpose の **2 倍超**速い。R^aux 演算は R' の **約 8 倍**遅い（Rader's FFT 起因）。
- 実装は **FLINT で剰余行列乗算 + 単一スレッド CPU**（i7-10700K, 64GB）。
  → **本プロジェクトは Python+numpy-RNS の単一マシン CPU 版という位置づけ**（GPU/C++ なし）。

---

## 8. 研究的拡張の入口（[956] §6 Conclusion p.30）

- **未解決課題**：inside-out modular reduction（homomorphic modular reduction を非近似で）。
- **明示された応用方向**：「transformer モデルの行列乗算依存と回路深さ」へ GL + bootstrap を適用 = privacy-preserving transformer。
- CtS/StC の漸近：`O(n^3φ(p)+nφ(p)^3)` → FFT 構造を見つければ `O((n^2φ(p)+nφ(p)^2) log(nφ(p)))`（future work）。

---

## 9. desilofhe 制約（既存リポジトリ `src/fhe_gl.py`, `scripts/05_*` で確認）

- 既存コードは **`desilofhe.GLEngine` の高レベル API のみ**を呼ぶ：
  `encode/decode/encrypt/decrypt/add/subtract/hadamard_multiply/matrix_multiply/conjugate/transpose/conjugate_transpose/roll/level_down/evaluate_polynomial`。
- **GL 用 `mod_raise` / `bootstrap` / 生 RLWE `(b,a)` 係数アクセス / key-switching 露出は無い**。
  → ModRaise（中心化代表で q→Q）も R^aux/CtS/StC の注入も不可能。**これが (A) desilofhe-on-top を棄却し自前プロトタイプ (C) を採る一次根拠**（`PLAN.md` §1）。
- desilofhe は **閉源 C++/CUDA wheel**（`desilofhe-cuXXX`）。内部の NTT/補助環/KS に注入不可。
- CKKS 側にはフル bootstrap（`bootstrap`, `mod_raise`, `evaluate_chebyshev_polynomial`, BSGS）あり → **EvalMod の精度検証オラクル**として CPU モードで**任意併用可**（コア依存にはしない）。
- **将来移行余地**：desilofhe 側に GL bootstrap が実装されれば、本プロトタイプの cleartext オラクル・テストベクタはそのまま回帰テストとして再利用できる。

---

## 10. 軸・involution・点順序の早見表（実装ミス防止）

| 概念 | 定義 | 出典 |
|---|---|---|
| 行 rotation | `X → X^{5^δ}` | §2.2 p.9 |
| 列 rotation | `Y → Y^{5^δ}` | §2.2 p.9 |
| バッチ rotation | `W → W^{γ^δ}` | §2.2 p.9 |
| transpose | `(X,Y)→(Y,X)`, 鍵 `s(Y,W)` | §2.2 p.9 |
| Hermitian transpose (R') | `(i,X,Y,W)→(−i,Y^−1,X^−1,W^−1)`, 鍵 `s*` | §2.2 p.9 |
| **`s*` 操作的定義（数値照合済）** | `s*` = s に Hermitian 自己同型を施した像 = `s.conjugate().substitute({X:(Y,-1),Y:(X,-1),W:(W,-1)})`。**論文表記 `s̄(X^−1,Y^−1,W^−1)` は X↔Y 入替込みの像の意で、素朴な `X→X^−1` 置換ではない**（字義形は数値的に誤り）。`s` は Y 不変なので `= s̄(Y^−1,W^−1)`。transpose / Hermitian / ct-ct(P3b) で同一の `s*` を使う | P3/P3b 検証 |
| Hermitian transpose (R^aux) | `(i,X,W,V)→(−i,X^−1,V^−1,W^−1)` | §3.4 p.20 |
| ct-pt involution `v̄(…)` | `v̄(Y^−1,Z^−1,W^−1)` | §2.2 p.8 |
| ct-pt involution (R^aux) | `μ̄(X^−1,V^−1,U^−1)` | Cor.4 p.20 |
| ζ 点順序 | `ζ_j=ζ^{5^j}`, ζ 原始 4n 乗根 | §1.2 p.3 |
| η 点順序 | `η_ℓ=η^{γ^ℓ}`, η 原始 p 乗根 | §2.2 p.7 |
| NTT-friendly 素数条件 | `q_i ≡ 1 (mod 4np)` | Lemma 5 p.14 |
| Z[i] = (b) (NTT段) | per-limb `i↦±ι`, `X^n−i→X^n∓ι`, ι 成分 = twist+radix2 NTT | DEC-1 / §1 |
| conjugation (NTT段) | `i↦−i` = ±ι 2 成分の swap | DEC-1 / §1 |
| trace 正規化 | `Tr_Z=n[Z^0]`, slot=`A B^H`(1/n なし), 係数=`n[Â B̂'^T]` | DEC-3 / §3, B1 |
| **C1 タイポ注意** | Th.9/Cor.5 の `d4` は **`d3` の誤り**（定義は d0..d3） | Appendix A p.34 |

> **エスカレーション規約**：実装中に上表と矛盾する符号/軸が必要に見えたら、Codex は独断で変えず Claude Code に上げ、論文に照らして裁定する（`PLAN.md` §6）。
>
> **C1 ガード（Codex 必読）**：論文 Theorem 9 / Corollary 5（Appendix A p.34）の復号式に現れる `d4` は **`d3` の誤植**（4 成分は d0..d3 で定義されている）。本 RN は正しく d0..d3 を採る。**Codex は論文を直読して RN を `d4` 表記へ「修正」してはならない。**
