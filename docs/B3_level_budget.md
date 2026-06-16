# B3 — level / depth 予算表（DEC-4 確定文書）

> 目的：bootstrap の各 step が消費する modulus（limb）を列挙し、出力 `log2 Q'` から逆算して必要 `L`（modulus chain 長）を決める。
> これで P6/P7 の「level が尽きる」を**着手前に**潰す。本書は backend 非依存（P0–P1 で確定）。
> 典拠：RN §5/§6, `docs/B1_trace_normalization.md`（各 ct-pt 行列乗算 = 1 rescale）, [956] Table 2。
> **単位**：1 level = 1 rescale = 末尾 1 limb（≈ `Δ ≈ q_i`, ~30bit）の消費。

---

## 1. step → 消費 limb の公式

| step | 消費 level（公式） | 備考 |
|---|---|---|
| **ModRaise** | **0**（lift のみ, scale 中立） | 最適化 `ModRaise→QP` で後続 1 段を実質無料化（§3） |
| **CtS** | **2**（X 軸 trace 1 + W 軸 trace 1） | 各 ct-pt 行列乗算 = 1 rescale（B1）。Hermitian/KS は rescale なし |
| **EvalMod** | **`d_eval = depth_BSGS(deg) + r_double + s_pre`** | `depth_BSGS(deg) ≈ ⌈log2(deg+1)⌉`, `r_double`=double-angle 段数, `s_pre`=pre-scale 段(0–1) |
| **StC** | **2**（W 軸 1 + X 軸 1） | CtS の鏡像 |
| **出力余裕** | **`m_out`（目標 ~3 limb, log2 Q'≈100）** | 消費後に残す working modulus |

→ **必要 level**：`L+1 = 0(ModRaise) + 2(CtS) + d_eval(EvalMod) + 2(StC) + m_out − (1 if ModRaise→QP)`。

`depth_BSGS` 例：deg=7→3, deg=15→4, deg=31→5, **deg=49→6**, deg=63→6。

> ⚠ **EvalMod 深さは P5 で degree/double-angle を確定後に精緻化**する。下表の `d_eval` は設計上の見積り。
> 高精度 sine 近似は 1 段あたり大きい `Δ` を要し、実効消費 modulus が深さ数より大きくなりうる（Table 1 行参照）。

---

## 2. 縮小設定（e2e 検証用, M2 で回る, C4）

**toy-A（n=4, p=5, φ=4）**：e2e の正しさ検証用。EvalMod は小次数で十分（toy は近似精度より結線正しさが目的）。

| step | level | 内訳 |
|---|---|---|
| ModRaise | 0 | — |
| CtS | 2 | X 1 + W 1 |
| EvalMod | 4 | deg=7 minimax (BSGS 3) + double-angle 1 |
| StC | 2 | W 1 + X 1 |
| 出力余裕 | 3 | working |
| **合計 `L+1`** | **11** | `Δ≈2^30` → `log2 Q ≈ 330`, `log2 Q'≈90` |

- ring が極小（n=4）なので 11 limb でもメモリ・時間は M2 で軽量。**ModRaise→QP なしの素直版**（最適化は P9）。
- **中間設定**（scale を効かせたい時）：n=8 or 16, p=17, EvalMod deg=15（BSGS 4）+double-angle 2 → `L+1 ≈ 13`。

---

## 3. Table 1 設定（仕様ターゲット, C4 = フル e2e は M2 で非現実的）

[956] Table 1/2：`log2 Q = 748`, `log2 Q' = 100`, EvalMod **degree-49**, 出力精度 `log2 ε^-1 = 17.61`。

| step | 概算 level（~30bit/limb 換算） | 出典/根拠 |
|---|---|---|
| ModRaise | 0（→QP で後続 −1） | §3, Algorithm 1 |
| CtS | 2（→QP で 1） | Table 2: CoeffToSlot 17.2% |
| **EvalMod** | **~14–16** | Table 2: EvalMod 79.7%（時間支配）。deg-49 BSGS 6 + double-angle + 高精度 `Δ` で実効消費大 |
| StC | 2 | Table 2: SlotToCoeff 2.9% |
| 出力余裕 | ~3（log2 Q'≈100） | Table 2 |
| **合計** | **`log2 Q=748 → ~22–25 limb`** | `(748−100)/30 ≈ 21.6` 段が消費 |

- **整合性チェック**：消費 `(748−100)=648 bit ≈ 22 limb`。CtS+StC で 4、EvalMod が残り ~18 を占める = Table 2 の「EvalMod が時間 79.7%」と定性的に一致（EvalMod が depth・modulus とも支配）。
- **位置づけ（C4）**：Table 1 は**仕様ターゲット**。1 ring element が数百 MB〜、複数で多 GB、pure numpy で数時間〜メモリ天井のため、**M2 でのフル e2e 検証はしない**。正しさは §2 の縮小設定で確認し、Table 1 は性能・パラメータ整合の参照に留める。

---

## 4. Algorithm 1 最適化の level 影響（P9）

| 最適化 | level 影響 |
|---|---|
| **ModRaise→QP** | CtS 初段の matmul を QP で実施 → P で rescale。**1 level 節約** |
| 4→3 key switch | level 不変（KS 回数のみ減） |
| lazy key switching | level 不変（KS 回数のみ減） |
| sparse-secret encapsulation | `‖I‖∞` 縮小 → EvalMod 近似区間/次数を緩和でき**間接的に `d_eval` 低減余地** |

→ P9 で最適化版は **`L+1` を 1（ModRaise→QP）＋ EvalMod 緩和分**だけ削減見込み。**機能不変**（P6 テスト緑）が受け入れ条件。

---

## 5. 確定事項（P0–P1 で `params` に焼く）

- `Δ`（= `delta_bits`）と limb 幅（~30bit, `<2^30`）は §2 縮小設定で固定。
- 縮小設定 `L+1 = 11`（toy-A）を `params.toy_a()` の `primes` 長に反映。
- EvalMod の `d_eval` は **P5 で確定**し本書 §1/§2 を更新（degree, double-angle 段数, pre-scale 段）。
- Table 1 の `L+1`（~25）は `params.table1_ours()` に**仕様値として**記載（e2e は回さない）。
