# Codex プロンプト — P3（M1: GL native ops, naive backend・NTT なし）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code、数理レビューは研究者。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- プロジェクト：論文 2026-956「Efficient Bootstrapping in FHE for Matrix Arithmetic」の GL-bootstrapping を Python/numpy・CPU で実装する研究プロトタイプ。
- 設計文書（必読）：`docs/REFERENCE_NOTES.md`（RN, とくに **§2 trace, §3 native ops, §10 早見表**）, `docs/DESIGN.md`（§8 gl_native_ops）, `docs/B1_trace_normalization.md`。
- **単一真実源**：軸・involution・符号・点順序は **RN §10 早見表**。trace 正規化は **DEC-3/B1**：`Tr_Z=n[Z^0]`, slot=`A B^H`（**1/n なし**）, 係数=`n[Â B̂'^T]`。
- **前提（完了済・緑）**：P0(23) + P1(`ring`/`NaiveZiBackend`, 7) + P2(`encoding`/`rlwe`/`leveled_ops`, 12) = 42 件。
- **staircase 規律（DEC-2）**：今回も **naive backend のみ・単一モジュラス `q=params.toy_a().primes[0]`**。RNS/NTT は持ち込まない（P7/P8）。
- コアは `desilofhe` を import しない。

### このフェーズの核心 — KS は「意味論のみ」（DEC-6 i）
P3 の native op は **暗号文成分への薄い多項式変換**。**鍵スイッチ（gadget/digit KS）は実装しない**（P7）。
鍵形が変わる演算は、**同じ自己同型を秘密鍵 `s` に適用した鍵で復号して検証**する（テストがその鍵を構成済み）。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（凍結テスト・ベクタ。`star_toy_a.json` 含む）を書き換えない。**P3 テストは Claude Code 確定の契約**。
- `oracle.py`/`params.py`/`encoding.py`/`rlwe.py` の意味論を変えない。`ring.py`/`backend.py` は **既存メソッドを変えず、`star` の本体だけ**実装する。
- 軸・符号・involution・点順序・trace 正規化を独自に変えない。**RN §10 と矛盾する符号/軸が要るように見えたら止めて報告**。
- **C1 ガード**：Th.9/Cor.5 の `d4` は `d3` の誤植。RN を正とし戻さない（※ ct-ct は今回スコープ外だが念のため）。

---

## 1. Gate：まず P0+P1+P2 が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate    # 無ければ: python3 -m venv .glboot_venv && . .glboot_venv/bin/activate && pip install numpy pytest
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_gl_native_ops.py
```
- 期待：42 passed。`ring.py`/`backend.py` への追加実装でこれを崩さない。

---

## 2. Task P3：`NaiveZiBackend.star` + `gl_native_ops.py` を実装

**完了条件＝`tests/glboot/test_gl_native_ops.py`（10 件）が緑、かつ既存 42 件が緑（合計 52）**：
```bash
PYTHONPATH=src pytest tests/glboot -q     # 52 passed
```
スケルトン（本体を埋める対象）：`src/glboot/backend.py`（`NaiveZiBackend.star`）, `src/glboot/ring.py`（`RingElement.star` は実装済・委譲のみ）, `src/glboot/gl_native_ops.py`。**シグネチャ・`key_type` 文字列は固定**。

### 2.1 `NaiveZiBackend.star(x, y)` — ct-pt 行列乗算の核（Rp 限定）
`a ⊛ b := Tr_Z( a(X,Z,W) · b̄(Y^−1,Z^−1,W^−1) )`、`Tr_Z = n·[Z^0]`（RN §2/§3, Th.3/6）。
- `a(X,Z,W)`：`a`（X,Y,W）の **Y 変数を Z に読み替える**（配列はそのまま、2 軸目を Z と解釈）。
- `b̄(Y^−1,Z^−1,W^−1)`：`conj(b)` に置換 `X→Y^−1, Y→Z^−1, W→W^−1` を適用（→ (Y,Z,W) の関数）。
- 積 `a(X,Z,W)·b̄(Y,Z,W)` は 4 変数 (X,Y,Z,W)。**`Tr_Z=n·[Z^0]`**：Z 次数和が `≡0 mod n` の項だけ残し、`X^n=i` と同様に `i^{(zsum)//n}` を掛け、最後に **×n**。W は `Φp` で畳み込み縮約、X^n=i / i²=−1 は P1 と同規則。
- **正準形**：`to_coeffs` 同様に中心化（小係数は厳密）。実装の数値表現は裁量だが、**4 変数中間は小さい**（n=4, φ=4）ので素直に展開してよい。
- **完全な参照実装が `tests/glboot/vectors/gen_vectors_p3.py` にある**（pure-python, self-check 付き）。挙動はこれに一致させる（`star_toy_a.json` はその出力＝凍結 ground truth）。
- 受け入れ：`test_star_matches_frozen_vector`（`star_ab` と厳密一致）, `test_star_slot_is_A_BH`（`decode(a⊛b)=decode(a)@decode(b)^H`, `atol=0.1`）。

### 2.2 `gl_native_ops.py` — 暗号文演算（薄い変換）
`Ciphertext`（P2, `parts`/`level`/`key_type`）と `RingElement` 演算（P1）に委譲。**KS しない**。
- `rotate(ct, axis, delta, par)`：`axis∈{'X','Y','W'}`。両成分 `(b,a)` に `substitute` を適用。
  - X/Y：`{axis:(axis, pow(par.x_gen, delta, 4*par.n))}`（`X→X^{5^δ}`＝行回転 / `Y`＝列回転）。
  - W：`{'W':('W', pow(par.gamma, delta, par.p))}`（バッチ回転）。
  - `key_type='s'`, `level` 据え置き。
- `transpose(ct)`：両成分に `{'X':('Y',1),'Y':('X',1)}`。`key_type='s'`。
- `hermitian(ct, ring=Ring.Rp)`：両成分に **`.conjugate()` の後** `{'X':('Y',-1),'Y':('X',-1),'W':('W',-1)}`（RN §10 R' Hermitian）。`key_type='s'`。
- `conjugate(ct)`：両成分に `.conjugate()`。`key_type='s'`。
- `matmul_ct_pt(ct, pt, par)`：`parts=(b.star(pt), a.star(pt))`。`key_type='s'`（`Tr_Z` は R-線形・`s∈R` ゆえ鍵不変）。`level` 据え置き。
- `matmul_ct_ct(...)`：**実装しない**。`NotImplementedError`（P3b：Th.9 4 成分・鍵 `(s,s*,s·s*)`、gadget KS は P7）。スケルトンのまま。

### 2.3 復号鍵の対応（テストが構成。実装は鍵を触らない）
テストは `decrypt(res, key)` で検証する（`key` は秘密 `s` に同じ自己同型を適用したもの）：
- rotate：`s.substitute({axis:(axis, mult)})` / transpose：`s.substitute({'X':('Y',1),'Y':('X',1)})`
- hermitian：`s.conjugate().substitute({'X':('Y',-1),'Y':('X',-1),'W':('W',-1)})`
- conjugate：`s.conjugate()` / matmul_ct_pt：`s`（不変）
- つまり **op が ct 成分に施す変換と、テストが `s` に施す変換は同一**。ここが食い違うと復号が壊れる（＝実装ミスのサイン）。

### 2.4 スケール（Claude Code が exact-integer 参照で実証済・変更しない）
- ct-pt matmul：`delta=2^10`, `|M|≤1` → 積スケール `delta²~2^20`、`decode(...,delta**2)`、誤差 `~3e-2`/信号 `~3`（`atol=0.1`）。テンソル/トレース係数は **mod q（object 整数）で厳密**、float に落とさない。
- 自己同型（transpose/hermitian/rotate/conjugate）：`delta=2^14`, 誤差 `~1e-3`（`atol=1e-2`）。

---

## 3. エスカレーション
- テストと実装が食い違い、原因が **設計/数式の解釈**（軸・符号・involution・点順序・trace 正規化・鍵形）に及ぶ場合は独断で寄せず Claude Code に上げる（RN §10 / B1 を典拠）。
- 実装ミス（star の Z 読み替え・involution の符号・Φp 縮約・中心化のバグ）は自分で直す。
- **公開シグネチャ・`key_type` 文字列・`star` の意味論は変えない**。

## 4. 参考ファイル
- 契約テスト：`tests/glboot/test_gl_native_ops.py`。
- star 参照（ground truth 生成器, self-check 付き）：`tests/glboot/vectors/gen_vectors_p3.py`、凍結：`star_toy_a.json`。
- 既存実装：`src/glboot/ring.py`, `backend.py`（P1）, `encoding.py`/`rlwe.py`/`leveled_ops.py`（P2）, `oracle.py`（対照用・import 禁止）。
