# Codex プロンプト — P5c（homomorphic EvalMod = evaluate_on_slots, naive 理想 stand-in）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：`docs/DESIGN.md`（§11）, RN §5.3, `docs/PLAN.md`（§8, DEC-7/8）。
- **前提（完了済・緑）**：P0–P5b = 76 件。`functional.Approximator`/`evaluate`(P5a), `leveled_ops.hadamard`/`add`/`sub`(P2), `rlwe.switch_ideal`/`encrypt`/`decrypt`(P2/P4b) 実装済。
- **本タスク P5c = homomorphic EvalMod = `eval_mod.evaluate_on_slots`**：暗号文スロットに Approximator の関数を適用。mod 縮約はその 1 インスタンス（DEC-7/8）。
- **naive の noise-mgmt は理想化（重要）**：単一 q では rescale できず、gadget KS も P7。高次の準同型評価は大パラメータ必須（論文 §6）。よって **relin と rescale は理想 stand-in（復号→再暗号化, `switch_ideal` と同類）** で実体化する。これは **eval の構造 + Approximator 統合の検証**であり、真の準同型化は P7/P8。
- **数値安定性（必須）**：**Chebyshev 漸化式**で評価する。**power 基底 Horner は高次で破綻するので使わない**（Claude Code が実測: power は deg15 で誤差爆発、漸化式は deg31 で err~5e-3）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_eval_mod.py` 等の凍結テスト）を書き換えない。**P5c テストは確定済み契約**。
- `functional.py`/`oracle.py`/`leveled_ops.py`/`rlwe.py` の意味論を変えない（`functional.evaluate` は cleartext oracle、テストで使用）。
- **power 基底に変換しない**（数値破綻）。**テスト許容誤差を回避するハックを入れない**。

---

## 1. Gate：P0–P5b が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_eval_mod.py    # 76 passed
```

---

## 2. Task P5c：`eval_mod.evaluate_on_slots`

**完了条件＝`tests/glboot/test_eval_mod.py`（4 件）が緑、既存 76 件が緑（合計 80）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 80 passed
```
スケルトン：`src/glboot/eval_mod.py`（`evaluate_on_slots`）。

### 2.1 理想 noise-mgmt stand-in（内部ヘルパ）
スケール `delta` を一定に保つ。すべて `sk` を使う（naive 限定の stand-in、P7 で gadget KS / RNS rescale へ）：
- **trivial 平文 ct**：`(m_elt, 0)`（`a=0` の 2-part, key 's', 任意鍵で復号して m）。定数や中間平文の注入に使う。
- **`_relin(ct3)`** = `rlwe.switch_ideal(ct3, sk, sk, par, backend, rng)`（`'(s,s2)'` 3-part → 's'）。
- **`_rescale(ct)`**：`m = decrypt(ct, sk).to_coeffs()` → `round(m/delta)`（実部虚部独立）→ `encrypt(RingElement.from_coeffs(...), sk)`。スケールを `delta` で割る。
- **`_mul(c1, c2)`** = `_rescale(_relin(leveled_ops.hadamard(c1, c2)))`（スケール `delta` 維持）。
- **`_scal(ct, a)`**（float 定数倍）= `_mul(ct, trivial(encode(a の定数行列, delta)))`。
- **`_const(c)`** = trivial(encode(全要素 c の `(phi,n,n)` 行列, delta))（`encoding.encode`）。

### 2.2 アルゴリズム（Chebyshev 漸化式）
`a,b = approx.interval`、`coeffs = approx.coeffs`（Chebyshev, 長さ degree+1）。
1. **affine**：`t = _scal(ct, 2/(b-a))` の後 `leveled_ops.add(t, _const(-(a+b)/(b-a)))`（x→`(2x-(a+b))/(b-a)`）。
2. **漸化式**：`T0=_const(1.0)`, `T1=t`。`acc = add(_scal(T0,c0), _scal(T1,c1))`。
   `for k in 2..degree:` `Tk = leveled_ops.sub(_scal(_mul(t, T_{k-1}), 2.0), T_{k-2})`; `acc = add(acc, _scal(Tk, coeffs[k]))`。
3. 返り値 `acc`（`key_type='s'`, スケール `delta`）。`decode(decrypt(acc), delta)` が `functional.evaluate(approx, slots)` に一致。

### 2.3 スケール（実測済・変更しない）
`delta=2^14`（入力スロットノイズ ~`64/delta`~4e-3 を低く保つ）。理想 rescale でスケールは終始 `delta`。silu deg7/15/31 で err~5e-3、mod_reduction deg31 で同程度。

---

## 3. 受け入れテスト（`test_eval_mod.py`）
- `test_eval_silu_matches_cleartext[7/15/31]`：silu 近似をスロット評価し `functional.evaluate` と一致（`atol=3e-2`）。
- `test_eval_mod_reduction_instance`：mod_reduction_approximator（deg31）をスロット評価し scaled-sine 近似と一致（`atol=5e-2`）= DEC-7/8 の「mod 縮約は 1 インスタンス」。

## 4. エスカレーション
- 数式解釈（Chebyshev 漸化式・affine 写像・理想 relin/rescale のスケール簿記）に及ぶ食い違いは独断で寄せず Claude Code に上げる（DESIGN §11 / RN §5.3 を典拠）。
- 実装ミス（漸化式の添字・スケール・定数注入）は自分で直す。
- **公開シグネチャ・Chebyshev 漸化式（power 不可）・理想 stand-in の方針・テスト許容誤差は変えない／回避しない。** BSGS（Paterson-Stockmeyer）への高速化は P9（今回は素直な前進漸化式でよい）。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_eval_mod.py`。
- 既存：`src/glboot/leveled_ops.py`（`hadamard`/`add`/`sub`）, `rlwe.py`（`switch_ideal`/`encrypt`/`decrypt`/`keygen`）, `functional.py`（`Approximator`/`evaluate`）, `encoding.py`（`encode`/`decode`）。
