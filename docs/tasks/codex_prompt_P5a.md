# Codex プロンプト — P5a（Approximator 注入 IF + cleartext 評価, DEC-7/8）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：`docs/DESIGN.md`（§11 functional/eval_mod）, `docs/REFERENCE_NOTES.md`（RN §5.3）, `docs/PLAN.md`（§8 functional hook）。
- **前提（完了済・緑）**：P0–P4d = 69 件。
- **本タスク P5a = functional bootstrap の注入 IF（DEC-7/8）= `Approximator` 値オブジェクト + cleartext 評価 + 近似器ファクトリ**。**純 cleartext（numpy）。homomorphic 演算なし・スケール問題なし**。
- homomorphic BSGS スロット評価（`eval_mod.evaluate_on_slots`）と conjugation（DEC-9）は **P5b**（別タスク）。
- コアは `desilofhe` を import しない。**`src/polynomial.py`（desilofhe 側 study コード）も import しない**（glboot は自立。numpy の `numpy.polynomial.chebyshev` を使う）。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_functional.py` 等の凍結テスト）を書き換えない。**P5a テストは確定済み契約**。
- `functional.Approximator` dataclass の **フィールド・意味を変えない**（フローズン契約）。本体（factories / `evaluate`）だけ実装。
- **テスト許容誤差を回避するハックを入れない**（達成不能に見えたら止めて報告）。

---

## 1. Gate：P0–P4d が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_functional.py    # 69 passed
```

---

## 2. Task P5a：`functional.evaluate` + 近似器ファクトリ

**完了条件＝`tests/glboot/test_functional.py`（6 件）が緑、既存 69 件が緑（合計 75）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 75 passed
```
スケルトン：`src/glboot/functional.py`（`evaluate` / `mod_reduction_approximator` / `silu_approximator` / `swiglu_approximator`）。`Approximator` dataclass は確定済（変更不可）。

### 2.1 Chebyshev フィットの共通ルール（全ファクトリ共通）
区間 `[a,b]` 上で関数 `f` を degree `d` の Chebyshev で最小二乗フィット：
```python
import numpy as np
from numpy.polynomial import chebyshev as C
def _cheb_fit(f, a, b, degree, n=20000):
    t = np.cos(np.pi*(np.arange(n)+0.5)/n)          # Chebyshev nodes in [-1,1]
    x = 0.5*(b-a)*t + 0.5*(b+a)
    return C.chebfit((2*x-(a+b))/(b-a), f(x), degree)   # coeffs on [a,b]
```
`coeffs` は **実係数**を `tuple(float(c) for c in coeffs)` で `Approximator.coeffs`（長さ degree+1）に格納。

### 2.2 `evaluate(approx, x)`（cleartext 評価 = EvalMod oracle）
- `a,b = approx.interval`。`C.chebval((2*x-(a+b))/(b-a), np.array(approx.coeffs))` を返す（`x` は numpy 配列）。
- `double_angle_steps` は P5a では 0（直接評価）。

### 2.3 ファクトリ
全て `depth_budget = ceil(log2(degree+1)) + double_angle_steps`（`math.ceil`/`math.log2`）, `basis='chebyshev'`。
- **`mod_reduction_approximator(q0, K, degree=49, double_angle_steps=0, eps=0.25)`**：
  `f(x) = (q0/2π) sin(2π x / q0)`、区間 `(-(K+0.5)*q0, (K+0.5)*q0)`。`func_name='mod_reduction'`。
  （DEC-7：arcsine 合成なしの直接近似。`eps` は精度測定用の帯域でファクトリ自体は使わなくてよいが引数は受ける。）
- **`silu_approximator(interval, degree=31)`**：`f(x)=x/(1+e^{-x})`、`func_name='silu'`。
- **`swiglu_approximator(interval, degree=31)`**：ゲート非線形 = SiLU `f(x)=x/(1+e^{-x})`、`func_name='swiglu'`（value path との積は別途）。

### 2.4 精度（Claude Code が実測済・変更しない）
- mod_reduction deg=49 は eps 帯域で `|approx - scaled_sine|` が `~1.9e-10`（log2(1/ε)≈32）。deg を上げると単調に誤差減。
- SiLU deg=31 on (-8,8) は `~1.3e-5`（log2≈16）。

---

## 3. 受け入れテスト（`test_functional.py`）
- `test_mod_reduction_approximator_fields`：fields（func_name/basis/degree/coeffs 長/interval/depth_budget）。
- `test_mod_reduction_precision`：deg=49 で `log2(1/err) > 25`。
- `test_mod_reduction_precision_grows_with_degree`：deg 15<31<49 で誤差単調減。
- `test_silu_approximator` / `test_swiglu_approximator_gate_is_silu`：`log2(1/err) > 12`。
- `test_evaluate_matches_chebval_on_interval`：`evaluate` が区間写像つき `chebval` と一致。

## 4. エスカレーション
- 数式解釈（scaled-sine の定義・区間・depth_budget 式）に及ぶ食い違いは独断で寄せず Claude Code に上げる（DESIGN §11 / RN §5.3 を典拠）。
- 実装ミス（fit/eval の区間写像・係数長）は自分で直す。
- **`Approximator` の契約・`func_name` 文字列・テスト許容誤差は変えない／回避しない。** minimax(Remez) は将来の精度向上（今回は Chebyshev）。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_functional.py`。
- スケルトン：`src/glboot/functional.py`（`Approximator` 確定 + 本体 stub）。
- 既存：`numpy.polynomial.chebyshev`（`chebfit`/`chebval`）。
