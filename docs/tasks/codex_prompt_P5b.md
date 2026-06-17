# Codex プロンプト — P5b（homomorphic 複素共役 = involution, DEC-9）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：`docs/REFERENCE_NOTES.md`（RN §5.3, §10）, `docs/DESIGN.md`（§8）, `docs/PLAN.md`（DEC-9）。
- **前提（完了済・緑）**：P0–P5a = 75 件。`hermitian`(P3, 同型の自己同型実装), `RingElement.conjugate`/`substitute`(P1) 実装済。
- **本タスク P5b = homomorphic 複素共役（DEC-9）= involution `*`**。EvalMod（scaled-sine）が複素スロットの実部/虚部抽出に使う（RN §5.3）。
- **DEC-9 の核心**：素の `i↦−i`（係数共役のみ）は `Z[i][X]/⟨X^n−i⟩` の環自己同型でない（`φ(X^n−i)=X^n+i≠0`）。**反転を伴わせて初めて well-defined**：involution `*` = `conj-coeffs` + `(X→X^{-1}, Y→Y^{-1}, W→W^{-1})`（`φ(X^n−i)=X^{-n}+i=0`）。これが **スロット単位の複素共役** を与える（`decode(m*) = conj(M)`）。
- homomorphic 多項式スロット評価 `eval_mod.evaluate_on_slots` は **P5c**（別タスク）。
- **staircase（DEC-2）**：naive backend・単一 `q`。RNS/NTT は持ち込まない。**KS は意味論のみ（DEC-6 i）**：変換後鍵で復号検証。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_conjugate.py` 等の凍結テスト）を書き換えない。**P5b テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py`/既存 `gl_native_ops` の他演算を変えない。
- 軸・符号・involution を独自に変えない。RN §10 / DEC-9 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P5a が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_conjugate.py    # 75 passed
```

---

## 2. Task P5b：`gl_native_ops.conjugate`

**完了条件＝`tests/glboot/test_conjugate.py`（2 件）が緑、既存 75 件が緑（合計 77）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 77 passed
```
スケルトン：`src/glboot/gl_native_ops.py`（`conjugate`）。現在 `NotImplementedError`。

### 2.1 `conjugate(ct)` — involution `*`
- 両成分（`ct.parts`）に **`.conjugate().substitute({'X':('X',-1), 'Y':('Y',-1), 'W':('W',-1)})`** を適用（= `hermitian` と同じ枠組みだが、X↔Y の入替なしで各軸を自身の逆へ）。
- `key_type='s'`、`level=ct.level`。`_require_s`/`_map_parts` を流用してよい（`_map_parts(ct, lambda p: p.conjugate().substitute(INV))`）。
- 対応復号鍵 `s* = sk.s.conjugate().substitute(同 INV)`（テストが構成）。

### 2.2 受け入れ（`test_conjugate.py`）
- `test_conjugate_conjugates_slots`：`decrypt(conjugate(ct), SecretKey(s=involution(s)))` を decode すると `conj(M)`（`atol=1e-2`）。
- `test_conjugate_is_involution_on_plaintext`：plaintext で involution を 2 回かけると恒等（既に緑）。

### 2.3 スケール
自己同型のみ（乗算なし）→ スケール不変。`delta=2^14`、誤差 `~1e-3`。

---

## 3. エスカレーション
- 数式解釈（involution の軸・符号、bare i↦−i との違い、鍵形 s*）に及ぶ食い違いは独断で寄せず Claude Code に上げる（RN §10 / DEC-9 を典拠）。
- 実装ミス（mapping・鍵）は自分で直す。
- **公開シグネチャ・involution の定義（X→X^{-1},Y→Y^{-1},W→W^{-1} + conj）は変えない。**

## 4. 参考ファイル
- 契約テスト：`tests/glboot/test_conjugate.py`。
- 既存：`src/glboot/gl_native_ops.py`（`hermitian` が同型の雛形, `_map_parts`/`_require_s`）, `ring.py`（`conjugate`/`substitute`）, `rlwe.py`（`SecretKey`/`decrypt`）。
- 参照のみ：`oracle.py`/`encoding.py`（テストで使用）。
