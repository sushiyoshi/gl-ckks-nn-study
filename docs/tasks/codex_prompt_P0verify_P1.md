# Codex プロンプト — P0 numpy 検証 → P1（NaiveZiBackend + ring.RingElement）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code、数理レビューは研究者。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- プロジェクト：論文 2026-956「Efficient Bootstrapping in FHE for Matrix Arithmetic」の GL-bootstrapping を Python/numpy・CPU・RNS で実装する研究プロトタイプ。
- 設計文書（必読）：`docs/REFERENCE_NOTES.md`（RN）, `docs/PLAN.md`, `docs/DESIGN.md`, `docs/B1_trace_normalization.md`, `docs/tasks/P0.md`。
- **単一真実源**：軸・involution・符号・点順序は **RN §10**。trace 正規化は **B1**（`Tr_Z=n[Z^0]`, slot=`A B^H` で 1/n なし）。
- **staircase 規律（DEC-2）**：今回は **naive backend のみ**。RNS 多モジュラスや NTT は **持ち込まない**（P7/P8 で別途）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/vectors/*.json`（凍結 ground truth）を書き換えない。
- `src/glboot/oracle.py` / `src/glboot/params.py` の**意味論・確定値を変えない**（バグ疑いは報告）。
- 軸・符号・involution・点順序・trace 正規化を独自に変更しない。
- 論文 Theorem 9 / Corollary 5 の `d4` は `d3` の誤植（C1）。RN を正とし戻さない。

---

## 1. Gate 0：P0 の numpy テストを緑にする（先に必ず実施）

本マシンに numpy が無く、numpy 非依存テスト（16 件）のみ緑確認済み。あなたは numpy 環境で **全 P0 テスト**を緑にする。

```bash
python3 -m venv .glboot_venv && . .glboot_venv/bin/activate
pip install numpy pytest
PYTHONPATH=src pytest tests/glboot/test_params.py tests/glboot/test_rns.py \
                      tests/glboot/test_vectors.py tests/glboot/test_oracle.py -q
```

- 期待：`test_oracle.py`（7 件）含め全緑。
- **もし `test_oracle.py` が `tests/glboot/vectors/toy_a.json`（純 Python で生成した独立 ground truth）と食い違ったら**：
  原因候補（点順序 `ζ^{5^j}`/`η^{γ^ℓ}`、共役の向き、`Tr_Z=n[Z^0]` 正規化、einsum の添字）を切り分けて**報告**。
  `oracle.py` のバグなら最小修正案を添えて Claude Code に上げる（vectors は正・変更不可）。
- このゲートが緑になるまで P1 に進まない（**V1 ゲート = `test_v1_hermitian_gate*` の緑が前提**, DEC-5）。

---

## 2. Task P1：`glboot.ring` + `NaiveZiBackend` を実装

**完了条件＝`tests/glboot/test_ring.py`（8 件）が緑**、かつ P0 全テストが緑のまま（回帰なし）。

### 2.1 実装するファイル
- `src/glboot/ring.py` … `Ring`(enum: R, Rp, Raux) と `RingElement`。
- `src/glboot/backend.py` … `NaiveZiBackend` を実装（現在 `_NotImplementedBackend` のスケルトン。`CoeffBackend` Protocol は変更しない）。

### 2.2 環の意味論（R' = Z[i][X,Y,W]/⟨X^n−i, Y^n−i, Φp(W)⟩）
- `n=4`(toy_a), 軸：X(行, 長さ n), Y(列, 長さ n), W(バッチ, 長さ φ(p)=p−1)。係数は Z[i]（Gaussian 整数）。
- **既約規則**（schoolbook 積の後にこれで縮約）：
  - `X^n = i`（よって `X^{n+r} = i·X^r`）。`X^{-1} = -i·X^{n-1}`。Y も同様。
  - `i^2 = -1`。
  - `Φp(W)`：商環で **`W^p = 1`**、基底 `{1,W,…,W^{p-2}}`、**`W^{p-1} = -(1+W+…+W^{p-2})`**、`W^{-1}=W^{p-1}`。
- **DEC-1（naive 段）**：Z[i] は `(re, im)` で**直持ち**（per-limb ι 分裂は P8 のみ。ここでは使わない）。

### 2.3 公開 API（`test_ring.py` が固定。これに合わせる）
```python
from glboot.ring import RingElement, Ring
from glboot.backend import NaiveZiBackend

backend = NaiveZiBackend(modulus=q)            # q: 単一素数（params.toy_a().primes[0]）
a = RingElement.from_coeffs(coeffs, Ring.Rp, backend)  # coeffs: complex ndarray (n,n,phi)
(a * b).to_coeffs()        # -> complex ndarray, 中心化代表（小さい Gaussian 整数は厳密一致）
a + b
a.conjugate()              # i -> -i（係数の複素共役）
a.substitute(mapping)      # 変数置換（同時適用）
```
- `mapping: dict[str, tuple[str, int]]` = `var -> (target_var, exponent_multiplier)`、**同時置換**。
  - 例 transpose：`{'X':('Y',1), 'Y':('X',1)}`（X^a→Y^a, Y^b→X^b）。
  - 例 rotateX(δ=1)：`{'X':('X',5)}`（X^a→X^{5a}, 5=5^1）。
  - 例 Hermitian の置換部：`{'X':('Y',-1),'Y':('X',-1),'W':('W',-1)}`（`.conjugate()` の後に適用）。
  - 置換の意味：単項式 `X^a Y^b W^d` → ∏(各変数の像)^指数。負指数は §2.2 の逆元で縮約。

### 2.4 `NaiveZiBackend` の責務（CoeffBackend に準拠, DESIGN §3.1）
- `from_coeffs/to_coeffs`：`to_coeffs` は**中心化代表**（全 backend 共通の正準形）。小係数は入力と厳密一致。
- `mul(x,y,ring_spec)`：schoolbook 積 + §2.2 の全既約規則（**ring_spec で R/Rp/Raux を切替**。今回テストは Rp だが R/Raux も同じ規則系で実装しておく）。
- `automorphism(x,mapping,ring_spec)` / `conjugate(x)` / `add/sub` / `centered_rep`。
- 単一モジュラス `q` 上で実装してよい（小係数なので int / object でも可）。**RNS 多モジュラス・NTT は使わない**。

### 2.5 受け入れ（このコマンドが全緑）
```bash
PYTHONPATH=src pytest tests/glboot -q     # P0(23) + P1(test_ring 8) すべて緑
```
- `test_ring.py` の 8 件：積／conjugate／transpose／Hermitian／rotateX が **凍結ベクタ `ring_toy_a.json` と厳密一致**、
  かつ **slot 整合**（`decode(a*b)=decode(a)⊙decode(b)`, RN §1）、中心化往復が小係数で厳密。

---

## 3. エスカレーション

- ベクタと実装が食い違い、原因が**設計/数式の解釈**（軸・符号・involution・点順序・正規化）に及ぶ場合は、
  独断で寄せず **Claude Code に上げる**（RN §10 / B1 を典拠に裁定）。実装ミス（schoolbook/縮約のバグ）は自分で直す。
- `ring_spec` の表現や `RingElement` 内部表現は実装裁量だが、**公開 API（§2.3）と `to_coeffs` の中心化正準形は変えない**。

---

## 4. 参考ファイル
- 生成器（ground truth, 純 Python 独立実装）：`tests/glboot/vectors/gen_vectors.py`, `gen_vectors_p1.py`。
- 凍結ベクタ：`tests/glboot/vectors/toy_a.json`（P0）, `ring_toy_a.json`（P1）。
- 既存スケルトン：`src/glboot/backend.py`（`CoeffBackend` Protocol + `NaiveZiBackend` の NotImplemented 版）。
