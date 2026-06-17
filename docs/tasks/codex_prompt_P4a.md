# Codex プロンプト — P4a（R^aux Tr_U 行列乗算, Theorem 4, naive backend）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。設計文書：`docs/REFERENCE_NOTES.md`（RN §4 R^aux/Th.4/5）, `docs/DESIGN.md`（§9 aux_ops）。
- **前提（完了済・緑）**：P0–P3b = 54 件。`NaiveZiBackend.star`（X 軸 Tr_Z 核, Rp）実装済。
- **P4 全体の位置づけ**：P4 は CtS/StC（bootstrap の coeff↔slot 変換）。本タスク **P4a** はその W 軸の核 = **R^aux の Tr_U 行列乗算**。後続 P4b(ModRaise+CtS-X)/P4c(CtS-W+φ≠n)/P4d(StC) の土台。
- **staircase（DEC-2）**：naive backend・単一 `q` のみ。RNS/NTT は持ち込まない。
- **正しさ優先（PLAN R4）**：今回は **直接 4 変数トレース**で実装する。**Th.5 の rank-1 O(φ³) 形と Cor.3 の NTT 形 `C̃=Ã B̃^H` は P8 最適化**（今回は実装しない）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（凍結テスト・ベクタ。`aux_toy_a.json` 含む）を書き換えない。**P4a テスト（`test_aux_ops.py`）は確定済み契約**。
- `oracle.py`/`params.py`/`encoding.py`/`rlwe.py`/`ring.py`（`matmul_aux` 委譲は実装済）の意味論を変えない。`backend.py` は **既存メソッドを変えず `matmul_aux` の本体だけ**実装。
- 軸・符号・involution・trace 正規化を独自に変えない。RN §4/§10 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P3b が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_aux_ops.py    # 54 passed
```

---

## 2. Task P4a：`NaiveZiBackend.matmul_aux` + `aux_ops.matmul_aux`

**完了条件＝`tests/glboot/test_aux_ops.py`（4 件）が緑、既存 54 件が緑（合計 58）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 58 passed
```
スケルトン（本体を埋める対象）：`src/glboot/backend.py`（`NaiveZiBackend.matmul_aux`）, `src/glboot/aux_ops.py`（`matmul_aux`）。`ring.py` の `RingElement.matmul_aux`（委譲）は実装済。

### 2.1 環 R^aux と Tr_U（RN §4）
`R^aux = Z[i][X,W,V]/⟨X^n−i, Φp(W), Φp(V)⟩`、係数形 `(n, φ, φ) = (X, W, V)`。
- **X = バッチ軸**（点 `ζ_l`, `l∈[0,n)`）、**W,V = 行列軸**（点 `η_j, η_k`, `j,k∈[0,φ)`）。
- `decode_aux(c)[l,j,k] = Σ_{x,w,v} c[x,w,v] ζ_l^x η_j^w η_k^v`（`oracle.decode_aux`、参照のみ・import 禁止）。

### 2.2 `NaiveZiBackend.matmul_aux(x, y)` — Raux 限定の核
`a .aux b := Tr_U( a(X,W,U) · b̄(X^−1, V^−1, U^−1) )`、**`Tr_U(g) = p·g_0 − Σ_{u=0}^{φ−1} g_u`**（Lemma 2, Φp トレース）。
- `a(X,W,U)`：`a`（X,W,V）の **V 変数を U に読み替える**。
- `b̄(X^−1,V^−1,U^−1)`：`conj(b)` に置換 `X→X^−1, W→V^−1, V→U^−1`（→ (X,V,U) の関数）。
- 積 `a(X,W,U)·b̄(X,V,U)` は (X,W,V,U)。**X は X^n=i 規則で畳み込み**（`a` の X と `b̄` の X^−1 が合わさる）、W は `a` 由来（基底添字）、V は `b̄` 由来（基底添字）、**U を Tr_U で縮約**。Φp 縮約（W^p=1, W^{p-1}=−Σ）は P1 と同規則、i²=−1 も同様。
- **正準形**：`to_coeffs` 同様に中心化（小係数は厳密）。4 変数中間は小さい（n=4, φ=4）ので素直に展開してよい。
- **完全な参照実装が `tests/glboot/vectors/gen_vectors_p4a.py` にある**（pure-python, self-check 付き）。挙動はこれに一致（`aux_toy_a.json` はその出力＝凍結 ground truth）。star（P3）と同型の構造なので既存ヘルパ（`_zi_mul`/`_zi_i_pow`/`_pow_terms`/`_add_coeff`/`_zi_scale`/`centered_rep`）を再利用してよい。

### 2.3 `aux_ops.matmul_aux(a, b, par)`
- `a, b` は `Ring.Raux` の `RingElement`。`a.matmul_aux(b)` を返すだけ（`par` は将来用、未使用で可）。
- `matmul_aux_ntt` は **実装しない**（P8, Cor.3）。スケルトンのまま。

### 2.4 受け入れテスト（`test_aux_ops.py`）
- `test_matmul_aux_matches_frozen_vector`：`aux_toy_a.json` の `matmul_aux_ab` と厳密一致。
- `test_matmul_aux_slot_is_A_BH`：`decode_aux(a.aux b)[l] = A^(l) @ B^(l)H`。
- `test_matmul_aux_via_ringelement_method`：`a.matmul_aux(b)` 経由でも一致。
- `test_matmul_aux_ntt_deferred_to_p8`：NTT 形は `NotImplementedError`（既に緑）。

### 2.5 スケール
テストは小整数係数（`-2..2`）なので中心化往復は厳密。`p=5`, `Tr_U` の `p·g_0` 係数で値は数十倍程度に収まる（単一 `q≈2^30` 内）。float に落とさず object 整数で計算。

---

## 3. エスカレーション
- テストと食い違い、原因が **数式解釈**（V→U の読み替え・involution `X^−1/V^−1/U^−1` の向き・`Tr_U=p·g_0−Σ`・Φp 縮約・X 畳み込み）に及ぶ場合は独断で寄せず Claude Code に上げる（RN §4/§10 を典拠）。
- 実装ミス（添字・縮約・中心化のバグ）は自分で直す。
- **公開シグネチャ・`matmul_aux` の意味論（直接 Tr_U 形）は変えない。** Th.5 rank-1 / NTT 形へ「最適化」しない（P8）。

## 4. 参考ファイル
- 契約テスト：`tests/glboot/test_aux_ops.py`。
- 参照（ground truth 生成器, self-check 付き）：`tests/glboot/vectors/gen_vectors_p4a.py`、凍結：`aux_toy_a.json`。
- 既存実装：`src/glboot/backend.py`（`star` が同型の X 軸核）, `ring.py`, `oracle.py`（`decode_aux` 参照・import 禁止）。
