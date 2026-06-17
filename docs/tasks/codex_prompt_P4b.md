# Codex プロンプト — P4b（CtS X 軸 inverse DFT, Theorem 7, naive backend）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。設計文書：`docs/REFERENCE_NOTES.md`, `docs/DESIGN.md`（§5 encoding, §12 cts）。論文 §4.2 / Theorem 7 が本タスクの典拠。
- **前提（完了済・緑）**：P0–P4a = 58 件。`star`(P3, ct-pt 核), `hermitian`/`matmul_ct_pt`(P3), `matmul_aux`(P4a) 実装済。
- **P4 全体**：CtS/StC（coeff↔slot 変換）。本タスク **P4b = CtS の X 軸 inverse DFT（Theorem 7）**。W 軸（Th.8, R^aux）は P4c、StC は P4d、ModRaise/bootstrap 結線は後段。
- **staircase（DEC-2）**：naive backend・単一 `q`。RNS/NTT は持ち込まない。
- **KS は意味論のみ（DEC-6 i）**：本タスクの key switching は **理想 stand-in**（秘密で復号→別鍵で再暗号化）で実体化する。gadget/digit KS（switch_small/big, RLWE'/⊙）は **P7**（DEC-6 ii）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_cts_x.py` 等の凍結テスト）を書き換えない。**P4b テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py` の意味論を変えない（`oracle.encode_xw`/`decode_xw`/`uX_inv`/`decode`/`encode` は参照のみ・**`oracle` を import してよいのはテストだけ。実装は import 禁止**）。
- 軸・符号・involution・点順序を独自に変えない。RN §10 / 論文 §4.2 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P4a が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_cts_x.py    # 58 passed
```

---

## 2. Task P4b：`switch_ideal` + `encode_dft_matrix('uX_inv')` + `cts_x_axis`

**完了条件＝`tests/glboot/test_cts_x.py`（5 件）が緑、既存 58 件が緑（合計 63）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 63 passed
```
スケルトン（本体を埋める対象）：`src/glboot/rlwe.py`（`switch_ideal`）, `src/glboot/encoding.py`（`encode_dft_matrix`）, `src/glboot/cts.py`（`cts_x_axis`）。

### 2.1 `rlwe.switch_ideal(ct, sk_src, sk_dst, par, backend, rng)` — 理想 KS stand-in
- `m = decrypt(ct, sk_src)`（`ct.key_type` は `'s'` 前提・2 成分）→ `encrypt(m, sk_dst, par, backend, rng)` を返す。
- メッセージ不変・復号鍵形を `sk_src`→`sk_dst` に変える。**非準同型（秘密を使う）**だが naive correctness の stand-in（gadget KS は P7）。

### 2.2 `encoding.encode_dft_matrix('uX_inv', par, delta, backend)` — u_X
- `U_X^{-1}`（`n×n`）を **(X,Y) スロット**に、**W バッチ全体で一定**に encode（`a(ζ_j,ζ_k)=(U_X^{-1})_{jk}`、W は `W^0` のみ）。
- 実装：`U_X^{-1} = inv([ζ^{5^i·j}])` を作り（`ζ=exp(2πi/4n)`, 点 `ζ_a=ζ^{5^a mod 4n}`、`encoding._x_points` を流用可）、`M[l,j,k]=U_X^{-1}[j,k]`（全 `l` 共通）の `(phi,n,n)` を作って `encode(M, par, delta, backend)` を返すだけでよい（バッチ一定 → W^0 に集約）。
- `kind` が `'uX_inv'` 以外は `NotImplementedError`（'uW_inv' 等は後続フェーズ）。

### 2.3 `cts.cts_x_axis(ct_ext_y, uX, sk, par, backend, rng)` — Theorem 7（3 ステップ）
入力 `ct_ext_y` は **Y パック済**の R' 暗号文（`= Σ_j m_j(X,W)·Y^j`, `key_type='s'`）。`uX` は §2.2 の plaintext。
手順（RN §5.2 / 論文 §4.2、**理想 KS で実体化**）：
1. **Hermitian 転置 + KS**：`ct_h = hermitian(ct_ext_y)`（`gl_native_ops.hermitian`：両成分 `.conjugate().substitute({'X':('Y',-1),'Y':('X',-1),'W':('W',-1)})`）。この時点の復号鍵は `s* = sk.s.conjugate().substitute(同 mapping)`。
   `ct_trx = switch_ideal(ct_h, SecretKey(s=s*), sk, par, backend, rng)`（`s*`→`s(X,W)` へ理想 KS）。
   - ⚠ **この KS は正しさに必須**：次の star は Y→Z 読み替えを行うため、鍵が `s*`（Y 依存）のままだと `Tr_Z` と非可換になり破綻する。`s(X,W)`（Z 非依存）に戻して初めて star が成立。
2. **star with u_X**：`b,a = ct_trx.parts` → `ct_cts_trx = Ciphertext((b.star(uX), a.star(uX)), level, 's')`（= `matmul_ct_pt` と同型、鍵 `s` 不変）。
3. **Hermitian 転置で戻す + KS**：手順 1 と同様に `hermitian` → `switch_ideal(·, SecretKey(s=s*), sk, ...)`。返り値の `key_type='s'`。
- 結果：`decrypt(res, sk)` の各 **Y^j 係数 (X,W) スライス**を `decode_xw(·, Δ²)` すると `U_X^{-1} @ M_j`（Theorem 7、左乗算）。
- `cts_w_axis`/`coeff_to_slot` は **実装しない**（P4c）。スケルトンのまま。

### 2.4 スケール（Claude Code が実証済・変更しない）
`delta=2^8`。star でスケールは `Δ²~2^16`、`U_X^{-1}` 成分 `O(1/n)`、行列 `O(1)` → 復号後 `decode_xw(·,Δ²)` で `U_X^{-1}M_j`（誤差 `~3e-2`/信号 `~0.9`, `atol=0.1`）。object 整数で計算、float に落とさない。

---

## 3. 受け入れテスト（`test_cts_x.py`）
- `test_switch_ideal_preserves_message`：別鍵へ KS してメッセージ不変。
- `test_encode_dft_matrix_uX_inv`：`uX` が各バッチで `U_X^{-1}` を復号。
- `test_cts_x_axis_left_multiplies_uX_inv`：各 Y^j 係数が `U_X^{-1} M_j`。
- `test_cts_w_axis_deferred_to_p4c`：`NotImplementedError`（既に緑）。

## 4. エスカレーション
- テストと食い違い、原因が **数式解釈**（Hermitian の向き・KS の鍵形・star の Y→Z 読み替え・Y^j パック/抽出・Theorem 7 の左乗算）に及ぶ場合は独断で寄せず Claude Code に上げる（論文 §4.2 / RN §5 を典拠）。
- 実装ミス（添字・鍵・スケール）は自分で直す。
- **公開シグネチャ・手順（Hermitian→KS→star→Hermitian→KS）・`key_type` は変えない。** lazy KS / 4→3 KS 等の最適化（Algorithm 1）は P9、ここでは入れない。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_cts_x.py`。
- 既存：`src/glboot/gl_native_ops.py`（`hermitian`/`matmul_ct_pt`）, `rlwe.py`（`encrypt`/`decrypt`/`keygen`/`SecretKey`）, `encoding.py`（`encode`/`_x_points`）, `ring.py`（`RingElement.star`）。
- 参照のみ（実装から import 禁止）：`oracle.py`（`uX_inv`/`encode_xw`/`decode_xw`）。
