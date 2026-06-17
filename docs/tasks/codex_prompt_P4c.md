# Codex プロンプト — P4c（CtS W 軸 inverse DFT, Theorem 8, R^aux, φ(p)=n）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：論文 §4.2 W-axis / Theorem 8、`docs/REFERENCE_NOTES.md`（RN §4 R^aux, §5 CtS）, `docs/DESIGN.md`（§9 aux_ops, §12 cts）。
- **前提（完了済・緑）**：P0–P4b = 62 件。`matmul_aux`(P4a, R^aux Tr_U 核), `cts_x_axis`(P4b, X軸), `switch_ideal`(理想KS), `encode_dft_matrix('uX_inv')`, `hermitian`/`star`(P3) 実装済。
- **本タスク P4c = CtS の W 軸 inverse DFT（Theorem 8, R^aux 経由）, φ(p)=n（toy-A）のみ**。**φ(p)≠n 分岐（toy-B の pad / grouping）は P4c-2** に分離（今回は実装しない）。StC は P4d。
- **staircase（DEC-2）**：naive backend・単一 `q`。RNS/NTT は持ち込まない。
- **KS は意味論のみ（DEC-6 i）**：理想 stand-in `switch_ideal`（復号→再暗号化）。gadget KS は P7。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_cts_w.py` 等の凍結テスト）を書き換えない。**P4c テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py` の意味論を変えない（`oracle.*` は **テストのみ** import 可・実装は禁止）。
- 既存の `'s'`/`'(s,s2)'`/`'(s,s*,ss*)'` decrypt 分岐・Rp 版 keygen/encrypt の挙動を変えない（既存 62 件は緑のまま）。
- 軸・符号・involution・点順序を独自に変えない。RN §10 / 論文 §4.2 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P4b が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_cts_w.py    # 62 passed
```

---

## 2. Task P4c：R^aux RLWE 一般化 + R^aux Hermitian + `uW_inv` + `cts_w_axis`

**完了条件＝`tests/glboot/test_cts_w.py`（3 件）が緑、既存 62 件が緑（合計 65）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 65 passed
```

### 2.1 R^aux RLWE への一般化（`rlwe.py`）
秘密 `s∈R=(X,W)` を ring ごとに埋め込む。**X がバッチ軸、W,V が行列軸**（RN §4）。
- **`keygen(par, backend, rng, ring=Ring.Rp)`**：`ring=Ring.Raux` 分岐を実装。係数 `(n,φ,φ)` の **V^0 のみ**（`coeffs[:,:,0]=s(X,W)`）に同じ三値秘密を置く。Rp 分岐は不変。
- **`encrypt(m, sk, par, backend, rng, *, err_bound=1)`**：形状を **`m.ring` から推定**するよう一般化（Rp→`(n,n,φ)`, Raux→`(n,φ,φ)`）。`a` 一様・`e` 小・`b=m−a*sk.s+e`。Rp の挙動は不変（既存テスト緑）。`a*sk.s` は `m.ring` 上の積（`sk.s` は同 ring 埋め込み）。
- `decrypt`/`switch_ideal` は変更不要（`'s'` 分岐・`m.ring` 経由で R^aux でも動く）。

### 2.2 R^aux Hermitian（`gl_native_ops.hermitian`）
- `ring=Ring.Raux` 分岐を追加：両成分に **`.conjugate().substitute({'X':('X',-1), 'W':('V',-1), 'V':('W',-1)})`**（RN §10 / 論文：`(i,X,W,V)→(−i,X^−1,V^−1,W^−1)`）。`key_type='s'`。Rp 分岐は不変。
- 対応復号鍵 `s* = sk.s.conjugate().substitute(同 mapping)`（`s` は V^0 なので `s̄(X^−1,V^−1)`）。

### 2.3 `encoding.encode_dft_matrix('uW_inv', par, delta, backend)` — u_W
- `U_W^{-1}`（`φ×φ`）を **(W,V) スロット**に、**X バッチ全体で一定**に encode（`a(η_j,η_k)=(U_W^{-1})_{jk}`、X は `X^0` のみ）。返り値は **`Ring.Raux`** の `RingElement`。
- 実装：`U_W^{-1}=inv([η^{γ^i·j}])`（`η=exp(2πi/p)`, 点 `η_a=η^{γ^a mod p}`、`encoding._w_points` 流用可）→ `(W,V)` の逆 2D DFT `c2[w,v]=Σ U_W^{-1}[j,k] (U_W^{-1})_{wj}(U_W^{-1})_{vk}` を作り、`coeffs[0,:,:]=c2`（X^0）に置き、`delta` 倍・丸め → `RingElement.from_coeffs(·, Ring.Raux, backend)`。
- `kind` が既知以外は `NotImplementedError`。

### 2.4 `cts.cts_w_axis(ct_ext_v, uW, sk, par, backend, rng)` — Theorem 8（3 ステップ）
入力 `ct_ext_v` は **V パック済**の R^aux 暗号文（`= Σ_j m_j(X,W)·V^j`, `key_type='s'`）。手順（RN §5.2 / 論文 §4.2、理想 KS で実体化）：
1. **R^aux Hermitian + KS**：`ct_h = hermitian(ct_ext_v, ring=Ring.Raux)`。復号鍵は `s* = sk.s.conjugate().substitute({'X':('X',-1),'W':('V',-1),'V':('W',-1)})`。`ct_trw = switch_ideal(ct_h, SecretKey(s=s*), sk, par, backend, rng)`（`s*`→`s` へ）。
   - ⚠ **この KS は正しさに必須**（次の `matmul_aux` は V→U 読み替えを伴い、鍵が `s*`(V依存) のままだと `Tr_U` と非可換）。
2. **matmul_aux with u_W**：`b,a = ct_trw.parts` → `ct_cts_trw = Ciphertext((b.matmul_aux(uW), a.matmul_aux(uW)), level, 's')`（鍵 `s` 不変）。
3. **逆 Hermitian + KS**：手順 1 と同様 `hermitian(·, ring=Ring.Raux)` → `switch_ideal(·, SecretKey(s=s*), sk, …)`。返り値 `key_type='s'`。
- 結果：`decrypt(res, sk)` の各 **V^j 係数 (X,W) スライス**を `decode_xw(·, Δ²)` すると `M_j @ U_W^{-1T}`（Theorem 8、右乗算）。
- `coeff_to_slot` は実装しない（P4c-2/P4d で結線）。

### 2.5 スケール（実証済・変更しない）
`delta=2^8`、`matmul_aux` でスケール `Δ²~2^16`、誤差 `~4e-2`/信号 `~1.0`（`atol=0.1`）。object 整数で計算、float に落とさない。

---

## 3. 受け入れテスト（`test_cts_w.py`）
- `test_keygen_raux_is_v_constant`：Raux 秘密が V^0 のみ・三値。
- `test_encode_dft_matrix_uW_inv`：`uW` が各 X バッチで `U_W^{-1}` を復号。
- `test_cts_w_axis_right_multiplies_uW_inv`：各 V^j 係数が `M_j @ U_W^{-1T}`。

## 4. エスカレーション
- 数式解釈（R^aux Hermitian の向き `W↔V`・`matmul_aux` の V→U 読み替え・Theorem 8 の右乗算 `M A^T`・KS 鍵形）に及ぶ食い違いは独断で寄せず Claude Code に上げる（論文 §4.2 / RN §4-5 を典拠）。
- 実装ミス（添字・鍵・スケール・ring 推定）は自分で直す。
- **公開シグネチャ・手順（Hermitian→KS→matmul_aux→Hermitian→KS）・`key_type` は変えない。** φ(p)≠n 分岐は P4c-2、ここでは扱わない。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_cts_w.py`。
- 既存：`src/glboot/cts.py`（`cts_x_axis` が X 軸の同型手順）, `aux_ops.py`/`backend.matmul_aux`（P4a 核）, `gl_native_ops.py`（`hermitian`）, `rlwe.py`（`keygen`/`encrypt`/`switch_ideal`）, `encoding.py`（`encode_dft_matrix('uX_inv')`/`_w_points`）。
- 参照のみ（実装から import 禁止）：`oracle.py`（`uW_inv`/`encode_xw`/`decode_xw`/`decode_aux`）。
