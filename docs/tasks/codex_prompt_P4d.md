# Codex プロンプト — P4d（SlotToCoeff = StC, CtS の逆, 順方向 DFT）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：論文 §4.4（StC）、`docs/REFERENCE_NOTES.md`（RN §5.4）, `docs/DESIGN.md`（§12 stc）。
- **前提（完了済・緑）**：P0–P4c-2 = 66 件。`cts_x_axis`/`cts_w_axis`/`coeff_to_slot`(CtS), `encode_dft_matrix('uX_inv'/'uW_inv')`, `switch_ideal` 実装済。
- **本タスク P4d = StC（SlotToCoeff）= CtS の逆**。論文 §4.4：「同じ技法（転置・homomorphic trace）で **W・X 軸に順方向 DFT** を適用、`U_X · M^mod · U_W^T` を計算」。
- **重要**：StC は **CtS と同じ軸パイプライン（`cts_w_axis`/`cts_x_axis`）を再利用**し、**plaintext を順方向 DFT 行列（`U_W`,`U_X`、逆行列でなく vander 自身）に替え、順序を W→X に逆転**するだけ。
- **staircase（DEC-2）**：naive backend・単一 `q`。RNS/NTT は持ち込まない。**rescale なし** → スケールは `Δ→Δ²→Δ³`（最終 decode は `Δ³`）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_stc.py` 等の凍結テスト）を書き換えない。**P4d テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py`、既存 `cts_*`/`encode_dft_matrix('*_inv')`/`switch_ideal`/`encrypt`/`decrypt` の意味論を変えない（`oracle.*` は **テストのみ** import 可）。
- 軸・符号・involution・点順序・スケール（Δ³）を独自に変えない。**テスト許容誤差を係数いじり等で回避しない**（許容値が達成不能に見えたら止めて報告）。RN §5.4 / 論文 §4.4 と矛盾しそうなら報告。

---

## 1. Gate：P0–P4c-2 が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_stc.py    # 66 passed
```

---

## 2. Task P4d：順方向 `encode_dft_matrix('uX'/'uW')` + `stc.slot_to_coeff`

**完了条件＝`tests/glboot/test_stc.py`（3 件: forward_uX, toy_a, toy_b）が緑、既存 66 件が緑（合計 69）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 69 passed
```
スケルトン：`src/glboot/encoding.py`（`encode_dft_matrix` に `'uX'`/`'uW'` 追加）, `src/glboot/stc.py`（`slot_to_coeff`）。

### 2.1 `encode_dft_matrix` に順方向 DFT 行列を追加
- **`'uX'`**（Rp, (X,Y) スロット, W^0）：`U_X = [ζ^{5^i·j}]`（= `_vander(_x_points(par), n)`、**逆行列でなく vander 自身**）を全 W バッチ一定で encode。`'uX_inv'` と同じ作り方で `ux_inv` を `U_X`（vander）に置換するだけ。
- **`'uW'`**（Raux, (W,V) スロット, X^0）：`U_W = [η^{γ^i·j}]`（vander）を encode。`'uW_inv'` と同じ作り方で `uw_inv` を `U_W`（vander）に置換するだけ（**素朴 round、係数いじり禁止**）。
- 既存 `'uX_inv'`/`'uW_inv'` 分岐は不変。

### 2.2 `stc.slot_to_coeff(ct_ext_v, uW, uX, sk, par, backend, rng)`
入力 `ct_ext_v`：V パック済 R^aux 暗号文（`= Σ_j m_j·V^j`, `key_type='s'`, `sk` は **R^aux** 秘密）。`uW`/`uX` は §2.1 の順方向 plaintext。手順（CtS の逆順）：

1. **W 軸（順方向）**：`ct_w = cts_w_axis(ct_ext_v, uW, sk, par, backend, rng)`（R^aux、各 V^j = `M_j @ U_W^T`、スケール `Δ²`）。
2. **V→Y 再パック（R^aux→R'）**：`ct_w` の各成分（Raux 係数 `(n,φ,φ)=(X,W,V)`）を Rp 係数 `(n,n,φ)=(X,Y,W)` へ：`rp[x, j, w] = aux[x, w, j]`（**V 軸 j → Y 軸、W 保持**）を `j=0..n-1` について行う（`coeff_to_slot` の Y→V 再パックの逆）。b, a 両成分。`Ring.Rp` の `Ciphertext(key_type='s', level=ct_w.level)`。
3. **Rp 秘密の再埋め込み**：`sk`（R^aux, s は V^0）の `s(X,W)`（`= sk.s.to_coeffs()[:,:,0]`）を **Rp の Y^0**（`coeffs[:,0,:]`）に置いた `SecretKey` `sk_rp`。
4. **X 軸（順方向）**：`ct_x = cts_x_axis(ct_y, uX, sk_rp, par, backend, rng)`（Rp、各 Y^j = `U_X @ (手順1の行列)`、スケール `Δ³`）。返り値 `ct_x`（`key_type='s'`）。

- 結果：`decrypt(ct_x, sk_rp)` の各 **Y^j 係数 (X,W) スライス**（`j=0..n-1`）を `decode_xw(·, Δ³)` すると `U_X @ M_j @ U_W^T`（順方向 DFT）。

### 2.3 スケール（実証済・変更しない）
`delta=2^9`（順方向 DFT は成分 O(1) で信号が大きく `~10`；`Δ³=2^27 < q/2~2^29`。`delta=2^10` は `Δ³=2^30` で wrap するので不可）。最終 `decode_xw(·, delta**3)`。誤差 `~0.2`（`atol=5e-1`）。object 整数で計算、float に落とさない。

---

## 3. 受け入れテスト（`test_stc.py`）
- `test_encode_dft_matrix_forward_uX`：`uX` が各バッチで `U_X`（vander）を復号（`atol=2e-2`）。
- `test_slot_to_coeff[toy_a]`（φ=n）/ `[toy_b]`（φ>n PAD）：各 Y^j 係数（j<n）が `U_X @ M_j @ U_W^T`（`decode_xw(·,Δ³)`, `atol=5e-1`）。

## 4. エスカレーション
- 数式解釈（順方向 vs 逆 DFT・W→X 逆順・V→Y 再パック・cross-ring 秘密の Y^0 再埋め込み・Δ³ スケール）に及ぶ食い違いは独断で寄せず Claude Code に上げる（論文 §4.4 / RN §5.4 を典拠）。
- 実装ミス（並べ替え添字・秘密埋め込み・スケール）は自分で直す。
- **公開シグネチャ・手順（W→repack→X）・スケール `Δ³`・テスト許容誤差は変えない／回避しない。**

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_stc.py`。
- 既存：`src/glboot/cts.py`（`coeff_to_slot` が逆方向の同型手順 = 良い雛形）, `cts_x_axis`/`cts_w_axis`, `encoding.py`（`encode_dft_matrix('uX_inv'/'uW_inv')`）, `rlwe.py`。
- 参照のみ（実装から import 禁止）：`oracle.py`（`x_points`/`w_points`/`_vander`/`encode_xw`/`decode_xw`/`decode`）。
