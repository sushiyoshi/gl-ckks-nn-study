# Codex プロンプト — P4c-2（full CoeffToSlot, X→W 連結 + φ(p)≠n 網羅）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：論文 §4.2、`docs/REFERENCE_NOTES.md`（RN §5）, `docs/DESIGN.md`（§12 cts）。
- **前提（完了済・緑）**：P0–P4c = 64 件。`cts_x_axis`(P4b, X軸), `cts_w_axis`(P4c, W軸, φ=n & φ>n を透過処理), `encode_dft_matrix('uX_inv'/'uW_inv')`, `switch_ideal`(理想KS) 実装済。
- **本タスク P4c-2 = full CtS 組み立て**：`cts_x_axis` → **Y→V 再パック（pad）** → `cts_w_axis`。**φ(p)=n（toy-A）と φ(p)>n（toy-B, PAD 分岐）を網羅**。φ(p)<n grouping は P4c-3（現行 params に該当なし）。StC は P4d。
- **staircase（DEC-2）**：naive backend・単一 `q`。RNS/NTT は持ち込まない。
- **rescale なし（P7）**：中間 rescale が無いため **スケールが複合**する：入力 `Δ` → X軸後 `Δ²` → W軸後 `Δ³`。最終 decode は `Δ³`。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_cts_full.py` 等の凍結テスト）を書き換えない。**P4c-2 テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py`、既存 `cts_x_axis`/`cts_w_axis`/`encode_dft_matrix`/`switch_ideal`/`encrypt`/`decrypt` の意味論を変えない（`oracle.*` は **テストのみ** import 可）。
- 軸・符号・involution・点順序・スケール（Δ³）を独自に変えない。RN §5 / 論文 §4.2 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P4c が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_cts_full.py    # 64 passed
```

---

## 2. Task P4c-2：`cts.coeff_to_slot`

**完了条件＝`tests/glboot/test_cts_full.py`（2 件: toy_a, toy_b）が緑、既存 64 件が緑（合計 66）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 66 passed
```
スケルトン：`src/glboot/cts.py`（`coeff_to_slot`）。

### 2.1 `coeff_to_slot(ct_ext_y, uX, uW, sk, par, backend, rng)`
入力 `ct_ext_y`：Y パック済 Rp 暗号文（`= Σ_j m_j^mr·Y^j`, `key_type='s'`, `sk` は **Rp** 秘密）。`uX`/`uW` は `encode_dft_matrix('uX_inv'/'uW_inv')`。手順：

1. **X 軸**：`ct_x = cts_x_axis(ct_ext_y, uX, sk, par, backend, rng)`（Rp、各 Y^j 係数 = `U_X^{-1} M^{mr(j)}`、スケール `Δ²`）。
2. **Y→V 再パック（R'→R^aux, pad）**：`ct_x` の各成分（Rp 係数 `(n,n,φ)`）を R^aux 係数 `(n,φ,φ)` に並べ替える：
   `aux[x, w, j] = rp[x, j, w]`（**Y 軸 j → V 軸、W 軸はそのまま**）を `j=0..n-1` について行い、**`j=n..φ-1` は 0 で pad**（φ>n の toy-B 用; φ=n では pad なし）。b, a 両成分に適用。`Ring.Raux` の `RingElement` 2 つで `Ciphertext(key_type='s', level=ct_x.level)` を作る。
   - これは係数の並べ替えのみ（秘密不要）。Y^0 秘密 ↔ V^0 秘密が同一 `s(X,W)` なので暗号化は保たれる。
3. **R^aux 秘密の再埋め込み**：`sk`（Rp, s は Y^0）の `s(X,W)`（`= sk.s.to_coeffs()[:,0,:]`）を **R^aux の V^0**（`coeffs[:,:,0]`）に置いた `SecretKey` `sk_ra` を作る。
4. **W 軸**：`ct_w = cts_w_axis(ct_v, uW, sk_ra, par, backend, rng)`（R^aux、各 V^j 係数 = 手順2の行列 `@ U_W^{-1T}`、スケール `Δ³`）。返り値 `ct_w`（`key_type='s'`）。

- 結果：`decrypt(ct_w, sk_ra)` の各 **V^j 係数 (X,W) スライス**（`j=0..n-1`）を `decode_xw(·, Δ³)` すると `U_X^{-1} M^{mr(j)} U_W^{-1T}`（full CtS）。

### 2.2 φ(p)≠n（RN §5 / 論文 §4.2）
- **φ(p)=n（toy-A）**：再パックは V^0..V^{n-1} をちょうど埋める。
- **φ(p)>n（toy-B, n=4,p=7,φ=6）**：V^n..V^{φ-1} を **trivial(0)** で pad。`cts_w_axis` は φ-汎用なので透過的に処理され、V^0..V^{n-1} が正しい結果になる（pad slot は無視）。
- **φ(p)<n**：⌈n/φ⌉ グループ分割（P4c-3、今回は不要・実装しない）。

### 2.3 スケール（実証済・変更しない）
`delta=2^8` → `Δ³=2^24 < q/2~2^29`。最終 `decode_xw(·, delta**3)`。誤差 `~3e-2`/信号 `~0.45`（`atol=1e-1`）。object 整数で計算、float に落とさない。

---

## 3. 受け入れテスト（`test_cts_full.py`）
- `test_coeff_to_slot[toy_a]`（φ=n）/ `test_coeff_to_slot[toy_b]`（φ>n PAD）：各 V^j 係数（j<n）が `U_X^{-1} M^{mr(j)} U_W^{-1T}`（`decode_xw(·,Δ³)`, `atol=1e-1`）。

## 4. エスカレーション
- 数式解釈（Y→V 再パックの軸対応・pad・Δ³ スケール・cross-ring 秘密の V^0 再埋め込み）に及ぶ食い違いは独断で寄せず Claude Code に上げる（論文 §4.2 / RN §5 を典拠）。
- 実装ミス（並べ替え添字・秘密埋め込み・スケール）は自分で直す。
- **公開シグネチャ・手順（X→repack→W）・スケール `Δ³` は変えない。** lazy/4→3 KS 等（Algorithm 1）は P9。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_cts_full.py`。
- 既存：`src/glboot/cts.py`（`cts_x_axis`/`cts_w_axis`）, `rlwe.py`（`encrypt`/`decrypt`/`SecretKey`）, `ring.py`（`Ring.Rp`/`Ring.Raux`）, `encoding.py`。
- 参照のみ（実装から import 禁止）：`oracle.py`（`uX_inv`/`uW_inv`/`encode_xw`/`decode_xw`）。
