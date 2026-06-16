# Codex プロンプト — P2（encoding + RLWE + leveled ops, naive 単一 q）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code、数理レビューは研究者。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- プロジェクト：論文 2026-956「Efficient Bootstrapping in FHE for Matrix Arithmetic」の GL-bootstrapping を Python/numpy・CPU・RNS で実装する研究プロトタイプ。
- 設計文書（必読）：`docs/REFERENCE_NOTES.md`（RN）, `docs/PLAN.md`, `docs/DESIGN.md`（§5 encoding, §6 rlwe, §7 leveled_ops）, `docs/B1_trace_normalization.md`。
- **単一真実源**：点順序 `zeta_j=zeta^{x_gen^j}`（`zeta^n=+i`）, `eta_l=eta^{gamma^l}`、符号・involution は **RN §10**。trace 正規化は **B1**。
- **前提（完了済）**：P0（oracle/params/rns、23 件緑）, P1（`ring.RingElement` + `NaiveZiBackend`、7 件緑）。
- **staircase 規律（DEC-2）**：今回も **naive backend のみ・単一モジュラス `q = params.toy_a().primes[0]`**。RNS 多モジュラスや NTT は **持ち込まない**（P7/P8）。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（凍結された P0/P1/P2 のテスト・ベクタ）を書き換えない。**P2 のテストは Claude Code が確定済みの契約**。
- `src/glboot/oracle.py` / `params.py` / `ring.py` / `backend.py` の意味論・確定値を変えない（バグ疑いは報告）。
- 点順序・符号・involution・trace 正規化・スケール設計を独自に変更しない。
- `encoding.py` から **`oracle` を import しない**（独立 DFT を自前で実装。下記 §2.1）。

---

## 1. Gate：まず P0+P1 が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate        # 無ければ: python3 -m venv .glboot_venv && . .glboot_venv/bin/activate && pip install numpy pytest
PYTHONPATH=src pytest tests/glboot/test_params.py tests/glboot/test_rns.py \
      tests/glboot/test_oracle.py tests/glboot/test_vectors.py tests/glboot/test_ring.py -q
```
- 期待：30 passed。これが崩れる変更はしない。

---

## 2. Task P2：`encoding.py` / `rlwe.py` / `leveled_ops.py` を実装

**完了条件＝以下が全緑、かつ P0/P1 が緑のまま（合計 42 件）**：
```bash
PYTHONPATH=src pytest tests/glboot -q      # P0(23)+P1(7)+P2(12) = 42 passed
```
P2 の 12 件：`test_encoding.py`(4) + `test_rlwe.py`(4) + `test_leveled.py`(4)。
3 ファイルとも現在は `NotImplementedError` のスケルトン。**シグネチャ・dataclass・key_type 文字列は固定**（変更不可）。本体だけ埋める。

### 2.1 `encoding.py`（DESIGN §5）
- `decode(m, par, delta=1.0) -> np.ndarray`：`M[l,j,k] = (1/delta) Σ_{a,b,d} c[a,b,d] ζ_j^a ζ_k^b η_l^d`。`c = m.to_coeffs()`（形 `(n,n,phi)`）。返り値形 `(phi, n, n)`。
- `encode(M, par, delta, backend, ring=Ring.Rp) -> RingElement`：逆 per-axis DFT → `delta` 倍 → 実部/虚部を独立に最近接整数へ丸め → `RingElement.from_coeffs(coeffs, ring, backend)`。
- **点の作り方（自前・oracle を見ない）**：
  - `zeta = exp(2πi/(4n))`, `zeta_j = zeta^{x_gen^j mod 4n}`（`j∈[0,n)`, `x_gen=par.x_gen=5`）。`zeta^n=+i` を満たす（`iota=+I`）。
  - `eta = exp(2πi/p)`, `eta_l = eta^{gamma^l mod p}`（`l∈[0,phi_p)`, `gamma=par.gamma`）。
  - Vandermonde `UX[j,a]=zeta_j^a`（`n×n`）, `UW[l,d]=eta_l^d`（`phi×phi`）。decode は `einsum("abd,ja,kb,ld->ljk", c, UX, UX, UW)/delta`。encode は `UX,UW` の逆行列で逆変換。
  - **これは oracle.py と同じ数式だが、別コードパスで実装する**（P0/P1 の二重実現規律＝テストが「encoding と oracle の一致」を検証する）。
- 受け入れ：`test_encode_matches_oracle` / `test_decode_matches_oracle`（oracle と一致）, `test_encode_decode_roundtrip`（`atol=1e-3`）, `test_encode_yields_gaussian_int_rp_element`。

### 2.2 `rlwe.py`（DESIGN §6, RN §3）
- 単一モジュラス `q = backend.modulus`。全演算は `RingElement`（Rp）と backend に委譲（add/sub/mul は P1 実装をそのまま使用）。
- `keygen(par, backend, rng) -> SecretKey`：
  - 秘密 `s` は **R（Y-定数）**：Rp 係数で **Y 次数 0 のみ** に台を持つ。`s` 係数は三値 `{-1,0,1} + {-1,0,1}i`（実部・虚部それぞれ `rng.integers(-1,2)`）。`sparse=None`。
- `encrypt(m, sk, par, backend, rng, *, err_bound=1) -> Ciphertext`：
  - `a` ← Rp 一様（実部・虚部それぞれ `rng.integers(-(q//2), q//2+1)`、形 `(n,n,phi)`）。
  - `e` ← Rp 小誤差（実部・虚部それぞれ `rng.integers(-err_bound, err_bound+1)`）。
  - `b = m - a*s + e`（`RingElement` 演算。backend が自動で中心化）。返り値 `parts=(b,a)`, `key_type='s'`, `level=par.num_levels`。
- `decrypt(ct, sk) -> RingElement`：`key_type` で鍵形を選択。
  - `'s'`（2 parts）：`parts[0] + parts[1]*s`。
  - `'(s,s2)'`（3 parts）：`parts[0] + parts[1]*s + parts[2]*(s*s)`。
- 受け入れ：`test_secret_is_ternary_and_y_constant`, `test_encrypt_decrypt_roundtrip`(`atol=1e-2`), `test_decrypt_recovers_m_plus_small_noise`（係数差が `±err_bound` 内）, `test_rlwe_relation_b_plus_as`。
- `split_Y`/`pack_Y`/`pack_V`/sparse encapsulation は **実装しない**（P4+）。

### 2.3 `leveled_ops.py`（DESIGN §7, RN §3）
- `add(c0,c1)` / `sub(c0,c1)`：両 `key_type='s'` 前提。`parts` を要素ごとに `+`/`-`（`RingElement` 演算）。`key_type='s'`, `level=min(c0.level,c1.level)`。
- `hadamard(c0,c1) -> Ciphertext`：**relinearize しない**テンソル積。両入力 `'s'`（`(b0,a0)`,`(b1,a1)`）→ 3 parts：
  `(b0*b1, b0*a1 + a0*b1, a0*a1)`、`key_type='(s,s2)'`, `level` は据え置き（rescale しない）。スケールは `Delta^2` になる（呼び手が `Delta^2` で decode）。relin（'s' へ戻す KS）は **P3+**（DEC-6）。
- `rescale(ct)`：**実装しない**。`NotImplementedError`（limb 落とし＝RNS 多 limb、P7）。スケルトンのまま。
- 受け入れ：`test_add_matches_slot_sum`, `test_sub_matches_slot_diff`, `test_hadamard_matches_slot_product`（`Delta=2^11`, `decode(...,Delta**2)`, `atol=5e-2`）, `test_rescale_deferred_to_p7`。

---

## 3. スケール設計（Claude Code が exact-integer 参照で実証済・変更しない）

naive 単一 `q≈2^30`（`q/2≈2^29`）。`encode` 係数や Hadamard テンソル係数が `q/2` を超えないようテストが `delta`/行列振幅を選んでいる：
- enc/dec・add/sub：`delta=2^14`, `|M|≤1` → 係数 `~2^12`、復号誤差 `~1e-3`。
- hadamard：`delta=2^11`, `|M|≤0.5` → 積スケール `Delta^2~2^22`、誤差 `~1e-2`、信号 `~0.3`。
- テンソル成分 `a0*a1`（一様×一様 `~2^60`）は **mod q で厳密**（`NaiveZiBackend` は object 整数）。float に落とさないこと。

---

## 4. エスカレーション
- テストと実装が食い違い、原因が **設計/数式の解釈**（点順序・符号・involution・正規化・鍵形）に及ぶ場合は独断で寄せず Claude Code に上げる（RN §10 / B1 / DESIGN を典拠に裁定）。
- 実装ミス（DFT 転記・schoolbook・中心化のバグ）は自分で直す。
- **公開シグネチャ・dataclass・`key_type` 文字列（`'s'` / `'(s,s2)'`）は変えない**。

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_encoding.py`, `test_rlwe.py`, `test_leveled.py`。
- スケルトン（本体を埋める対象）：`src/glboot/encoding.py`, `rlwe.py`, `leveled_ops.py`。
- 既存実装の参照：`src/glboot/ring.py`, `backend.py`（P1）, `oracle.py`（数式の対照用・import 禁止）。
