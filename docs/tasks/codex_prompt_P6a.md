# Codex プロンプト — P6a（ModRaise + q0-level 暗号化, naive モデル）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。典拠：RN §5.1, `docs/DESIGN.md`（§10 mod_raise）。
- **前提（完了済・緑）**：P0–P5c = 80 件。`encrypt`/`decrypt`/`keygen`(P2), `coeff_to_slot`/`slot_to_coeff`(P4), `evaluate_on_slots`(P5c) 実装済。
- **本タスク P6a = bootstrap の入口プリミティブ**：q0-level 暗号化（`encrypt_at`）+ ModRaise（`mod_raise` + `i_norm_stats`）。bootstrap オーケストレータ全体（ModRaise→CtS→EvalMod→StC の結線）は **P6b**。
- **naive モデル**：backend modulus が **大きい Q**（`= primes[0] ~ 2^30`）。q0-level 暗号文は **係数が q0 で中心化**された ct（`q0 << Q`）。ModRaise は「q0 中心化代表を Q で読み直す」＝**構造的にはパススルー**（`b+a*s` を Q で評価すると `m+q0*I`）。RNS 版（base limb から中心化代表を再構成し chain に埋め込む）は P7。
- **staircase（DEC-2）**：naive backend・単一 backend modulus。RNS/NTT は持ち込まない。
- コアは `desilofhe` を import しない。

### 絶対禁止（ガードレール）
- `tests/glboot/**`（`test_mod_raise.py` 等の凍結テスト）を書き換えない。**P6a テストは確定済み契約**。
- `oracle.py`/`params.py`/`ring.py`/`backend.py`/既存 rlwe 演算（`encrypt`/`decrypt`/`keygen`）の意味論を変えない。
- 中心化代表の規約（`[-q0/2, q0/2)`）を勝手に変えない。RN §5.1 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P5c が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_mod_raise.py    # 80 passed
```

---

## 2. Task P6a：`encrypt_at` + `mod_raise` + `i_norm_stats`

**完了条件＝`tests/glboot/test_mod_raise.py`（3 件）が緑、既存 80 件が緑（合計 83）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 83 passed
```
スケルトン：`src/glboot/rlwe.py`（`encrypt_at`）, `src/glboot/mod_raise.py`（`mod_raise`/`i_norm_stats`）。

### 2.1 `rlwe.encrypt_at(m, sk, q0, par, backend, rng, *, err_bound=1)` — q0-level 暗号化
- `a` を **q0 で一様**にサンプル（実部・虚部それぞれ `rng.integers(-(q0//2), q0//2+1)`、形は `m.ring` から推定＝`encrypt` と同様）。`e` は `±err_bound`。
- `b = m - a*s + e` を計算し、**(b,a) 両成分の係数を q0 で中心化**（`[-q0//2, q0//2)`：`r = v % q0; if r >= (q0+1)//2: r -= q0`）。`m`/`a`/`e`/`b` は `RingElement`、最後に b,a の係数を中心化して `RingElement.from_coeffs(..., m.ring, backend)` で作り直す。
- 返り値 `Ciphertext(parts=(b,a), level=par.num_levels, key_type='s')`。`backend.modulus`（=Q）ではなく **q0** で中心化する点が `encrypt` との違い。

### 2.2 `mod_raise.mod_raise(ct, q0, par, backend)` — Q への lift（naive）
- 入力 ct の係数は既に q0 中心化代表。naive では **両成分を q0 で中心化し直して返す**（パススルー）。`Ciphertext(parts=(centered(b), centered(a)), level=ct.level, key_type='s')`。
- 中心化ヘルパは §2.1 と同じ規約。これで `decrypt`（= `b + a*s`、backend は mod Q）が `m + q0*I` を返す。

### 2.3 `mod_raise.i_norm_stats(ct, m, sk, q0)` — ||I|| 計測
- `raw = (ct.parts[0] + ct.parts[1]*sk.s).to_coeffs()`（mod Q 中心化済）。`I = round((raw - m.to_coeffs())/q0)`。
- 返り値 `dict` に少なくとも `"i_norm_inf": int(np.abs(I).max())`。
- 注記コメント：sparse-secret encapsulation 併用時のみ `||I||_inf <~ 1.81*sqrt(h_tilde)`（P7/P9）。dense ternary では大きめになる（正常）。

### 2.4 受け入れ（`test_mod_raise.py`）
- `test_encrypt_at_decrypts_mod_q0`：係数が `|·| <= q0//2`、`centered_q0(b+a*s) == m`。
- `test_mod_raise_reveals_m_plus_q0_I`：`(b+a*s mod Q - m)/q0` が整数、`centered_q0` で m 回復。
- `test_i_norm_stats`：`i_norm_inf` が実測 ||I|| と一致。

## 3. エスカレーション
- 数式解釈（q0 中心化の向き・ModRaise の意味・I の定義）に及ぶ食い違いは独断で寄せず Claude Code に上げる（RN §5.1）。
- 実装ミス（中心化・サンプリング・shape）は自分で直す。
- **公開シグネチャ・中心化規約・naive パススルー方針は変えない。** RNS lift は P7。

## 4. 参考ファイル
- 契約テスト：`tests/glboot/test_mod_raise.py`。
- 既存：`src/glboot/rlwe.py`（`encrypt`/`decrypt`/`keygen` が雛形, `_center_int` 的中心化は backend にもある）, `backend.py`。
- 参照のみ：`oracle.py`（`mod_raise` 参照実装あり）/`encoding.py`（テストで使用）。
