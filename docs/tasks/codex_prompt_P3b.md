# Codex プロンプト — P3b（ct-ct 行列乗算, Theorem 9, naive backend）

> このファイルをそのまま Codex に渡す。あなた（Codex）は **実装担当**。設計・正しさの裁定は Claude Code。
> **設計を変えない／数式を簡略化しない。** 曖昧点は実装を止めて Claude Code にエスカレーション。

---

## 0. コンテキスト（最小限）

- 論文 2026-956 GL-bootstrapping の Python/numpy・CPU 実装。設計文書：`docs/REFERENCE_NOTES.md`（RN §2/§3/§10）, `docs/DESIGN.md`（§8）。
- **前提（完了済・緑）**：P0–P3 = 51 件（P3 native ops の ⊛/transpose/hermitian/rotate と `NaiveZiBackend.star` 実装済）。
- **staircase（DEC-2）**：naive backend・単一 `q=params.toy_a().primes[0]` のみ。RNS/NTT は持ち込まない。
- **KS は意味論のみ（DEC-6 i）**：今回も鍵スイッチは実装しない。4 成分暗号文を鍵タプル `(s, s*, s·s*)` で復号して検証する。gadget KS で 's' に戻すのは P7（DEC-6 ii）。
- **単一真実源**：trace 正規化 DEC-3/B1（slot=`A B^H`, 1/n なし）。**C1 ガード：Th.9 の `d4` は `d3` の誤植。4 成分は d0..d3。`d4` 表記へ「修正」しない。**

### 絶対禁止（ガードレール）
- `tests/glboot/**`（凍結テスト・ベクタ）を書き換えない。**P3b テスト（`test_gl_ctct.py`）は確定済み契約**。
- `oracle.py`/`params.py`/`encoding.py`/`ring.py`/`backend.py` の意味論を変えない。
- `rlwe.py` は **既存の `'s'` / `'(s,s2)'` 分岐を変えず、`'(s,s*,ss*)'` 分岐だけ追加**する。
- 軸・符号・involution・trace 正規化を独自に変えない。RN §10 と矛盾しそうなら止めて報告。

---

## 1. Gate：P0–P3 が緑のまま（回帰なし）

```bash
. .glboot_venv/bin/activate
PYTHONPATH=src pytest tests/glboot -q --ignore=tests/glboot/test_gl_ctct.py    # 51 passed
```

---

## 2. Task P3b：`matmul_ct_ct` + `rlwe.decrypt` の `'(s,s*,ss*)'` 分岐

**完了条件＝`tests/glboot/test_gl_ctct.py`（3 件）が緑、既存 51 件が緑（合計 54）**：
```bash
PYTHONPATH=src pytest tests/glboot -q       # 54 passed
```

### 2.1 導出（Claude Code が exact reference で実証済 — そのまま実装）
`ctA=(bA,aA)`, `ctB=(bB,aB)`（ともに `key_type='s'`, `mA=bA+aA·s`, `mB=bB+aB·s`）。
目標 `mA ⊛ mB`（`decode` で `A @ B^H`）。`(bA+aA s) ⊛ (bB+aB s)` を star 核の双線形性で展開：
- ⊛ は **第1引数に R-線形**（`(aA s)⊛w = s·(aA⊛w)`、`s∈R` は `Tr_Z` の外へ）。
- ⊛ は **第2引数が involution**（`u⊛(aB s) = s*·(u⊛aB)`、`s*` は Z 不変で外へ）。
  - **`s*` の定義 = s に Hermitian 自己同型を施した像**（P3 `hermitian()` が秘密鍵に施すのと同一変換）：
    `s_star = sk.s.conjugate().substitute({'X':('Y',-1), 'Y':('X',-1), 'W':('W',-1)})`。
  - ⚠ **論文表記注意（Claude Code が原論文 p.8/9 と数値照合済）**：論文は `s* = s̄(X^-1,Y^-1,W^-1)` と書くが、これは Hermitian `(X,Y)→(Y^-1,X^-1)` の **X↔Y 入替を含む像**の意。**素朴に `X→X^-1` と置換してはならない**（その字義形は数値的に誤り＝err 7430）。`s` は Y 不変なので上記 mapping は `s̄(Y^-1,W^-1)` に等しく、これが正しい操作鍵（err 0.04）。P3 の `test_hermitian`（合格済）と同一の鍵形。

→ **4 成分**（`a.star(b)` は P3 実装済の `RingElement.star`）：
```
d0 = bA.star(bB)      # 鍵なし
d1 = aA.star(bB)      # 鍵 s
d2 = bA.star(aB)      # 鍵 s*  (= s_star)
d3 = aA.star(aB)      # 鍵 s·s*
```
復号：`m = d0 + d1·s + d2·s* + d3·(s·s*)` → `decode(m, Δ²) = A @ B^H`。

### 2.2 `gl_native_ops.matmul_ct_ct(ctA, ctB, ks_keys=None)`
- 両入力 `key_type='s'`（2 成分）を要求（不一致は `ValueError`）。
- `parts=(d0,d1,d2,d3)`（上記）, `key_type='(s,s*,ss*)'`, `level=min(ctA.level, ctB.level)`。
- **KS しない**（`ks_keys` は未使用のまま。P7 で 's' へ戻す）。

### 2.3 `rlwe.decrypt` に `'(s,s*,ss*)'` 分岐を追加
- 4 成分必須（でなければ `ValueError`）。`s=sk.s` から **`s*`（Hermitian 像）を導出**：
  `s_star = sk.s.conjugate().substitute({'X':('Y',-1), 'Y':('X',-1), 'W':('W',-1)})`（`'(s,s2)'` が `s²` を導出するのと同様、鍵は秘密から導出。§2.1 の注意参照）。
- 返り値 `d0 + d1·s + d2·s_star + d3·(s·s_star)`（`RingElement` 演算）。
- 既存 `'s'` / `'(s,s2)'` 分岐は不変。

### 2.4 スケール（変更しない）
`delta=2^10`, `|M|≤1` → 積スケール `Δ²~2^20 < q/2~2^29`。`decode(..., delta**2)`。誤差 `~4e-2` / 信号 `~3`（`atol=0.1`）。テンソル成分 `aA.star(aB)`（一様起因で大）は **mod q（object 整数）で厳密**、float に落とさない。

---

## 3. 受け入れテスト（`test_gl_ctct.py`）
- `test_matmul_ct_ct_structure`：`key_type=='(s,s*,ss*)'` かつ 4 成分。
- `test_matmul_ct_ct_is_A_BH`：`decode(decrypt(res, sk), Δ²) ≈ A@B^H`。
- `test_ctct_matches_ctpt`：同じ平文 `μ=encode(B)` に対し ct-ct と ct-pt（P3）の結果が一致。

## 4. エスカレーション
- テストと食い違い、原因が **数式解釈**（involution の向き・`s*` の置換 `X→Y^-1`・鍵割当 d0..d3・trace 正規化）に及ぶ場合は独断で寄せず Claude Code に上げる（RN §2/§3/§10 を典拠）。
- 実装ミス（成分の取り違え・`s*` 導出・中心化）は自分で直す。
- **公開シグネチャ・`key_type` 文字列 `'(s,s*,ss*)'`・成分順 (d0,d1,d2,d3) は変えない。**

## 5. 参考ファイル
- 契約テスト：`tests/glboot/test_gl_ctct.py`。
- 既存：`src/glboot/gl_native_ops.py`（`matmul_ct_ct` スケルトンに導出をコメント済）, `rlwe.py`（`decrypt`）, `ring.py`（`RingElement.star`）, `oracle.py`（対照用・import 禁止）。
