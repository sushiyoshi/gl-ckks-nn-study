# PLAN — GL-bootstrapping 研究プロトタイプ 実装計画書

> 役割分担：**Claude Code = アーキテクト/司令塔**、**Codex = 実装**、**研究者 = 数理/研究的レビュー**。
> 本書は実装着手前のレビュー対象。承認後に Phase 0 から実装に入る。
> 関連文書：`docs/REFERENCE_NOTES.md`（論文要約）, `docs/DESIGN.md`（モジュール/インターフェース仕様）。
> 優先順位：**正しさ → 拡張性 → 効率**。Phase 7 まで最適化を持ち込まない。

---

## 1. アーキテクチャ決定

### 1.0 確定事項（前提）
実装スタックは **Python 3 + numpy(数値) + SymPy(記号検証)、CPU 単一マシン、最初から RNS** で確定（GPU/CUDA/C++ なし）。
これは事実上 **(C) 自前研究プロトタイプ**の採用を意味する。(A) desilofhe-on-top / (B) liberate-fhe はいずれも GPU/CUDA ライブラリ内部に踏み込む話で、numpy/CPU 方針と整合しない。よって本書で確定するのは以下の **3 点**。

### 1.1 決定 D1：出発点 — `gl-ckks-nn-study` 流用か新規 scaffold か
**決定：新規 scaffold（`src/glboot/` 新パッケージ）を立てる。既存資産は限定的に流用。**

- 既存リポジトリ（本リポジトリ）は **desilofhe.GLEngine の高レベル API を呼ぶ層**（`src/fhe_gl.py`, `src/gl_layout.py`, `src/gl_*`）であり、生 RLWE・ModRaise・R^aux を持たない。bootstrap の核は注入不可（`REFERENCE_NOTES.md` §9）。よって**コアは再利用できない**。
- **流用できるもの（限定）**：
  - `src/polynomial.py` … 多項式近似ユーティリティ（power/Chebyshev fit, Horner 評価）。EvalMod 近似器・functional hook の **plaintext 近似設計**に転用可（`approximator` 値オブジェクトの係数源）。
  - `src/logging_utils.py`, `src/metrics.py`, `src/precision_audit.py` … 計測/ログ/精度監査の枠組み。テストハーネスに転用可。
  - `scripts/05_check_gl_capabilities.py`, `scripts/20_probe_ckks_matrix_api.py` … desilofhe を**オラクルとして併用**する際の API プローブ雛形。
- **流用しないもの**：`gl_block_*`, `gl_encrypted_weight.py`, `gl_generic_mlp.py`, `gl_ffn_sublayer.py` 等の desilofhe 依存層（threat model も目的も異なる）。
- 新パッケージは **`desilofhe` を import しない**（コア非依存）。desilofhe はテスト/ベンチの optional extra に隔離。

### 1.2 決定 D2：desilofhe CKKS をオラクル併用するか
**決定：optional 併用（コア依存にはしない）。**

- 用途は 2 つに限定：(1) **EvalMod 精度の外部基準**（`evaluate_chebyshev_polynomial` / CKKS `bootstrap` の mod 縮約と突き合わせ）、(2) 近似多項式設計の参照。
- M2 mac では CUDA wheel が動かない可能性が高い → **「desilofhe が import できなければ該当テストを skip」**とし、CI/通常開発は cleartext オラクルのみで完結させる。**要検証**：CPU モードでの desilofhe 可用性（Phase 4 開始時に `scripts/` プローブで確認）。
- 第一級のオラクルはあくまで **numpy/SymPy cleartext オラクル**（§4, `DESIGN.md` の `oracle`）。

### 1.3 決定 D3：RNS とモジュラス選択の具体
**決定：最初から RNS。係数は limb ごとの numpy int64 配列。**

- **モジュラスチェーン** `Q = Π_{i=0}^{L} q_i`。各 `q_i` は NTT-friendly な **~28–30bit 素数**で、条件 **`q_i ≡ 1 (mod 4np)`** を満たす（`Z_{q_i}` に原始 4n 乗根 & p 乗根が存在 = Lemma 5 / NTT の根構造）。
- **limb 幅と int64 オーバーフロー**：積 `a·b` を一旦 64bit で持つには `q_i < 2^31.5 ≈ 3.0e9` が必要（`(q-1)^2 < 2^63`）。安全側に **`q_i < 2^30`** を採用。剰余は **Barrett reduction**（numpy ベクトル化しやすい）を第一候補、必要なら Montgomery。中間積は `np.int64`、桁あふれ回避のため**積の直後に必ず reduce**。
- **limb 数**：toy（後述）では `L+1 = 3–5`、Table 1 では `log2 Q≈748 / 30 ≈ 25 limb`、KS 用 `P` で `QP≈868 → +4 limb`。
- **scaling factor** `Δ ≈ q_i`（CKKS 流）。**rescale = 末尾 limb 除去 + 残り基底への補正**（RNS rescale）。
- **base ring 抽出**（ModRaise の中心化代表, ct 分割の `[Y^j]`）は **CRT 再構成 → 中心化 → 必要 limb へ再分解**で実装。toy では Python int で厳密に、本番は限定 limb 群で行う。
- **NTT**：2 冪軸（X,Y）は基数 2 NTT。`Φp` 軸（W,V, φ(p)=p−1 が偶数だが素数長 p の巡回が要る）は **Rader's FFT**（p−1 の 2 冪分解が綺麗なら基数 2、そうでなければ Bluestein）。`p=257 → p−1=256=2^8` で Rader 内部が綺麗な 2 冪 → 第一候補は Rader。

### 1.4 棄却案と理由（記録）
- **(A) desilofhe GLEngine 上に実装**：GL 用 `mod_raise`/生 RLWE/KS 露出が無く、bootstrap の核（q→Q lift, q0I 除去, R^aux）を注入できない。閉源 wheel で回避策も限定。→ **ブロッカー**。
- **(B) liberate-fhe 基盤**：GL スキーム自体が無く CKKS 主体。GL leveled 層を自前実装する必要があり、かつ CUDA 前提。CPU/numpy 方針と不整合。→ 不採用。
- **将来移行余地**：desilofhe 側に GL bootstrap が載れば、本プロトタイプの cleartext オラクル/テストベクタを回帰テストとして再利用可能。

### 1.5 決定 D4：二層 backend（DEC-2）— correctness と performance の分離
**決定：`CoeffBackend` 抽象を導入し `RingElement` を backend でパラメタ化。staircase で段階差し替え。**

- staircase：**naive(単一 q, schoolbook, Z[i] 直持ち) → RNS(多 q, schoolbook) → RNS+NTT**。
  各段で変える変数を **1 個に絞る**（数式バグと RNS/NTT 最適化バグを混ぜない）。
- **M2（P6）まで RNS も NTT も登場しない**。数式の正しさ（Th.6/7/8・CtS/StC・e2e）を naive で完全に固めてから内部実装を差し替える。
- 3 backend は **同一の `to_coeffs`（中心化代表）・同一の環意味論**を返す。cross-backend テストが差し替え正しさの単一基準（`DESIGN.md` §3）。
- B1（trace 正規化, DEC-3）と B3（level 予算, DEC-4）は **backend 非依存** → P0–P1 で確定。B2（Z[i] の (b) 分裂, DEC-1）は **P8 で具体化**（NTT 段のみ）。

### 1.6 決定 D5：key switching の分解（DEC-6）
**決定：鍵形の意味論検証（P3）と gadget/digit KS 本実装（P7）を分離。**

- **(i) 鍵形の意味論的正しさ**（transpose→鍵 `s(Y,W)`、Hermitian→`s*`）は **P3 で「変換後の鍵で直接復号して検証」**。
  例：`decrypt(transpose(ct), key=s(Y,W)) == trans(m)`。これで P3 が「KS 全実装」で過重にならない。
- **(ii) ノイズ効率的な gadget/digit 分解の KS-back**（RLWE'/⊙, Switch_small/big）は **P7（Track B）**へ。
- この分離により、leveled GL の数式正しさ（M1=P3）を KS ノイズ工学と切り離して先に確定できる。

---

## 2. モジュール構成（要約）

詳細インターフェースは `DESIGN.md`。依存は上から下へ（下が土台）。

```
functional   testing/oracle        ← 研究フック / 検証
bootstrap (orchestrator)           ← ModRaise→CtS→EvalMod→StC 結線
cts   stc   eval_mod   mod_raise   ← bootstrap 4 ステップ
gl_native_ops      aux_ops         ← trace 行列乗算/transpose/rotation/KS, R^aux
leveled_ops                        ← add/sub/Hadamard/rescale
rlwe (encrypt/decrypt/keygen)
encoding (encode/decode, Δ)
ntt (基数2 + Rader/Bluestein)
ring (R / R' / R^aux 多項式演算)
rns (limb int64, Barrett, CRT, prime gen)   params
```

| モジュール | 責務 |
|---|---|
| `params` | n,p,φ(p), modulus chain {q_i}, Δ, h, h̃, P, Q, QP, 点順序（5, γ）。toy/本番プリセット。 |
| `rns` | NTT-friendly 素数生成（`≡1 mod 4np`, `<2^30`）, Barrett reduce, CRT 再構成/分解, base extension。 |
| `ring` | R/R'/R^aux の多変数多項式表現と積・定義関係縮約（`X^n−i`, `Φp`）。involution/置換。 |
| `ntt` | 基数 2 NTT/INTT（X,Y 軸）, Rader/Bluestein（W,V 軸）, 点ごと積。 |
| `encoding` | canonical embedding decode `τ`, encode `round(Δ·τ^{-1})`, Δ 管理。 |
| `rlwe` | keygen（χ_key, χ_err, sparse s'）, encrypt/decrypt, ct 分割 `[Y^j]`。 |
| `leveled_ops` | add/sub, Hadamard, rescale。 |
| `gl_native_ops` | ct-pt/ct-ct trace 行列乗算, transpose, Hermitian, rotation, Switch_small/big, RLWE'/⊙。 |
| `aux_ops` | R^aux 上 Tr_U 行列乗算（Th.4/5, rank-1 補正）, R^aux Hermitian。 |
| `mod_raise` | 中心化代表で q→Q(P) lift, `‖I‖∞` 計測。 |
| `eval_mod` | `evaluate_on_slots(ct, approximator)`（mod 縮約はその 1 インスタンス）, BSGS + double-angle。 |
| `cts` | CtS：X 軸（Th.7）→ W 軸（Th.8, φ(p)≠n 3 ケース）。 |
| `stc` | StC：CtS の逆。 |
| `bootstrap` | 4 ステップ結線, Algorithm 1 最適化版, level/key 管理。 |
| `functional` | `Approximator` 値オブジェクト（basis, degree, interval, coeffs, double-angle段数, depth/range メタ）, SiLU/SwiGLU 近似器。 |
| `oracle` | cleartext 参照（numpy/SymPy）：GL encode/decode, trace, DFT, 各演算 ground truth。 |
| `testing` | テストハーネス, 参照テストベクタ生成, ノイズ/精度回帰。 |

---

## 3. フェーズ別ロードマップと受け入れ基準（改訂版 = DEC 反映）

各フェーズは toy（n=4,p=5）で復号検証が通ってから本番（**縮小設定**, §7 R2/C4）へ。全 homomorphic テストは `decrypt → oracle.assert_close`。フェーズ飛ばし禁止。

| Phase | backend | 内容 | 受け入れ基準 |
|---|---|---|---|
| **P0** | — | cleartext oracle, `params`(γ, 素数集合, ι 符号), **B1 trace 正規化**, **B3 level 予算表** | **V1（i↦−i 込み Hermitian で `Tr_Z(f(Z⁻¹))=Tr_Z(f(Z))`）緑 = go/no-go ゲート**。`encode∘decode=id`。点順序・ι 符号の一致テスト。CRT 往復=id |
| **P1** | Naive | `CoeffBackend` IF 確定, `NaiveZiBackend`(単一 q, schoolbook, NTT なし), `ring` 演算 | 多項式積が定義関係を尊重。`automorphism`/`conjugate` が記号 oracle と一致 |
| **P2** | Naive | encode/decode, toy encrypt/decrypt, leveled ops | enc→dec 誤差が想定ノイズ内。Hadamard/add がスロット演算と一致 |
| **P3** | Naive | GL native ops（NTT なし）。**KS は意味論のみ = 変換後鍵で復号検証（DEC-6 i）**, gadget KS は P7 へ | `decrypt(ct_A ⊛ B) ≈ A B^H`（Th.1/2, **DEC-3 正規化**）。transpose/Hermitian/rotation が対応 slot 変換 |
| **P4** | Naive | CtS/StC（**EvalMod なし**, transpose trick）, R^aux 行列演算(Th.4/5) | `decrypt(CtS(ct)) = U_X^{-1} M^{mr} U_W^{-1T}`。φ(p)≠n 分岐(pad/grouping)を toy-B で網羅 |
| **P5** | Naive | EvalMod 単体 + **Approximator 注入 IF 確定（DEC-7/8）**, conjugation key | BSGS 多項式評価 = numpy cleartext 評価。`log2 ε^-1` 計測。mod_reduction が Approximator の 1 インスタンス |
| **P6 (=M2a)** | Naive | **bootstrap 構造 checkpoint**（DEC-10）：`bootstrap.py` で ModRaise→CtS→EvalMod→StC を結線し、**各段境界の契約を decrypt-checkpoint で凍結**（scale 簿記 ModRaise後CtS=Δ²/StC、Rp↔Raux repack、V/Y 抽出、鍵再埋め込み）。genuine な full-precision refresh は **naive 単一 Q では不可**（DEC-10 のスケール圧迫）→ M2b へ | 各 step の中間が decrypt で期待値（ModRaise=`m+q0I`, CtS slots=coeffs, EvalMod が q0I 除去, StC 構造）。scale/range probe 数値を regression 固定（P7 entry criteria）|
| **P7 (=M2b)** | RNS | **P7 冒頭に oracle checkpoint を置いてから** `RnsSchoolbookBackend` 差し替え, **gadget/digit KS 本実装（DEC-6 ii）**, ModRaise/rescale の RNS 化。**genuine e2e bootstrap はここで達成** | **cross-backend：P1–P6 全テストが差し替え後も緑**。CRT 往復=id, `‖I‖∞ ≲ 1.81√h̃`。**genuine bootstrap(ct) が同一平文を回復（M2b）** |
| **P8** | NTT | `RnsNttBackend`（**DEC-1 (b)**：radix-2 i-twist + Rader/Bluestein） | 素数長 NTT = naive DFT 完全一致。Cor.3 `C̃=Ã B̃^H`。cross-backend で P1–P7 緑 |
| **P9** | NTT | Algorithm 1 最適化（4→3 KS, lazy KS, ModRaise→QP, sparse-secret）+ **functional demo（SiLU/SwiGLU e2e 1 本）** | 機能不変（P6 テスト緑）かつ KS 回数/level/時間が減。f=SiLU/SwiGLU が depth/range 予算内で e2e 動作 |

マイルストーン：**M1 = P3（naive で leveled GL が暗号文で動く）**、**M2 = bootstrap（DEC-10 で分割）：M2a = P6（naive 構造 checkpoint）/ M2b = P7（RNS+real rescale/gadget KS で genuine e2e）**、**M3 = P8（RNS+NTT backend で同一テスト緑）**、**M4 = P9（functional bootstrap の入口）**。
> **M2 再定義の根拠（DEC-10）**：naive 単一 Q では bootstrap の full-precision e2e が**本質的に通らない**（grid 探索 q0∈{64..16384},Δ∈{2..256},K∈{2..64} で範囲内 197 件中 recover_err<0.25 が **0 件**）。genuine bootstrap は rescale（P7, RNS 多 limb）が CtS/StC のスケール膨張を吸収して初めて成立。

> 設計含意：**M2 までは RNS も NTT も登場しない**。B1/B3 は P0–P1 で確定（backend 非依存）、B2（Z[i] 分裂）は P8 で具体化。

---

## 4. テスト戦略（詳細は §7 of prompt / `DESIGN.md`）

1. **cleartext 参照オラクル第一主義**：全準同型演算は「実行→復号→oracle 比較」。Phase 0 で最優先実装。
2. **代数恒等式の単体テスト**（SymPy 記号 + numpy 数値）：
   - Trace と復号の可換（Th.6）, `Ψ_{X,W}(c)=AM` / `MA^T`（Th.7/8）, `C̃=Ã·B̃^H`（Cor.2/3）, `Tr_Z(f(Z^{-1}))=Tr_Z(f(Z))`, Cor.1 `[Tr_Z(a)]_q=Tr_Z([a]_q)`。
3. **toy → 本番の二段**：toy（n=4,p=5）は手計算/SymPy 厳密照合、本番（n=64,p=257）はスケール検証（誤差統計）。
4. **ノイズ/精度回帰**：各 step で `‖m+e‖∞ < q/2` を監視、`log2 ε^-1` を記録して退行検出。`precision_audit.py` 系を転用。
5. **参照テストベクタ**：toy 設定の期待値（encode/trace/各演算）を JSON で凍結し、Codex タスクの完了条件（「テスト緑」）に同梱。
6. **desilofhe オラクル**：import 可能時のみ EvalMod 精度を突合（skip 可）。

---

## 5. toy / 本番 参照パラメータ

| 項目 | toy-A（主） | toy-B（φ≠n 検証） | 本番（Table 1 Ours） |
|---|---|---|---|
| n | 4 | 4 | 64 |
| p | 5 | 7 | 257 |
| φ(p) | 4（=n） | 6（>n, padding ケース） | 256 |
| γ (Z_p^* 生成元) | 2 | 3 | 3（要確認） |
| modulus 条件 | `q_i≡1 mod 4np=80` | `q_i≡1 mod 112` | `q_i≡1 mod 65792` |
| limb 数 (目安) | 3–5 | 3–5 | ~25（QP で +4） |
| 用途 | 手計算/SymPy 厳密照合 | Th.8 の φ(p)>n 分岐 | スケール/性能検証 |

- toy-A は **φ(p)=n=4** で Th.8 の「Case φ(p)=n」を最短で通す。
- toy-B（p=7, φ=6>n=4）で **Th.8 の padding 分岐**を検証。`φ(p)<n` 分岐は別途 p=5,n=8 等を必要時に追加。
- **要確認**：本番 γ（257 の原始根）と、各設定の最小 NTT-friendly 素数集合は Phase 0 の `params`/`rns` で生成・固定する。

### 5.1 level/depth 予算（DEC-4 = B3）
- step → 消費 limb → 必要 `L` のマッピングは **`docs/B3_level_budget.md`** に確定（backend 非依存, P0–P1 で固定）。
- これで P6/P7 の「level が尽きる」を事前に潰す。**縮小設定**と Table 1 設定の両方で逆算した `L` を B3 に記載。

---

## 6. Codex への委譲規約

各 Codex タスクは以下を満たす粒度に分解して渡す：

1. **入出力契約**：関数シグネチャ + 型 + docstring（数式 + 論文参照箇所つき）。`DESIGN.md` のインターフェースをそのまま転記。
2. **参照テストベクタ**：Claude Code が cleartext オラクルで生成した toy 期待値を同梱。完了条件は「該当テストが緑」。
3. **受け入れ基準**：当該フェーズの復号検証 + 代数恒等式テスト。
4. **依存の明示**：前提となる既完了モジュール。
5. **禁止事項**：数式の独自簡略化・involution/符号/軸/NTT 点順の勝手な変更を**禁止**。曖昧点は Claude Code にエスカレーション。
6. **レビュー（Claude Code）**：Codex 出力を**復号検証 + 論文整合**で点検。不一致なら原因（符号 / 軸取り違え / NTT 点順 / モジュラス選択 / RNS limb / 中心化代表）を特定し差し戻す。

---

## 7. リスク管理表

| # | リスク | 影響 | 対策 / 早期検知 |
|---|---|---|---|
| R1 | **RNS 大モジュラス算術**：limb 幅 / int64 オーバーフロー / Barrett 実装ミス | 全演算が静かに破綻 | `q_i<2^30` 固定、積直後 reduce、Phase 0 で CRT 往復 + ランダム積の対 Python-int 厳密照合テスト |
| R2 | **numpy-RNS の性能/メモリ（C4）**：Table 1 フル e2e は M2 mac で非現実的（1 ring element 数百 MB〜, 複数で多 GB, pure numpy で数時間〜メモリ天井） | Table 1 が回らない | **Table 1 は仕様ターゲットと位置づけ**, **e2e 検証は slot 数を落とした縮小設定で回す**（B3 に縮小設定の `L` を記載）。本番はベクトル化（limb 軸を numpy 次元に）, limb チャンク処理。性能計測は M3 以降 |
| R3 | **素数長 NTT（Rader/Bluestein）の正確性と速度** | W/V 軸演算が不正 or 激遅 | Phase 1 で naive DFT と完全一致を要求。p=257→p−1=256=2^8 の Rader を第一候補 |
| R4 | **R^aux 演算 8× オーバーヘッド**（Rader 起因） | CtS-W / 本番が遅い | 正しさ優先。Th.5 の rank-1 補正で `O(φ(p)^3)` 維持を担保。最適化は Phase 8 以降 |
| R5 | **EvalMod の精度/深さ** | bootstrap 出力精度不足 | degree/double-angle 段数を `Approximator` メタで管理、`log2 ε^-1` を回帰監視、desilofhe 突合 |
| R6 | **sparse-secret encapsulation のノイズ解析** | `‖I‖∞` 想定外で復号失敗 | Phase 4 で `‖I‖∞ ≲ 1.81√h̃` を実測アサート。Phase 8 まで本体に入れない |
| R7 | **数式の符号 / involution / 軸 / 点順序の取り違え** | 復号は通るが値が転置/共役 | `REFERENCE_NOTES.md` §10 早見表を単一の真実源に。SymPy で恒等式を直接アサート。Codex は独断変更禁止 |
| R8 | **中心化代表 / ct 分割の RNS 実装**（ModRaise, `[Y^j]`） | ModRaise/分割が不正 | toy は Python int 厳密、本番は CRT 再構成経路をテストベクタで固定 |
| R9 | **desilofhe 可用性（M2/CPU）** | オラクル併用不可 | コア非依存。import 不可なら skip。第一オラクルは cleartext |
| R10 | **φ(p)≠n 分岐（Th.8 の 3 ケース）の取りこぼし** | 本番 p=257(φ=256≠64) で破綻 | toy-B（φ>n）で先に検証。`φ<n` 分岐も別 toy で網羅 |

---

## 8. functional bootstrap 拡張フック（設計方針, 詳細 `DESIGN.md`）

- EvalMod を `eval_mod.evaluate_on_slots(ct, approximator)` に抽象化。**mod 縮約は `Approximator` の 1 インスタンス**。
- `Approximator`（`functional` モジュールの値オブジェクト）が持つメタ：basis 種別（Chebyshev/minimax）, degree, interval, coeffs, double-angle 段数, **depth 予算 / 入力値域**。
- bootstrap オーケストレータは `Approximator` の depth/range メタを **level 管理**に使う。
- mod 縮約（scaled sine）と SiLU/SwiGLU を**同一インターフェース**で扱い、Phase 9 で f=SiLU/SwiGLU を 1 つ E2E に通す。
- 将来の **inside-out modular reduction**（論文 open problem）は別 `Approximator` 実装/別 strategy として差し込めるよう、評価戦略を strategy 化しておく。

---

## 9. 進め方の原則（再掲）

- **計画ファースト**：本書 + `DESIGN.md` のレビュー承認まで実装に入らない。
- **テスト駆動・段階的**：toy で復号検証→本番→次フェーズ。
- **ドキュメント駆動**：`PLAN.md`/`DESIGN.md`/`REFERENCE_NOTES.md`/リスク表を更新し続ける。
- **正しさ＞効率**：Phase 7 まで最適化なし（Phase 8 集約）。
- **不確実性の明示**：本書の「要検証」「要確認」項（desilofhe 可用性, 本番 γ, 最小素数集合, CPU 性能）は実装で確定し追記。

---

## 10. 次アクション（承認後）

1. Phase 0 を Codex 委譲タスクに分解（`params`/`rns`/`oracle` のシグネチャ + toy テストベクタ）。
2. レビュー待ちの間：未確定の **本番 γ・素数集合**を `params` 仕様として確定（Claude Code が cleartext で算出）。

> **ここで一旦停止し、研究者のレビューを待つ。**

---

## 11. 決定記録（DEC-1〜8, 研究者レビュー1巡で合意済 / 再litigate しない）

| DEC | 決定 | 反映先 |
|---|---|---|
| **DEC-1** | Z[i] = **(b)**：per-limb `i↦±ι`, `X^n−i→X^n∓ι`, ι 成分 = twist+radix2 NTT, conjugation=成分 swap, ι 符号は params 固定。**NTT backend（P8）のみ適用** | RN §1/§10, DESIGN §0 |
| **DEC-2** | **二層 backend**：`CoeffBackend` 抽象 + staircase（naive→RNS→RNS+NTT）。各段で変える変数を 1 個に | PLAN §1.5, DESIGN §3 |
| **DEC-3** | **trace 正規化 = §3 に統一**：`Tr_Z=n[Z^0]`, slot=`A B^H`(1/n なし), 係数=`n[Â B̂'^T]`。§2.2 版は未使用 | RN §3, B1 |
| **DEC-4** | **level/depth 予算表**（B3）を P0–P1 で確定（backend 非依存） | PLAN §5.1, B3 |
| **DEC-5** | **V1 を P0 go/no-go ゲート**：i↦−i 込み Hermitian で `Tr_Z(f(Z⁻¹))=Tr_Z(f(Z))`。緑まで homomorphic へ進まない | RN §2, PLAN §3 |
| **DEC-6** | **KS 分解**：(i) 鍵形意味論は P3 で変換後鍵の直接復号検証, (ii) gadget/digit KS は P7 | PLAN §1.6, DESIGN §8 |
| **DEC-7** | EvalMod 単体は P5 で早期検証, **Approximator 注入 IF は P5 で確定**（P9 に後回ししない） | DESIGN §11, PLAN §3 |
| **DEC-8** | functional hook：**抽象は前(P5), demo は後(P9)** | DESIGN §11, PLAN §3 |
| **DEC-9** | **conjugate は P5 へ**：bare i↦−i は `Z[i][X]/⟨X^n−i⟩` の環自己同型でない（`φ(X^n−i)=X^n+i≠0`）→ 固定鍵で復号不能。EvalMod が要する準同型共役は反転対 `f̄(X^−1,Y^−1,W^−1)`（well-defined）で P5 定義・検証。P3 では繰り延べ。ct-ct(Th.9) は P3b | DESIGN §8, gl_native_ops |
| **DEC-10** | **M2 分割：M2a(P6 naive 構造 checkpoint) / M2b(P7 genuine e2e)**。naive 単一 Q では full-precision bootstrap が**本質的に不可**（真因＝`q0*I 範囲 + DFT 丸め + 単一 Q で rescale limb を落とせない`の合成。「Δ³ 簿記ミス」単独ではない。grid 探索で成功 0 件）。Plan A（naive full e2e）却下。**P6 は各段契約を decrypt-checkpoint で凍結**し、**P7 冒頭に RNS 前 oracle checkpoint（scale/repack/抽出/鍵）を置いて** DEC-2 混線を防ぐ。Codex adversarial review で確認 | PLAN §3, bootstrap.py |
| **C1** | Th.9/Cor.5 の `d4` は `d3` 誤植。RN を正とし論文タイポへ戻さない | RN §10/§委譲規約 |
| **C4** | Table 1 フル e2e は M2 で非現実的 → 仕様ターゲット化, e2e は縮小設定 | PLAN §7 R2, B3 |
