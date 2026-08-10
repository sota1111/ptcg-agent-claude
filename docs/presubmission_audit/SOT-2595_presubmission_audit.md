# SOT-2595 — 収束モード提出前監査（CV↔public整合 / exec互換 / fingerprint）

- Parent: **SOT-2590**（Kaggle順位向上サイクル第4次） — 提出は親が所有（本監査は **diagnostic-only**）
- Competition: `pokemon-tcg-ai-battle`（relative_rating, higher_is_better）
- Deadline (UTC): **2026-08-16** — mode: **converge**（新軸を起案しない）
- Recorded: 2026-08-10
- Machine-readable: [`SOT-2595_presubmission_audit.json`](SOT-2595_presubmission_audit.json)
- Champion play files last commit: `29da434`（2026-07-30, SOT-2172 cycle4 champion maintain）
- HEAD == origin/main: `e6d53b25`

## 総合判定: **PASS**（champion = CV最良候補、byte-identical maintain / 新champion挙動なし）

## 提出前チェックリスト通過記録（docs/kaggle-playbook/README.md の MANDATORY 各項）

| # | 項目 | 結果 | 根拠 |
|---|------|------|------|
| 1 | leak-free CV 実行（R*/勝率+CI, `disjointness.leak_free==true`） | ✅ PASS | R*=**1823.1** CI[1742.0,1904.2] std71.7 / pooled wr **0.823** wilson[0.758,0.874] / leak_free=true（opp/deck/seed overlap すべて `[]`, 7cells×3seed）→ `docs/cv_holdout/sot2595_cv.json` |
| 2 | CV `gate.pass==true`（faults==0 & 各セル最低N & R*推定あり） | ✅ PASS | faults_total=**0**, min_cell_decided=**21** ≥ MIN_CELL_N=**12**, GATE_PASS=true |
| 3 | 改善主張時 R* z>4（`passes_improvement`） | ➖ N/A | champion maintain（byte-identical）で改善主張なし → z>4 ゲートは非適用 |
| 4 | 複数独立 seed（`>=9100000`）で安定再現・faults=0 | ✅ PASS | 3 seeds, per-seed R*=[1905.0, 1792.4, 1771.9], faults_total=0 |
| 5 | 決定論 & **exec 互換**（`exec`/`__file__` 非依存で import OK） | ✅ PASS | EXEC_COMPAT_GATE=PASS（下記） |
| 6 | `git diff --exit-code main.py deck.csv` 空（byte-identical） | ✅ PASS | origin/main・working tree ともに CLEAN |
| 7 | ユニットテスト green | ✅ PASS | `pytest` 90 passed（test_cv_holdout / test_cv_public_gap / test_gap_diagnostic / test_submission） |
| 8 | 提出物 sha256 記録 + ledger 追記 | ✅ PASS | 下記 fingerprint 節 + `docs/ai/experiment_ledger.jsonl` に result=inconclusive を追記 |
| 9 | 締切/最終窓（converge では新軸なし・検証済み候補から選抜） | ✅ PASS | deadline 2026-08-16 / converge / champion=CV最良を最終候補として確定、提出は親 SOT-2590 |

### leak-free CV セル別（byte-identical champion, SOT-2575 再アンカ 7-cell holdout）

```
tier=weak      hold_hydrapple_greedy         wr=0.875 (21-3-0)  faults=0
tier=mid       hold_slowking_tactical        wr=0.810 (17-4-3)  faults=0
tier=near_peer hold_typhlosion_mcts_low      wr=0.958 (23-1-0)  faults=0
tier=anti_ex   hold_crustle_antiex_mcts      wr=0.542 (13-11-0) faults=0
tier=peer      hold_mewtwo_mcts_peer         wr=0.833 (20-4-0)  faults=0
tier=strong    hold_slowking_naic_mcts_high  wr=0.783 (18-5-1)  faults=0
tier=elite     hold_zoroark_naic_mcts_elite  wr=0.958 (23-1-0)  faults=0
```

**再現性:** R*=1823.1 は SOT-2575 の R*=1822.4（同 seeds/n/budget）を Δ0.7 で再現 → champion byte-identical と CV 決定論を裏取り。

## exec 互換ゲート（kaggle-exec-runtime-gate）

`submission.tar.gz` を展開 → 展開先を cwd に chdir → `main.py` を **`__file__` を持たない globals** で `exec` → 各契約を検証:

- ✅ import 時に `__file__` を参照しない（`exec` 中に NameError 無し）
- ✅ cwd 非依存（`/kaggle_simulations/agent` 不在時は cwd 起点、展開先 agent dir から成功）
- ✅ `SubmissionAgent(...)` instantiable
- ✅ `read_deck_csv()` が 60 枚を返す
- ✅ 初手 `agent({})`（select None）が 60 枚デッキを返す
- ✅ エンジン `cg` を bundle から import 成功

→ **EXEC_COMPAT_GATE=PASS**

## CV↔public order 整合判定

`analysis/cv_public_gap.py`（→ `docs/cv_public_gap/sot2595_gap.json`, timeseries `docs/ai/kaggle/cv_public_gap.jsonl`）:

- CV↔public **order: DIVERGENT**（`order_consistent=false`, divergence=**0.681**, `cv_higher=true`）: CV 標準化順位 0.901 ↔ public 標準化順位 0.220
- public trend: **declining**（502.9 → 492.0 → 487.9, Δ−15.0, worsening_monotone=true）
- VERDICT: **oracle_drift_or_generalization_gap** / recommendation: **re_anchor**

**判定（converge モードでの扱い）:** これは **既知・記録済みの乖離** — leak-free CV は held-out 相手が実ラダーより弱いため **絶対レベルを過大評価**する一方、生成する **相対的な候補順位は leak-free/悲観的**。oracle は既に SOT-2575 で実ラダー強度へ再アンカリング済み（本CVはその再アンカ 7-cell 上）。プレイブック規則「**乖離時は悲観側=CVを信じる**」に従い、CV を相対候補選抜の一次KPIとして維持する。converge モードでは新たな再アンカリング軸は起案せず、乖離を記録するのみ。**champion=CV最良の最終選抜は変わらない**。

## champion artifact fingerprint と前回提出との異同

| 対象 | 値 |
|------|----|
| `main.py` sha256 | `00b51a33…4326a1` |
| `deck.csv` sha256 | `42068a18…9f0799` |
| **stable content fingerprint**（main.py+deck.csv+agents/**+cg/**, order-normalized, mtime非依存） | `sha256:47296fe0…22679` |
| agents/ subtree | `sha256:02ec529a…10c1e` |
| cg/ subtree | `sha256:fc414781…d47407` |
| gate fingerprint（`sha256(submission.tar.gz)`, **mtime依存・非再現**） | `sha256:c2004489…ac1b3e` |

**前回提出 (ref 55375641, SOT-2551):** gate fingerprint `sha256:7dfe704d…e9b866`（提出時 PENDING）。

**異同:**
- **champion PLAY 挙動 = 変化なし**: `main.py`/`deck.csv` は `29da434`（2026-07-30, ref 55375641 より前）以来 byte-identical。`FABLE_CONFIG` は cycle2/cycle3 で merge された opt-in パスを一切有効化しない。
- **パッケージ内容の差分**: `agents/`+`eval/` に ref 55375641 後の **追加・既定OFF** コード（SOT-2559 SearchScorer leaf / SOT-2576 PUCT policy prior / SOT-2577 confirm）が入るため content fingerprint は ref-55375641 スナップショットと異なるが、**プレイ挙動は byte-identical**。
- gate fingerprint（tar sha）は mtime 依存で毎ビルド変わるため content 同一性の指標ではない（本監査では stable content fingerprint を採用）。

**結論: NON-PROMOTION / 新 champion PLAY artifact なし。** 挙動を変える提出物は本サイクルに存在しない。提出は親 **SOT-2590** の判断に委ねる（本Issueでは Kaggle 提出を実行しない）。
