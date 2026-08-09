# SOT-2558 — 凍結field↔leak-free CV 汎化ギャップ診断レポート

**Escalation ladder rung 3 (汎化ギャップ診断)** / cycle 2 / parent SOT-2551
依存: SOT-2557 (leak-free CV 基盤, PR#43)

- Harness: `eval/gap_diagnostic.py` (additive; `eval/elo_gauntlet.py` / `eval/cv_holdout.py` 無改変で再利用)
- Champion: `main.py` / `deck.csv` **byte-identical**（診断のみ・無改変）
- Artifact: `docs/gap_diagnostic/sot2558_gap.json`, `docs/gap_diagnostic/sot2558_run.log`
- Kaggle 提出: **なし**

## 設計（過適応層のクリーン切り分け）

同一 byte-identical champion を、唯一の変数を「対戦相手 deck」に絞った paired 設計で 2 field 上で測定する:

- **arm A = 凍結 field**: co-adapted mirror deck (`deck.csv`) を相手が使う `elo_gauntlet` の tuning surface。
- **arm B = leak-free holdout field**: SOT-2557 の holdout — 相手 identity / foreign deck / 予約 seed 帯 (≥9,100,000) が
  tuning surface と **証明可能に disjoint**（`opponent_overlap=[] deck_overlap=[] seed_overlap=[]`, `leak_free=true`）。

6 tier は両 field で anchor（1330/1380/1470/1560/1660/1760）・agent・budget を一致させた双子 cell を持つため、
tier 別 Δ勝率は **deck co-adaptation の純粋 isolation** になる。両 arm は同一 runner・同一 R* solver で実行。

- seeds = [9100000, 9100001, 9100002]、n=8/cell/seed、budget=0.08s、elite cell 6×。

## 定量結果（複数 seed）

| 指標 | 凍結 field (A) | leak-free holdout (B) |
|---|---|---|
| R* | **1559.5** (95%CI 1520.3–1598.7) | **1955.6** (95%CI 1888.6–2022.5) |
| per-seed R* | [1559.3, 1594.2, 1524.9] | [2023.0, 1931.1, 1912.6] |
| faults | 0 | 0 |
| min cell decided | 24 | 22 |

- **GAP (frozen − holdout) = −396.1**、per-seed = [−463.7, −336.9, −387.6]、全 seed **同符号**、**z = −10.01**（閾値 4.0）→ **有意**。
- GATE_PASS = true（faults=0, leak_free, 両 arm clean）。

ギャップは有意だが **符号が逆**: champion は co-adapted 凍結 mirror field より leak-free foreign field で **高く** rate される。

## 層の帰属（deck-isolation, anchor 一致・deckのみ差）

| tier | anchor | opp | wr 凍結 | wr holdout | Δ |
|---|---|---|---|---|---|
| weak | 1330 | greedy | 0.500 | 0.917 | +0.417 |
| mid | 1380 | tactical-greedy | 0.625 | 0.773 | +0.148 |
| near_peer | 1470 | mcts | 0.542 | 1.000 | +0.458 |
| peer | 1560 | mcts | 0.625 | 0.875 | +0.250 |
| strong | 1660 | mcts | 0.542 | 0.917 | +0.375 |
| elite | 1760 | mcts | 0.417 | 0.917 | +0.500 |

**全 tier で Δ が正**（holdout 側の勝率が高い）。過適応であれば凍結側が高くなる（Δ<0）はずで、事実は逆。

- loss-tag count Δ (holdout−frozen): `board_wipe −47, prize_race_lost −5` — holdout では両失点タグとも **減少**（新規失点層が holdout 側に出現しない）。
- dominant loss-tag = None → dominant_layer = None（過適応を帰属できる層が存在しない）。
- upset board_wipe net: 凍結 −670.4（doomed_active_overcommit 22 / unpromotable 7）→ holdout −405.3（6 / 8）。board_wipe upset の主要因（doomed_active_overcommit）は **凍結 mirror 相手でこそ露出**し、holdout では縮小。

## 判定

**飽和は真 (saturation_is_true) / focus_layer = None。**

凍結 field ↔ leak-free holdout の R* ギャップは有意（z=−10.0, 全 seed 同符号）だが **逆方向**（holdout > frozen）。
つまり champion は凍結 co-adapted field に過適応していない — むしろ co-adapted mirror field こそが **より難しい面**（同一の強い deck を握る相手・board_wipe upset の doomed_active_overcommit がそこで露出）。
cycle1-3 の局所 A/B で見えた「飽和」は **凍結 field への過適応の見かけ上の飽和ではなく、真の hard-opponent ceiling**。
これは SOT-2282（inconclusive）を新 holdout で再評価した結果に相当し、**過適応仮説を反証**する。

**次サイクルへの示唆**: 凍結 field 上の局所 tuning はレバーにならない（過適応の余地がないため tuning で伸ばせるのは既に上限近い）。
escalation ladder を data/architecture/external へ上げるべき。実際 SOT-2559（SearchScorer-style leaf, leak-free CV 上 +110 R*/z≈3.7 全 seed up・z<4 で NON-PROMOTE）が external-knowledge rung で最も強い前進シグナルを出しており、本診断の「局所 tuning ではなく leaf/deck 系の前進軸へ」という結論と整合する。次段は leaf+deck joint co-tune か独立 confirm 帯での再推定。

⚠ 注記（SOT-2557 の未解決点を継承）: holdout の絶対 R* は高い（~1956, wr>0.9）が、これは holdout の相手（budget 摂動 mcts + greedy/tactical on foreign decks）が実 ladder より弱い探索者である可能性が高く、**絶対水準を過大評価**している。本診断の結論は絶対水準ではなく **2 field 間の相対ギャップの符号と層帰属**に依拠しており、その相対結論（過適応ではない）は holdout 強度の絶対性に依存しない。
