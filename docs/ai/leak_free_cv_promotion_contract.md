# leak-free CV — 設計・leak境界・昇格ゲート契約（SOT-2541）

競技: **pokemon-tcg-ai-battle**（採点 `relative_rating` = 提出同士の相対 ELO ラダー）。
本ドキュメントは、一次KPI である **leak-free CV** の設計・leak 境界・**champion 昇格ゲート契約**を
確定する（SOT-2534 サイクル / 親必須条件）。**このCV契約が確定するまで下流は昇格判断しない。**

> harness 本体（`eval/cv_holdout.py` / `tests/test_cv_holdout.py`）は姉妹サイクル **SOT-2557
> （PR#43, merged）** で実装・merge 済み。本ドキュメントはその上に **昇格ゲート契約を明文化**し、
> `docs/kaggle-playbook/README.md`（提出前チェックリスト）と `eval/cv_holdout.py` の module docstring
> を束ねる契約層である。実装の重複はしない。

---

## 1. なぜ leak-free CV が一次KPIか

現行 `eval/elo_gauntlet.py` の昇格 judge は、champion の `eval_weights` / 竹式 threshold と**共適応
（co-tuned）した固定 field**（`build_field`: random/rule/greedy/tactical/mcts_low..elite、全て同一
co-tuned 松 deck）の performance-rating `R*` である。これは `relative_rating` において構造的に 2 つの
失敗モードを検知できない:

- **self-play 過適応** — 共適応 field への局所 100% 勝率が実ラダーで崩壊する（field が自分の周りに
  co-adapt すると「維持=後退」になる）。
- **維持==後退** — 固定 field への「非劣化」が「後退なし」に見える一方、実 relative rating は静かに低下する。

したがって一次KPI は、**tuning に一切使っていない held-out 相手集合**で測る `R*`（= leak-free CV）とし、
frozen `elo_gauntlet` は**診断用（diagnostic-only）に降格**する。

## 2. leak 境界（train / holdout の 3 軸分離）

leak-free 性は**信念ではなく導出**する（`train_provenance()` から算出し、`assert_disjoint()` が違反時に
`ValueError` を送出）。3 軸すべてで disjoint であることを `tests/test_cv_holdout.py` が担保する。

| 軸 | tuning surface（build_field 側 = 混入禁止） | holdout（評価専用） |
| --- | --- | --- |
| 相手 identity | `elo_gauntlet.build_field` の全 cell id | `build_holdout_pool` の cell id（`hold_*`） |
| deck | `opponent_pool.POOL` の deck ＋ champion `deck.csv` ＋ tuning で使った候補 deck | foreign archetype decks 06/09/19/17/23/24（NAIC 23/24 含む、weak→elite anchor 帯） |
| seed | `< HOLDOUT_SEED_BASE`(=9,100,000) | reserved band `>= 9,100,000` |

- holdout の mcts 相手は **budget 摂動済み**（共適応の同 budget ミラーではない）。
- champion は `main.py` の `FABLE_CONFIG` + `deck.csv` を**無改変**で使用（config は copy、mutate しない）
  ため、提出パスは **byte-identical**（diagnostic-only）。
- **下流 child が holdout を tuning に混ぜることは禁止**。混入すれば `assert_disjoint()` が
  `run_cv`/`run_ab` の compute 消費前に raise する（`test_deck_leak_is_detected` /
  `test_opponent_id_leak_is_detected` / `test_seed_band_holdout`）。

## 3. 昇格ゲート契約（再定義）

champion 昇格は、次を **すべて** 満たすときのみ許可する:

- **(a) holdout CV 非劣化 かつ 前進**
  leak-free CV holdout 上で `R*`/勝率が screen→confirm（独立 seed 2〜3 本）で
  **非劣化（`mean_gain >= 0`）かつ 有意な前進（改善 z > 4）かつ 全 seed 同符号（all-seeds-up）**。
  実装は `run_ab()` / `build_ab_summary()`（verdict `PROMOTE` はこの 4 条件成立時のみ）。
  z>2 は偽陽性（Orbit Wars の教訓）。1 セル最低 `MIN_CELL_N` 到達。
- **(b) 実LB順位 非劣化（必須条件）**
  `relative_rating` では field が改善し続けるため、**ローカル固定 field の R* 非劣化だけでは不十分**。
  実 public LB **順位の非劣化**を昇格の必須条件とする。提出は**親 Issue のみ**が実行するため、
  **child は「holdout CV 非劣化 かつ 実LB順位 非劣化」を必須条件として記録する契約**を負う
  （child は提出しない）。CV↔public が乖離したら**悲観側=CV を信じる**（`cv_public_record()` の契約、
  public 追い禁止）。
- **(c) faults / budget / fallback = 0**
  `gate.pass == true`（faults==0 かつ 各セル最低 N 到達 かつ R* 推定あり）。

### 維持は昇格根拠にしない（明文化）

**維持（現状 R* 非劣化のみ・前進なし）を昇格根拠にしてはならない。** `relative_rating` では field が
co-adapt するため「維持」は実LBでは後退でありうる。実LB順位が低下傾向のときは maintain を成果として
扱わず、必ず**前進軸（勝率/rating を実質的に上げる改善）**を選ぶ。opponent field には上位の公開解法・
強い相手を取り込み、固定 field への過適合を避ける。

## 4. 一次judge の格上げ配線

- **一次 judge = leak-free CV**（`eval/cv_holdout.py`）。昇格候補は共適応 gauntlet だけでなく
  **leak-free CV holdout で (a)(b)(c) を満たす**こと。
- **frozen `elo_gauntlet` field は診断用に残す**（loss-tag / rating-flow 分解などの原因帰属に有用。
  過適応/汎化ギャップの診断は `eval/gap_diagnostic.py`（SOT-2558）が frozen field と holdout を対にして測る）。
- 提出前は `docs/kaggle-playbook/README.md` の **提出前チェックリスト**を必ず通過する
  （leak-free CV 実行・`disjointness.leak_free==true`・`gate.pass==true`・z>4・byte-identical・
  最終2枠は CV最良 × hedge）。

## 5. 参照

- 実装: `eval/cv_holdout.py`（module docstring に詳細な理由と契約）、`tests/test_cv_holdout.py`（分離不変条件）。
- 提出前規律: `docs/kaggle-playbook/README.md`。
- 診断: `eval/elo_gauntlet.py`（frozen field, diagnostic-only）、`eval/gap_diagnostic.py`（汎化ギャップ）。
- 台帳: `docs/ai/experiment_ledger.jsonl`。
- harness 実装元: SOT-2557（PR#43）。本契約 doc: SOT-2541。親サイクル: SOT-2534。
