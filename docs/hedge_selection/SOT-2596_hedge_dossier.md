# SOT-2596 — 最終2枠 hedge candidate 確定（CV最良 × 独立手法 hedge）

- Parent: **SOT-2590**（Kaggle順位向上サイクル第4次） — **提出は親が所有**（本Issueは diagnostic/artifact 化のみ、Kaggle 提出は実行しない）
- Competition: `pokemon-tcg-ai-battle`（relative_rating, higher_is_better）／Deadline UTC **2026-08-16** / mode **converge**
- Recorded: 2026-08-10 ／ HEAD `bc44144`
- Machine-readable: [`SOT-2596_hedge_dossier.json`](SOT-2596_hedge_dossier.json)
- 監査: hedge=[`sot2596_hedge_audit.json`](sot2596_hedge_audit.json) / champion=[`sot2596_champion_audit.json`](sot2596_champion_audit.json) / A/B=[`../cv_ab/sot2596_hedge_ab.json`](../cv_ab/sot2596_hedge_ab.json)

## 総合判定: **PASS** — 独立手法 hedge = **SearchScorer leaf-ON** を確定・exec互換・champion と別 fingerprint。champion は byte-identical 維持。

## 最終2枠 分散契約（rogii 再発防止）

| 枠 | 候補 | 選抜根拠 |
|----|------|---------|
| **primary（CV最良）** | **champion**（determinized MCTS + HeuristicEvaluator leaf） | leak-free CV で **promotion contract を満たす唯一の維持 config**。per-seed 分散が最小（sem **31.1**）で最も信頼できる相対レーティング。 |
| **hedge（第2枠）** | **SearchScorer leaf-ON**（opt-in `leaf_scorer='searchscorer'`） | champion と **leaf 評価関数が独立**な手法。leak-free CV 中心値は高いが有意水準/全seed一致に達せず（= promotion ではなく hedge）。高アップサイド・高分散（sem **99.2**）。 |

**public最良の一択ではない:** どちらの枠も public 順位では選んでいない。public は低下傾向（502.9→487.9）かつ leak-free CV と乖離（SOT-2595 divergence 0.681）。プレイブック規則「乖離時は悲観側=CVを信じる」に従い、**2枠とも leak-free CV + 手法独立性**で選抜した。

## hedge の独立性（手法/前提が champion と独立）

- champion は MCTS leaf を素の `HeuristicEvaluator` で評価。hedge は `SearchScorerEvaluator`（champion の base side-score を verbatim 継承しつつ、**attribute-only の位置項を3つ加算**）へ leaf をスワップ:
  - `ss_active_energy` — Active のエネルギー=攻撃準備（脅威度）
  - `ss_bench_presence` — ベンチ存在の飽和ボーナス（board-wipe 保険、cap=2）
  - `ss_prize_pressure` — サイドレース緊急度の凸項
- **deck / 探索パラメータ / fallback チェーンは champion と同一** → 差分は **leaf 評価関数のみ**。両 artifact は**異なる理由で勝ち負けする** = 真の hedge 分散（champion のチューニング済み双子ではない）。

## leak-free CV A/B（champion vs hedge、SOT-2559 プロトコル再実行）

`eval/cv_holdout.py ab`（leaf swap 隔離・opponent pool は champion config から**一度だけ**構築し両アームで共有 → leak-free・per-seed paired）。seeds `9100000/1/2`, n=8/cell/seed, budget 0.08s, elite 6x, 7 cells。

```
BASE(champion)  R*=1764.4  CI[1703.6,1825.3] sem31.1  per-seed[1724.7,1743.0,1825.7]  faults=0  wr 0.771(128-38)
CAND(hedge)     R*=1961.8  CI[1767.4,2156.1] sem99.2  per-seed[2150.3,1920.7,1814.2]  faults=0  wr 0.892(148-18)
mean_gain=+197.3  per_seed_gain=[+425.6,+177.8,-11.4]  improvement_z=1.90 (<4.0)
gate: clean=True non_degraded=True z_ok=False all_seeds_up=False
VERDICT: NON-PROMOTE   (leak_free=true, faults_total=0, min_cell_decided=22)
```

## 選抜理由（CV最良 / hedge / gap / 独立性 / public一択でない旨）

- **CV最良（primary）= champion。** hedge の中心値は名目上高い（+197.3 R*）が、**promotion contract を満たさない**: improvement z=**1.90 < 4.0**、かつ 1 seed（9100002）が後退（−11.4）。さらに **SOT-2577 の高パワー再アンカ field 確認で z=−0.40**（この holdout 上の上振れは実ラダーの edge ではなく oracle-drift/holdout-field アーティファクトが主因）。よって champion を置換しない。
- **hedge = SearchScorer leaf-ON。** promotion を止めるのと**同じ証拠**が第2枠 hedge として理想的にする: 手法独立・exec互換・faults=0・別 fingerprint・高アップサイド/高分散（sem 99.2 vs 31.1）。実ラダーが attacker-readiness / board-resilience（champion に無い項）を報酬する場合、hedge が champion に取れない大幅ゲインを取り、そうでなければ primary（champion）が下振れをカバーする。
- **gap = +197.3 R*（hedge − champion, 中心値）／有意性 z=1.90（<4.0 の昇格閾値）／再アンカ field z=−0.40。**
- **public最良の一択にしていない:** どちらの枠も public 順位では選抜していない（上記分散契約）。

## artifact / fingerprint（champion と別 fingerprint であること）

fingerprint は `scripts/audit_submission.py` の **stable content fingerprint**（main.py+deck.csv+agents/**+cg/** の順序正規化 sha256、mtime 非依存）で**同一ツールで両者を算出**。

| 対象 | main.py sha256 | deck.csv sha256 | stable content fingerprint | exec互換 | leaf |
|------|----------------|-----------------|----------------------------|----------|------|
| **champion** | `00b51a33…4326a1` | `42068a18…9f0799` | `sha256:2ad2dff2…8fda65` | **PASS** | HeuristicEvaluator |
| **hedge** | `13b28e00…034a6b` | `42068a18…9f0799` | `sha256:b7bb6088…a4c3da` | **PASS** | SearchScorerEvaluator |

- **fingerprint 相違: 確定**（`2ad2dff2…` ≠ `b7bb6088…`）。差分源は `main.py` の FABLE_CONFIG 1キー（`leaf_scorer='searchscorer'`）のみ。deck.csv は byte-identical、agents/・cg/ サブツリーも同一。
- champion `main.py` sha256 `00b51a33…` は **SOT-2595 記録値を再現** → champion byte-identical を裏取り。
- hedge の exec互換ゲート: `__file__` 無し globals で `main.py` を exec / cwd 非依存 / `read_deck_csv()`=60 / `SubmissionAgent` instantiable / 初手 `agent({})`=60枚 / エンジン `cg` bundle import 成功 / **wired leaf = SearchScorerEvaluator**（hedge 挙動が実際に leaf-ON であることを配線レベルで確認）。

## champion byte-identical

`git diff --exit-code -- main.py deck.csv` → clean（exit 0）。hedge は別 build（`submission_hedge.tar.gz`、`build_hedge_submission.sh` が生成する hedge main.py）として artifact 化し、champion の shipped ファイルには一切触れない。

## 提出

**本Issueでは Kaggle 提出を実行しない**（親 SOT-2590 が所有）。primary（champion, CV最良）と hedge（SearchScorer leaf-ON, 独立手法）の2 artifact を、それぞれ exec互換・別 fingerprint として確定・記録した。
