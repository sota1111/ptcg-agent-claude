# Kaggle Playbook — ptcg-agent-claude (pokemon-tcg-ai-battle)

競技: **pokemon-tcg-ai-battle**（採点方式 `relative_rating` = 提出同士の相対 ELO ラダー）。
本プレイブックは、昇格判定と提出前チェックの規律をまとめる。新サイクル開始前・提出前に読むこと。

## 一次KPIの規律（SOT-2557 で更新）

- **一次KPI = leak-free CV**（`eval/cv_holdout.py`）。**凍結・共適応 opponent field
  （`eval/elo_gauntlet.py`）は一次KPIではない**。共適応 field への「非劣化」は、self-play
  過適応（局所 100% 勝率が実 ladder で崩壊）と `relative_rating` の「**維持=後退**」を検知できない。
- leak-free CV は **相手・deck・seed の3軸で train/holdout を分離**した held-out 相手集合で
  performance-rating `R*` を CI 付きで推定する。champion が holdout をチューニングで見ていないことを
  `assert_disjoint()` が機械的に保証する（`train_provenance()` から派生、信念ではなく導出）。
- **改善主張は z>4 を要件**にする（z>2 は偽陽性 = Orbit Wars の教訓）。1セル最低 N=`MIN_CELL_N`。
- **CV↔public 乖離時は悲観側=CV を信じる**（`cv_public_record()` の契約）。gap 値は次サイクルで供給。
- local A/B が飽和して見えるのに LB 順位が停滞/低下したら、oracle drift を疑い、
  再アンカリング（holdout/GT 再構築、評価系刷新）を軸に選ぶ。ローカル↔実LB は無相関になり得る
  （ρ≈-0.09 の前例）ので、ローカル単独を昇格根拠にしない。

## 提出前チェックリスト（MANDATORY）

提出（`kaggle competitions submit`）の前に、以下を **すべて** 確認する:

- [ ] **leak-free CV を実行し、R*/勝率+CI を確認した**（`python3 eval/cv_holdout.py run ...`）。
      昇格候補は共適応 gauntlet だけでなく **leak-free CV で非劣化以上**であること。
      `disjointness.leak_free == true`（相手/deck/seed の overlap が空）を確認する。
- [ ] leak-free CV の **`gate.pass == true`**（faults==0 かつ 各セル最低 N 到達 かつ R* 推定あり）。
- [ ] 改善を主張する場合、参照 arm に対して **R* の z>4**（`passes_improvement`）。
- [ ] 複数独立 seed（holdout band、`>= HOLDOUT_SEED_BASE`）で **R*/勝率が安定再現**（faults=0）。
- [ ] **決定論**: seed 固定で再現。**exec 互換**: `exec`/`__file__` 非依存で import OK
      （`kaggle-exec-runtime-gate`）。
- [ ] `git diff --exit-code main.py deck.csv` が空（**champion 提出パスは byte-identical**）。
- [ ] ユニットテスト green（`.venv` 前提、`python3 -m pytest tests/`）。
- [ ] 提出物 sha256 を記録し、`docs/ai/experiment_ledger.jsonl` に軸を追記
      （`result=promoted|rejected|inconclusive`）。
- [ ] 締切/最終窓を確認（converge mode では新軸を始めず、検証済み候補から最終2枠を選抜：
      CV最良 × hedge）。

## harness の使い方（leak-free CV）

```bash
# held-out pool 上で leak-free CV を回す（3 独立 seed、決定論）
python3 eval/cv_holdout.py run --n 8 --seeds 9100000,9100001,9100002 \
    --out docs/cv_holdout/cv.json

# 記録済みサマリの R*/CI を表示
python3 eval/cv_holdout.py summary docs/cv_holdout/cv.json
```

- 相手プールは `build_holdout_pool()`（foreign archetype deck ×
  weak→elite anchor 帯、mcts 相手は budget 摂動済みで共適応ミラーではない）。
- champion は `main.py` の `FABLE_CONFIG` + `deck.csv` を **無改変**で使用（diagnostic-only）。
- 詳細な理由と契約は `eval/cv_holdout.py` の module docstring を参照。

## 提出前チェックリスト 通過記録（converge mode audits）

各サイクルの提出前監査（チェックリスト各項の可否・leak-free CV↔public order・exec互換・fingerprint 異同）は
`docs/presubmission_audit/` に machine-readable（JSON）＋人間可読（MD）で残す。

- SOT-2595（cycle4, deadline 2026-08-16）: [`docs/presubmission_audit/SOT-2595_presubmission_audit.md`](../presubmission_audit/SOT-2595_presubmission_audit.md)
  — 総合 PASS / champion byte-identical maintain（新PLAY artifact なし）/ CV R*=1823.1 gate PASS faults=0 /
  exec互換 PASS / CV↔public order は既知の oracle-drift（悲観側=CVを信じる）。提出は親 SOT-2590。
