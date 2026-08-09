# SOT-2575 — leak-free holdout re-anchored to real-ladder strength (before/after)

**Cycle 3 · diagnostic-only · champion byte-identical · no Kaggle submission.**

Re-anchors the SOT-2557 leak-free holdout pool (`eval/cv_holdout.py :: build_holdout_pool`)
toward real-ladder strength, per the SOT-2543 gap-diagnostic verdict (`re_anchor`) and the
SOT-2557 known limitation (held-out opponents weaker than the real ladder ⇒ absolute R\*
over-estimated). Two leak-preserving levers:

1. **Stronger searching opponents** — the `mcts` budget ramp is raised from the SOT-2557
   `0.5 / 1.0 / 2.5 / 6.0×` to a real-ladder `3 / 5 / 7.5 / 10×` (`_REAL_LADDER_MULTS`). At the
   recorded CV budget (0.08 s) the elite cell reaches `10 × 0.08 = 0.8 s = REAL_LADDER_BUDGET`
   (the champion's shipped full budget), so the throttled CV champion is measured against
   adversaries that search at real-ladder depth.
2. **anti-ex / single-prize meta** — a NEW searching held-out cell on
   `16_crustle_mysterious_rock_inn.csv` (Crustle "Mysterious Rock Inn", the dominant real-ladder
   anti-ex/single-prize archetype surfaced by the `wmh/ptcg-abc` & `TomBombadyl/kaggle_pokemon`
   field survey), anchor 1520. Provably disjoint from the tuning surface (`train_provenance`:
   absent from `opponent_pool.POOL`, the mirror-only `elo_gauntlet.build_field`, champion
   `deck.csv`, and the SOT-2402 `14_mega_lucario_ex` candidate), so `assert_disjoint` still passes.

The weak/mid non-searching bracket (greedy / tactical-greedy) is kept so `solve_rating` stays
well-conditioned.

## Measurement protocol

Identical champion (byte-identical `main.py` / `deck.csv`), identical CV config — the ONLY moving
axis is the held-out pool:

- seeds `9_100_000 / 9_100_001 / 9_100_002` (reserved band), `n = 8` per cell, `budget = 0.08 s`.
- before = SOT-2557 pool (`docs/cv_holdout/sot2557_cv.json`, 6 cells).
- after  = SOT-2575 re-anchored pool (`docs/cv_holdout/sot2575_cv.json`, 7 cells).

## Before → After (paired, champion byte-identical)

| metric | before (SOT-2557) | after (SOT-2575 re-anchored) | Δ |
| --- | --- | --- | --- |
| holdout R\* (mean) | **1897.4** | **1822.4** | **−75.0** |
| R\* CI95 | [1848.5, 1946.4] | [1719.3, 1925.5] | wider (field harder) |
| per-seed R\* | 1912.6 / 1931.1 / 1848.6 | 1905.0 / 1724.7 / 1837.5 | all ≤ before |
| pooled winrate | 0.878 (122/139) | 0.818 (135/165) | −0.060 |
| n held-out cells | 6 | 7 (+anti_ex) | +1 |
| faults_total | 0 | 0 | — |
| min_cell_decided | 20 | 21 | ≥ MIN_CELL_N |
| leak_free / overlaps | true / [] [] [] | true / [] [] [] | preserved |
| gate.pass | true | true | — |

**Absolute over-estimate shrank by ≈75 R\* (winrate −6 pts).** The champion now faces
real-ladder-strength opponents and a dominant anti-ex archetype and wins less, so the held-out
level reads lower — consistent with the observed real-ladder rank decline (SOT-2543 public
502.9→487.9, rank 570→468). The relative gap conclusions of SOT-2558 are unaffected (this only
lowers the absolute anchor of the held-out arm).

## Per-cell winrate (after)

| tier | cell | anchor | winrate | decided | faults |
| --- | --- | --- | --- | --- | --- |
| weak | hold_hydrapple_greedy | 1330 | 0.708 | 24 | 0 |
| mid | hold_slowking_tactical | 1380 | 0.810 | 21 | 0 |
| near_peer | hold_typhlosion_mcts_low (3×) | 1470 | 0.917 | 24 | 0 |
| anti_ex | **hold_crustle_antiex_mcts (5×)** | 1520 | **0.708** | 24 | 0 |
| peer | hold_mewtwo_mcts_peer (5×) | 1560 | 0.792 | 24 | 0 |
| strong | hold_slowking_naic_mcts_high (7.5×) | 1660 | 0.792 | 24 | 0 |
| elite | hold_zoroark_naic_mcts_elite (10× = 0.8 s) | 1760 | 1.000 | 24 | 0 |

The **anti-ex Crustle cell (0.708)** is the joint-hardest matchup — the archetype-diversity lever
bit harder than the pure budget ramp (the elite Zoroark at full champion budget is still swept
24/24). This is the axis that most reduced the over-estimate, validating the anti-ex/single-prize
meta as the correct real-ladder-alignment lever.

## Paired gap diagnostic (`eval/gap_diagnostic.py`)

The paired frozen-vs-holdout diagnostic is restricted to the anchors present in BOTH arms, so its
sole moving axis stays the opponent deck. The re-anchored pool adds an unpaired anti_ex anchor
(1520) with no frozen mirror twin; it is dropped from the *holdout* arm of the paired gap
(symmetric to the existing floor-anchor drop from the frozen arm — random@1000 / rule@1230). The
FULL re-anchored pool is what `assert_disjoint` gates and what the primary `cv_holdout` KPI path
measures above; only the paired diagnostic restricts to shared anchors.

## Verdict

`promoted` (infra adoption). The re-anchored held-out pool is the new leak-free CV field: it is
provably disjoint, live-clean (faults=0, gate pass), and demonstrably closer to real-ladder
strength (−75 R\*). It becomes the土台 on which the cycle-3 forward levers (SOT-2576 PUCT policy
prior, SOT-2577 SearchScorer leaf high-power re-confirm) are judged. Champion unchanged; no
submission (parent SOT-2569 owns submission).
