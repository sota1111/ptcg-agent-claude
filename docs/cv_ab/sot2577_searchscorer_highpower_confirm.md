# SOT-2577 — SearchScorer eval-leaf: higher-power leak-free confirm on the re-anchored field

**Cycle 3 · result: NON-PROMOTE (leaf axis evidenced-CLOSED on the re-anchored real-ladder field)**

## Question

SOT-2559 measured the opt-in SearchScorer eval leaf at **+109.9 R*, all-3-seeds-up,
improvement z=3.70** on the *original* SOT-2557 leak-free holdout — promising but short of the
single unmet `z>4` significance gate. This issue re-measures the same leaf, at **higher power**
and on the **SOT-2575 re-anchored (real-ladder-strength) holdout field**, to decide whether the
signal survives as a promotable forward gain (`z>4`) or is an artifact of the weaker original field.

## Pre-registration (optional-stopping avoided)

Declared *before* running (see the SOT-2577 Linear classification comment):

- budget **0.08s** (identical to SOT-2557/2559/2575)
- **n=12** matches/cell/seed (up from SOT-2559's 8)
- **6 seeds** in the unpeeked reserved band `9_100_000+`, split into two independent bands run in full:
  - screen: `9100010, 9100011, 9100012`
  - confirm: `9100013, 9100014, 9100015`
- 6 seed × n12 × 7 cell = **504 matches/arm** (~3.5× SOT-2559's 144)
- **weights unchanged** (`ss_active_energy=0.25` / `ss_bench_presence=0.4,cap2` / `ss_prize_pressure=0.15`) —
  no re-tuning against the holdout (that would be leak)

Both bands were run to completion before pooling; the pool is a valid power increase, **not**
optional-stopping. Pooling uses the harness's own `rating_ci` / `improvement_z`
(`eval/combine_ab_seeds.py`).

## Result — pooled 6-seed A/B on the re-anchored field

| metric | value |
| --- | --- |
| BASE R* (leaf OFF) | **1801.4**  per-seed `[1810.5, 1788.9, 1818.0, 1782.0, 1775.2, 1833.5]` |
| CAND R* (leaf ON)  | **1794.9**  per-seed `[1818.0, 1749.2, 1796.0, 1762.0, 1833.5, 1810.5]` |
| mean_gain | **−6.5** |
| per-seed gain | `[+7.5, −39.7, −22.0, −20.0, +58.3, −23.0]` (mixed — **not** all up) |
| improvement_z | **−0.40** (threshold `>4.0`) |
| faults / gate | base_faults=0, cand_faults=0, both arms gate-clean |
| **verdict** | **NON-PROMOTE** |

Component bands (each declared and run in full):
- screen (`9100010–12`): mean_gain −18.1, z −0.82
- confirm (`9100013–15`): mean_gain +5.1, z ~+0.2

## Conclusion vs SOT-2559 (z=3.70)

On the **original weaker** SOT-2557 field the leaf read `+109.9 R*, z=3.70` (all seeds up).
On the **SOT-2575 re-anchored real-ladder-strength** field the same leaf, at 3.5× the power,
reads `−6.5 R*, z=−0.40` (per-seed mixed). The forward signal **does not survive** re-anchoring —
it was an artifact of the weaker held-out opponents (exactly the over-read SOT-2557/2543 flagged and
SOT-2575 corrected). This is a decisive **oracle-drift** outcome, not a power problem: with SEM
shrunk ~2× the point estimate is *negative*, so more seeds would not cross `z>4`.

**The external-knowledge eval-leaf axis is now evidenced-CLOSED** on the re-anchored field
(bare-leaf SOT-2559 z<4 → here z=−0.40; joint leaf+deck SOT-2542 −214.5 already rejected).
Champion `main.py`/`deck.csv` stay **byte-identical** (`FABLE_CONFIG` never sets `leaf_scorer`).
No Kaggle submission (child; submission is parent SOT-2569's).

## Artifacts

- `docs/cv_ab/sot2577_screen_ab.json` — screen band (3 seeds)
- `docs/cv_ab/sot2577_confirm_ab.json` — confirm band (3 seeds)
- `docs/cv_ab/sot2577_pooled_ab.json` — pooled 6-seed verdict
- `eval/combine_ab_seeds.py` — pooling tool (guards: identical config + disjoint seed bands)
- verification: `tests/test_searchscorer_leaf.py` 21 passed; `git diff --exit-code main.py deck.csv` clean
