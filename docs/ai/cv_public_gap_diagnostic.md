# CV↔public gap diagnostic (SOT-2543)

The **third leg** of the generalization-gap picture for `pokemon-tcg-ai-battle`
(a `relative_rating` competition, higher score = better). It joins the two local
proxies to the one ground truth the ladder actually rewards:

1. **frozen R\*** — the champion's performance-rating on the co-adapted
   `eval/elo_gauntlet.py` mirror-deck field (the historical primary proxy).
2. **holdout R\*** — the champion's performance-rating on the SOT-2557 leak-free
   CV field (`eval/cv_holdout.py`; opponent / foreign-deck / reserved-seed all
   provably disjoint from the tuning surface).
3. **public LB** — the real public leaderboard score / rank over time
   (`docs/ai/kaggle/public_lb_history.jsonl`).

SOT-2557 built the leak-free CV harness and reserved a hook
(`cv_holdout.cv_public_record`, `order_consistent=None`) with the contract *"on
CV↔public divergence, trust the pessimistic side = CV"*, to be supplied a cycle
later. **This module supplies that value.** It is the escalation-ladder **rung 3
(generalization-gap diagnosis)** signal that decides, each cycle, between
**continue local A/B** and **re-anchor the oracle**.

`analysis/cv_public_gap.py` is pure Python with **no engine import**: it consumes
a recorded `eval/gap_diagnostic.py` report JSON (SOT-2558) plus a public-LB
history JSONL, so it is fully offline / unit-testable and performs **no Kaggle
submission**. `champion/main.py` and `champion/deck.csv` are never touched.

## Metric definitions

| Leg | Definition | Sign convention |
| --- | --- | --- |
| **frozen − holdout gap** | `R*_frozen − R*_holdout`; significance reuses the CV combined-SEM `improvement_z` with the `z>4` discipline (`Z_IMPROVEMENT`). | **POSITIVE ⇒ the co-adapted frozen field rates the champion HIGHER than the leak-free holdout ⇒ the frozen field flatters it (over-fit proxy)**. SOT-2558 measured this NEGATIVE (−396, z=−10) — over-fit refuted; the mirror field is the harder surface. |
| **public trend** | direction-aware trend of the public score series. For `higher_is_better`, a *declining* series is worsening (`worsening_monotone`); `net_worse = last < first`. | worsening ⇒ the real ladder is dropping. |
| **CV↔public order** | `divergence = cv_standing − public_standing`, both in `[0,1]` (1 = top of field). `order_consistent = |divergence| ≤ ORDER_TOL` (0.15). | **POSITIVE ⇒ the CV rates the champion HIGHER than the public reality (CV over-reads the absolute level)** — the leak-free holdout opponents are weaker than the real ladder. |

`cv_standing` defaults to the holdout **pooled win-rate** (share of the held-out
field the champion beats). `public_standing` prefers an explicit `standing`, else
derives it from `rank` + `field_size` as `1 − (rank−1)/(field_size−1)`.

## Drift verdict (explicit, unit-tested rules — priority order)

1. **public worsening AND local CV non-regressed** ⇒ `oracle_drift_or_generalization_gap`
   — the local proxy is saturated/blind while the real ladder drops.
2. **CV↔public order divergent with CV higher** ⇒ same conclusion — the CV
   over-reads the absolute level.
   → both (1) and (2) recommend **`re_anchor`** (strengthen the holdout toward
   real-field strength / rebuild the oracle before gating promotion on it; on
   divergence trust the pessimistic side = CV).
3. **frozen−holdout gap significant AND frozen over-reads** ⇒ `frozen_overfit_proxy`
   → recommend **`prefer_holdout_primary`** (use the leak-free holdout as the
   primary judge, per the SOT-2541 contract).
4. **otherwise** ⇒ `cv_public_consistent` → recommend **`continue_local_ab`**
   (the local CV is trustworthy for promotion).

Boundary rule: if the local CV **also** regressed (`cv_nonregressed=False`), a
public drop is *explained* by the champion getting worse — it is **not** the
oracle-drift signature (rule 1 requires a saturated/non-regressed proxy).

## Current reading (2026-08-09, champion = SOT-2551 cycle2)

Feeding the recorded SOT-2558 gap report (`docs/gap_diagnostic/sot2558_gap.json`)
and the public history:

```
R*_frozen  = 1559.5
R*_holdout = 1955.6   cv_standing = 0.901
public LB  = 487.9  rank 468   public_standing = 0.220
frozen−holdout gap = −396.1  z = −10.01  (frozen does NOT over-read)
public trend       = declining  (502.9 → 492.0 → 487.9,  Δ = −15.0)  worsening
CV↔public order    = divergence 0.681  (CV far higher)  inconsistent
VERDICT: oracleドリフト/汎化ギャップの疑い  →  re_anchor
```

The frozen field is **not** an over-fit proxy (holdout rates the champion higher),
but the **CV↔public gap is large and the public score is declining while the local
CV is non-regressed** — the leak-free holdout opponents over-read the champion's
absolute standing (top-decile locally, bottom-quartile on the real ladder). The
next cycle should **re-anchor** — strengthen the holdout pool toward real-ladder
strength (stronger searchers/decks) rather than run another bare local A/B — and
keep trusting the pessimistic side (CV) until the CV↔public order agrees.

## Reproduce / record the time series

```bash
PYTHONPATH=. python3 analysis/cv_public_gap.py report \
    --gap-report docs/gap_diagnostic/sot2558_gap.json \
    --public-history docs/ai/kaggle/public_lb_history.jsonl \
    --append docs/ai/kaggle/cv_public_gap.jsonl \
    --out docs/cv_public_gap/sot2543_gap.json

# re-print a recorded report
PYTHONPATH=. python3 analysis/cv_public_gap.py summary docs/cv_public_gap/sot2543_gap.json
```

The report is seed-fixed / same-artifact reproducible (it reads recorded numbers).
Each `report` run appends one compact record to
`docs/ai/kaggle/cv_public_gap.jsonl` (the gap **time series**, supplied to future
cycles). Unit tests: `tests/test_cv_public_gap.py` (28 offline cases covering each
leg, the verdict rules, and the boundary cases).
