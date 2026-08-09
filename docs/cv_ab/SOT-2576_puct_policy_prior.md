# SOT-2576 — Hand-crafted PUCT policy prior in determinized MCTS, leak-free CV A/B

**Cycle:** 3rd improvement cycle (parent SOT-2569), escalation-ladder **forward
(win-rate) lever**. Depends on SOT-2575 (re-anchored real-ladder leak-free CV).

**Result:** **NON-PROMOTE** — champion maintained (`main.py`/`deck.csv`
byte-identical). The hand prior shows a *consistent, non-degrading forward gain*
(+68.1 R*, **all 3 held-out seeds up**, faults=0) but the improvement
**z=1.42 falls well short of the pre-registered z>4** significance gate, so the
`relative_rating` contract does not promote it. The prior is preserved as an
opt-in, **default-OFF** evidenced axis.

---

## 1. What was implemented (opt-in, champion-default OFF)

`agents/policy_prior.py` — a learning-free, `exec`-safe per-option feature scorer
encoding four cheap TCG-domain rules (frozen module-constant weights, deliberately
**not** config-tunable so there is no code path to weight-sweep against the
holdout):

| rule | weight | signal |
| --- | --- | --- |
| 1. finish a KO | `W_LETHAL=6.0` | attack whose base damage ≥ opponent Active HP |
| 2. develop before committing | `W_DEVELOP=3.0` | play a draw/search supporter or item |
| 3. build the intended attacker | `W_ATTACH_ATTACKER=2.0` | energy onto a non-doomed Pokémon |
| 4. suppress over-commit | `-W_OVERCOMMIT=4.0` | penalise energy onto a near-KO Active |

**Wiring** (`agents/planner.py`): the champion's `FABLE_CONFIG` runs
`max_tree_depth=1`, so search is effectively a **root-level PUCT bandit** that
allocates rollouts across the root candidates by their prior `P(a)`. When
`PlannerConfig.policy_prior=True`, `_root_candidates` (root single-select only)
blends the hand prior into the existing greedy softmax prior:

```
P(a) = (1-w)·P_greedy(a) + w·P_hand(a),   w = policy_prior_weight (frozen 0.5)
```

feeding the unchanged PUCT selection `argmax Q + c_puct·P·sqrt(N)/(1+n)`
(`_select_edge`). Count-selects and in-tree node priors are untouched. An optional
`PlannerConfig.c_puct` override defaults `None` ⇒ `_select_edge`/expansion use the
champion `uct_c`, byte-identical.

**Champion default OFF** — `PlannerConfig.policy_prior=False`; `main.py`/
`FABLE_CONFIG` never set it ⇒ `_root_candidates` byte-identical
(`git diff --exit-code main -- main.py` clean, pinned by `test_policy_prior.py`).

## 2. Leak-free CV A/B (acceptance #2)

Screen A/B on the **SOT-2575 re-anchored** 7-cell leak-free holdout
(`eval/cv_holdout.py ab --cand-config '{"policy_prior": true}'`), reserved seed
band `9_100_000+`, seeds `9100000/1/2`, `n=8/cell/seed`, `budget=0.08s`, elite cell
at the real-ladder 10× ramp. Artifact: `docs/cv_ab/sot2576_screen.json`.

| arm | R* mean | per-seed R* | pooled winrate | faults |
| --- | --- | --- | --- | --- |
| BASE (policy_prior OFF) | 1791.0 | 1837.5 / 1792.4 / 1743.0 | 0.795 (132-34) | 0 |
| CAND (policy_prior ON) | 1859.1 | 1937.5 / 1825.7 / 1814.2 | 0.848 (140-25) | 0 |

- `mean_gain = +68.1 R*`, `per_seed_gain = [+100.0, +33.2, +71.3]` (**all 3 seeds up**)
- `improvement_z = 1.42` (threshold **>4.0**)
- gate: `both_arms_clean=True · non_degraded=True · all_seeds_up=True · improvement_z_ok=False`
- **VERDICT: NON-PROMOTE**

## 3. Why no confirm run / no seed addition (acceptance #3)

The pre-registered gate is `both_arms_clean AND non_degraded AND all_seeds_up AND
z>4.0`. The screen `z=1.42` is far below 4 — a per-seed effect that is real in
*direction* (all up) but small relative to inter-seed variance. The screen→confirm
protocol runs `confirm` only to validate a screen that already meets the gate;
adding seeds now to chase `z>4` would be **optional-stopping (p-hacking)**, which
the issue and the CV contract explicitly forbid. So the screen result is terminal:
the point estimate is positive but the pre-registered significance bar is not met.

The direction is consistent with the web-survey hypothesis (a cheap hand prior
helps at low budget), but at the re-anchored real-ladder field strength the signal
does not clear the `relative_rating` promotion bar. This mirrors the eval-leaf axis
(SOT-2559 z=3.70, SOT-2577 z=-0.40): forward levers of this class are producing
sub-threshold gains on the re-anchored field.

## 4. Disposition (acceptance #4)

**NON-PROMOTE ⇒ champion unchanged, byte-identical.** The prior stays in-tree as an
opt-in, default-OFF evidenced axis (removing it would lose the reproducible A/B
path and the negative evidence). No `exec`-compat gate is required (that is only for
a promotion). **No Kaggle submission** (child; parent SOT-2569 owns submission).

## 5. Verification

- `tests/test_policy_prior.py` — 20 passed (champion byte-identical default;
  prior directionality per rule; blend stays a probability distribution; A/B path).
- Full offline CI module set (`test_mcts`, `test_policy_net`, `test_policy_prior`,
  `test_submission`, …) — 170 passed, 1 skipped.
- `python3 -m compileall main.py agents analysis eval tools` — exit 0.
- `git diff --exit-code main -- main.py deck.csv` — clean (byte-identical).
