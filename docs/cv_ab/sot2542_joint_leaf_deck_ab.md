# SOT-2542 — JOINT leaf+deck external-knowledge A/B (leak-free CV)

**Axis:** the only untried forward increment on the external-knowledge escalation
rung — a **JOINT** candidate that swaps BOTH the eval leaf and the champion deck,
A/B'd on the SOT-2557 leak-free holdout CV. This is **not** a re-run of the bare
SearchScorer leaf (SOT-2559); it is the untested corner of the 2×2 the ledger
pointed to.

## Candidate

- **BASE arm** = shipped champion: `main.py` `FABLE_CONFIG` (leaf OFF) + `deck.csv`.
- **CAND arm** = JOINT: `leaf_scorer="searchscorer"` (SOT-2559 SearchScorer-style
  static leaf) **+** champion deck swapped to
  `decks/candidates/14_mega_lucario_ex.csv` (the portable external archetype that
  SOT-2402 bare-swapped).

Only the champion-under-test changes between arms; the held-out **opponent pool is
built once from the BASE config and shared**, so the leak-free guarantee (opponent
identity / foreign deck / reserved seed band all disjoint from the tuning surface)
is preserved. `champion_deck` is threaded through `run_cv`/`run_ab`
(`eval/cv_holdout.py`); `deck.csv` on disk and `main.py` are never modified
(diagnostic-only, opt-in, **champion default OFF**).

## Portability judgment (parent question: logic/data vs GPU weights)

Both halves of the candidate are **offline-portable under the submission /
no-network / no-GPU constraint** — no non-portable GPU weights are involved:

- **Leaf** = (i) **logic/heuristic** port: `SearchScorerEvaluator`
  (`agents/evaluator.py`, SOT-2559) is the champion heuristic + three
  attribute-only positional terms (attacker-readiness / bench-insurance /
  prize-pressure). Pure Python, deterministic, `__file__`/cwd-independent.
- **Deck** = (ii) **portable data**: `decks/candidates/14_mega_lucario_ex.csv`, a
  plain card-list CSV mapped to this repo's card pool.
- **Not (iii)**: the external top solution's non-portable component (any trained
  GPU value/policy net) is explicitly **excluded** — only the portable
  logic+data surrogate is exercised.

## Result (seeds 9100000/1/2, n=8/cell/seed, budget 0.08s, elite 6×)

| arm | R* | per-seed | pooled wr | faults |
|---|---|---|---|---|
| BASE (champion) | **1856.6** | [1931.1, 1759.9, 1878.9] | 0.838 | 0 |
| CAND (joint) | **1642.2** | [1737.8, 1611.9, 1576.7] | 0.640 | 0 |

- `mean_gain = -214.5`, per-seed gain `[-193.3, -148.0, -302.2]` — **all 3 seeds
  DOWN, same direction**; `improvement_z = -3.05`.
- Gate: `both_arms_clean=True` but `non_degraded=False`, `z_ok=False`,
  `all_seeds_up=False` → **VERDICT: NON-PROMOTE (rejected)**.

Artifact: [`sot2542_joint_ab.json`](./sot2542_joint_ab.json).

## Interpretation — the 2×2 is closed

| candidate | ΔR* | source |
|---|---|---|
| bare deck swap (Mega Lucario, leaf OFF) | −168 | SOT-2402 |
| bare SearchScorer leaf (deck.csv 松, leaf ON) | +110 (z<4) | SOT-2559 |
| **JOINT (leaf ON + Mega Lucario)** | **−214.5 (z=−3.05)** | **SOT-2542** |

The joint is **not super-additive** — it is *worse* than even the bare deck swap.
The SearchScorer leaf does **not** rescue the Mega Lucario deck in this repo's card
pool (pooled winrate 0.838 → 0.640); the **deck archetype itself is the binding
constraint**, and the external top-solution's 660.5μ advantage does **not** transfer
to this pool via `deck-14 + SearchScorer leaf`. Combined with SOT-2559's bare-leaf
z<4, the **external-knowledge leaf/policy axis is now evidenced-CLOSED** as a
promotion axis.

## Champion / revert policy

Champion **maintained**; `main.py` / `deck.csv` **byte-identical** (`git diff
--exit-code` clean). The joint A/B wiring stays as an **opt-in, default-OFF**
diagnostic (no champion-path effect). No Kaggle submission (child; submission is the
parent's job). Ledger: `docs/ai/experiment_ledger.jsonl` (SOT-2542, result=rejected).
