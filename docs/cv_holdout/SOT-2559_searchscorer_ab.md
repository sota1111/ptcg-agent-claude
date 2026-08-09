# SOT-2559 — SearchScorer-style eval leaf, leak-free CV A/B

**Cycle:** 2nd improvement cycle (parent SOT-2551), escalation-ladder **rung 6 =
external-knowledge import**. Depends on SOT-2557 (leak-free CV).

**Result:** **NON-PROMOTE** — champion maintained (`main.py`/`deck.csv`
byte-identical). The leaf shows a *consistent, non-degrading forward gain*
(+109.9 R*, all 3 held-out seeds up, faults=0) but the improvement **z=3.70 falls
just short of the pre-registered z>4** significance gate, so the relative_rating
contract does not promote it. Leaf preserved as an opt-in, default-OFF
**evidenced axis**.

---

## 1. Portability determination (acceptance #1)

The competition's home-grown top solution is the **live-leaderboard agent
"SearchScorer"** (rating **660.5μ**; the PTCG AI Battle ladder is a TrueSkill-style
skill rating with baseline **600**, confirmed on the competition overview — agents
enter matchmaking at an estimated 600 and the rating updates on wins/losses/draws).

- **"SearchScorer" is a submission NAME, not a documented algorithm.** The
  competition ships **no public write-up** of its internals (verified by web
  search: only the competition overview, a rule-based sample agent, and a public
  heuristic-agent notebook are public; none document SearchScorer).
- The name + the class of public agents (rule-based + hand-heuristic) indicate a
  **search + static state-SCORER** bot, **not a learned/GPU model**.
- ⇒ The advantage is **portable as logic** (an attribute-only state scorer inside
  a search); there are **no non-portable GPU weights** to import. But the
  **verbatim scorer is unavailable**, so we port the **STYLE** — a richer
  attribute-only positional leaf — under this repo's offline / deterministic
  `exec` submission constraints.
- **Guard against over-fit:** if a ported leaf beats the public reference, suspect
  over-fit. SOT-2402's net-lesson already localized the 660.5μ edge to
  **SearchScorer + deck jointly**, not the deck alone (a bare Mega-Lucario deck
  swap lost −168 R*). This cycle therefore moves the **LEAF**, holding the deck at
  the co-tuned `deck.csv`.

## 2. What was implemented (opt-in, champion-default OFF)

`agents/evaluator.py :: SearchScorerEvaluator` — a subclass of the champion
`HeuristicEvaluator` that keeps the champion's **exact base side-score** (so
terminal handling and the SOT-1697 deck-preservation gradient are inherited
verbatim) and **adds** attribute-only positional terms, each opt-in (weight 0 ⇒
no contribution, so with every `ss_*` weight 0 the leaf is **byte-identical** to
the champion heuristic — pinned by a unit test):

| term | weight (default) | rationale |
| --- | --- | --- |
| `ss_active_energy` | 0.25 / Energy on the **Active** | attacker readiness / offensive threat (distinct from the flat `energy` term that counts bench energy equally) |
| `ss_bench_presence` (cap `ss_bench_cap`=2) | 0.4 / bench Pokémon ≤ cap | board-wipe insurance, **saturating** (0→1 bench prevents a wipe; 3→4 barely matters) |
| `ss_prize_pressure` | 0.15 · taken² | prize-race urgency: convex in `taken=(6−remaining)` so a near-lethal lead is valued more sharply than the linear `prize_taken` term; per-side ⇒ rewards **leading** the race |

No per-card weight tables (forbidden). Attribute-only, deterministic, `exec`-safe.

**Wiring:** `agents/mcts_agent.py` gains an opt-in `leaf_scorer` flag; the champion
`FABLE_CONFIG` never sets it ⇒ champion path **byte-identical** (`main.py`/`deck.csv`
unchanged). `eval_weights` (the deck-preservation gradient) still feed the scorer
base, so the **only** delta vs champion is the additive `ss_*` terms.

## 3. A/B method (judged on the SOT-2557 leak-free CV, not the frozen gauntlet)

`eval/cv_holdout.py :: run_ab` / `ab` CLI runs an **isolated** champion-under-test
leaf swap on the **same** leak-free holdout pool:

- the held-out opponent pool is built **once from the BASE champion config**, so
  both arms face **identical** opponents (only agent A's `leaf_scorer` differs);
- both arms run over the **same seeds** ⇒ per-seed R* are **paired**;
- **promotion gate (relative_rating contract):** PROMOTE requires
  **both arms clean (faults==0, min-cell-N met) AND mean R* non-degraded AND a
  significant forward gain (improvement `z > 4`) AND every paired per-seed gain > 0
  (same direction).** A single seed has no SEM ⇒ no `z` ⇒ never promotes at screen
  (screen only decides whether a confirm run is warranted). "凍結 field 維持だけ"
  (frozen-field non-inferiority) never promotes.

Config: 6 held-out cells (weak→elite anchors 1330–1760), budget 0.08s/move
(elite opponent at 6× = 0.48s/move), n=8/cell/seed, seeds 9100000/9100001/9100002
(reserved held-out band). Seed 9100000 alone is the **screen** point read; all 3
seeds are the **confirm** gate.

## 4. Results

Live A/B on the SOT-2557 leak-free holdout (isolated leaf swap, shared opponent
pool built once from the BASE champion config; 6 cells × 3 held-out seeds
`9100000/1/2`, n=8/cell/seed, budget 0.08s/move, elite cell 6×). Full JSON:
`docs/cv_holdout/sot2559_ab.json`.

| arm | R* (mean) | per-seed R* | SEM | faults | min-cell-N |
| --- | --- | --- | --- | --- | --- |
| BASE (champion) | 1822.5 | 1821.0 / 1863.4 / 1783.2 | 23.15 | 0 | 21 |
| CAND (+SearchScorer leaf) | 1932.4 | 1895.2 / 1951.1 / 1951.1 | 18.62 | 0 | 23 |

- **mean_gain = +109.9 R\*** · per-seed gain `[+74.2, +87.7, +167.8]` (**all three
  seeds up, same direction**) · **improvement z = 3.70** (threshold **> 4.0**).
- **Gate (relative_rating contract):** `both_arms_clean=True` (faults=0, min-cell-N
  met both arms) · `non_degraded=True` · **`improvement_z_ok=False` (3.70 < 4.0)** ·
  `all_seeds_up=True`.
- **VERDICT: NON-PROMOTE.** The single unmet condition is the significance gate:
  the effect is real and consistent but not yet z>4 at the pre-registered
  confirm depth (3 seeds, n=8).

### Interpretation & discipline

This is an **evidenced sub-threshold** result, not a null. The SearchScorer-style
attribute leaf (attacker-readiness Active-energy + saturating bench-presence wipe
insurance + convex prize-race pressure) produces a **positive, unanimous** lift on
a **leak-free** field — unlike the bare Mega-Lucario deck swap (SOT-2402, −168 R*,
all seeds negative), which localized the external 660.5μ edge to *SearchScorer +
deck jointly*. Moving the **leaf** (holding the co-tuned deck) points the gain the
right way, consistent with that net-lesson.

We deliberately **do not tune the `ss_*` weights against this same holdout to push
z over 4** — that would be selecting on the very field we judge on (holdout
over-fit), exactly the failure the issue warns against ("参照 public を上回ったら
過学習を疑う") and the post-mortem lesson behind the leak-free CV itself. Nor do we
add seeds post-hoc to cross a pre-registered threshold (optional-stopping). The
honest call at the pre-registered confirm depth is **NON-PROMOTE, champion
maintained**; the leaf ships **opt-in default OFF**.

**Next-cycle lever (recorded, not executed here):** the consistent +110/z≈3.7
signal is the strongest external-knowledge evidence to date and justifies a
future **joint leaf+deck co-tune** (or a fresh, independently-drawn confirm band
to re-estimate z with more power) rather than another bare local A/B — see the
ledger entry.

## 5. Acceptance & artifacts

- [x] SearchScorer-style leaf implemented **opt-in** (`agents/evaluator.py ::
  SearchScorerEvaluator`, wired via `agents/mcts_agent.py` `leaf_scorer` flag);
  portable/non-portable determination recorded (§1: portable static scorer logic,
  no GPU weights; verbatim scorer non-public → style ported).
- [x] leak-free CV screen→confirm A/B result recorded (§4, JSON artifact).
- [x] Promotion judged by the relative_rating contract (holdout non-degrade + z>4,
  all-seeds same direction) → correctly **NON-PROMOTE** (z=3.70<4).
- [x] Non-promotion ⇒ `champion/main.py` (root `main.py`) & `deck.csv`
  **byte-identical** (`git diff --exit-code 27dd5aa..HEAD -- main.py deck.csv`
  empty; champion `FABLE_CONFIG` never sets `leaf_scorer`).
- [x] Experiment ledger JSONL appended (`docs/ai/experiment_ledger.jsonl`).
- [x] **No Kaggle submission** (submission is parent SOT-2551 only).
