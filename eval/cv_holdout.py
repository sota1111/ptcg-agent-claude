"""Leak-free cross-validation (CV) evaluation harness (SOT-2557).

WHY THIS EXISTS
---------------
The champion's promotion judgment has been anchored to
``eval/elo_gauntlet.py``'s FROZEN, CO-ADAPTED opponent field — a mirror-deck
mcts field whose budgets/anchors, and against which the champion's
``eval_weights`` / 竹式 thresholds, were tuned. For a ``relative_rating``
competition that field is structurally blind to two known failure modes:

* **self-play over-fit** — a local 100% win-rate against the co-adapted field
  that collapses on the real ladder (the classic "維持=後退" once the opponent
  field co-adapts around you); and
* **maintain == regress** — non-inferiority against a frozen field looks like
  "no regression" while the live relative rating silently drops.

This module measures the shipped champion on a **held-out opponent pool that is
DISJOINT from the tuning surface along three axes** — opponent identity, deck,
and seed — and reports a performance-rating ``R*`` with a confidence interval,
so future cycles can gate promotion on a leak-free CV instead of the co-adapted
gauntlet. It establishes the *contract foundation*: build the CV first, then
gate promotion on it.

DISJOINTNESS (leak-free) is not asserted by belief — it is DERIVED from the
shipped tuning harnesses (:func:`train_provenance`) so that if a future change
starts tuning against a deck we currently treat as held-out,
:func:`assert_disjoint` catches the leak.

DIAGNOSTIC-ONLY
---------------
``main.py`` / ``deck.csv`` are NEVER touched: the champion plays its shipped
``FABLE_CONFIG`` + ``deck.csv`` unchanged (the config is copied, never mutated).
This harness is ADDITIVE next to ``elo_gauntlet.py``, which is preserved
verbatim. It performs NO Kaggle submission.

DETERMINISM & exec-COMPAT
-------------------------
Every match seed is derived from an integer seed via the repo ``Rng`` tree
inside :func:`eval.bench.run_bench`; a given seed reproduces, and independent
seeds give independent ``R*`` estimates whose spread is the CV confidence
interval. Importing this module has **no engine side effects** (no ``chdir``,
no engine import at module load, no ``exec``/``__file__`` dependence); the heavy
imports happen lazily inside :func:`run_cv`, keeping the module import-safe.

Usage (from the repo root, ``.venv`` active)::

    # run the leak-free CV over the held-out pool, 3 independent seeds
    python3 eval/cv_holdout.py run --n 8 --seeds 9100000,9100001,9100002 \
        --out docs/cv_holdout/cv.jsonl

    # print the pooled R*/CI summary from recorded shards
    python3 eval/cv_holdout.py summary docs/cv_holdout/cv.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import sys
from typing import Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Constants / statistical discipline
# ---------------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = "decks/candidates"
CHAMPION_DECK = "deck.csv"          # the shipped champion mirror deck (byte-identical)
CHAMPION_ENTRY = "main.py"          # champion submission entry (byte-identical)

DEFAULT_BUDGET = 0.12               # per-move time budget (matches gauntlet verify runs)
DEFAULT_K = 32.0                    # ELO K-factor (same as elo_gauntlet.DEFAULT_K)

# The champion's SHIPPED per-move budget (main.FABLE_CONFIG["time_budget_s"]).
# On the REAL Kaggle ladder every agent — including the champion — searches at
# this full budget; the CV runs the champion-under-test at a *reduced* ``budget``
# for speed. SOT-2575: the searching held-out opponents are re-anchored so their
# budget multipliers map onto (and past) this real-ladder full budget, i.e. the
# throttled CV champion faces adversaries that search at real-ladder depth. This
# is what shrinks the absolute-R* over-estimate the SOT-2557 pool carried (its
# opponents were weaker than the real ladder, inflating the champion's win-rate).
REAL_LADDER_BUDGET = 0.8

# SOT-2575 real-ladder ramp for the searching held-out opponents
# (near_peer, peer, strong, elite), replacing the SOT-2557 ramp
# (0.5/1.0/2.5/6.0x). At the recorded CV budget (0.08s) the elite multiplier
# reaches REAL_LADDER_BUDGET (10 * 0.08 = 0.8s = champion full budget).
_REAL_LADDER_MULTS = (3.0, 5.0, 7.5, 10.0)

# Statistical discipline (Orbit Wars lesson): a 1-cell measurement needs a
# minimum sample, and an *improvement* claim must clear z>4 — z>2 is a false
# positive at these noise levels.
MIN_CELL_N = 12
Z_IMPROVEMENT = 4.0
_WILSON_Z95 = 1.959963984540054

# Reserved held-out seed band. Tuning harnesses use small issue-numbered seeds
# (e.g. 2334, 2402, and their 1xxxx/2xxxx/3xxxx paired variants); this band is
# far above any of them and is documented as never used for tuning, so seeds
# drawn from it are provably disjoint from the tuning seed streams.
HOLDOUT_SEED_BASE = 9_100_000

# Champion-side candidate decks that a *tuning* cycle exercised even though they
# never appeared as an opponent-field deck, so they are still tainted for
# leak-free purposes (SOT-2402 swapped the champion onto 14_mega_lucario_ex; the
# 松 lineage champion deck is 26_stw_champion).
_EXTRA_TAINTED_DECKS = {"14_mega_lucario_ex.csv", "26_stw_champion.csv"}


# ---------------------------------------------------------------------------
# Held-out opponent pool (disjoint from the tuning surface)
# ---------------------------------------------------------------------------
def build_holdout_pool(budget: float = DEFAULT_BUDGET,
                       champion_config: Optional[dict] = None) -> List[dict]:
    """The leak-free held-out opponent pool, RE-ANCHORED to real-ladder strength
    (SOT-2575).

    Each cell pits the shipped champion (mcts + FABLE_CONFIG + deck.csv) against
    an opponent on a FOREIGN archetype deck the champion's parameters were never
    tuned against, spanning a weak->elite anchor spread so :func:`solve_rating`
    has a bracket. Every deck is drawn from ``decks/candidates`` NOT exercised by
    the tuning harnesses (see :func:`train_provenance`).

    RE-ANCHORING (SOT-2575) — two levers, both leak-preserving:

    1. **Stronger searching opponents.** The ``mcts`` opponents' budget
       multipliers are raised from the SOT-2557 ramp (0.5/1.0/2.5/6.0x) to a
       real-ladder ramp (:data:`_REAL_LADDER_MULTS` = 3/5/7.5/10x). At the
       recorded CV budget (0.08s) the elite cell reaches ``10 * 0.08 = 0.8`` =
       :data:`REAL_LADDER_BUDGET` (the champion's shipped full budget), so the
       throttled CV champion is measured against adversaries that search at
       real-ladder depth instead of the old weak fractional-budget field. This
       directly shrinks the absolute-R* over-estimate the SOT-2557 pool carried.
    2. **anti-ex / single-prize meta.** The dominant real-ladder archetype
       (``16_crustle_mysterious_rock_inn.csv`` — a Crustle "Mysterious Rock Inn"
       single-prize / anti-ex list surfaced by the ``wmh/ptcg-abc`` &
       ``TomBombadyl/kaggle_pokemon`` field survey) is added as a NEW searching
       held-out cell. It is provably disjoint from the tuning surface
       (:func:`train_provenance`: absent from ``opponent_pool.POOL``, the
       mirror-only ``elo_gauntlet.build_field``, the champion ``deck.csv`` and
       the SOT-2402 ``14_mega_lucario_ex`` candidate), so ``assert_disjoint``
       still passes.

    The weak/mid non-searching cells (greedy / tactical-greedy) are kept as the
    low bracket so :func:`solve_rating` stays well-conditioned (cells the
    champion still wins vs. the strengthened cells it now loses).

    ``champion_config`` is only used to derive the searching opponents' configs;
    it is COPIED, never mutated. Passing ``None`` resolves ``FABLE_CONFIG``
    lazily at call time.
    """
    if champion_config is None:
        from main import FABLE_CONFIG  # lazy: keep module import engine-free
        champion_config = FABLE_CONFIG
    base = dict(champion_config)

    def mcts_at(mult: float) -> dict:
        return {**base, "time_budget_s": round(budget * mult, 4)}

    (m_near, m_peer, m_strong, m_elite) = _REAL_LADDER_MULTS
    return [
        {"id": "hold_hydrapple_greedy", "tier": "weak", "agent": "greedy",
         "deck": f"{CANDIDATES}/06_hydrapple.csv", "opp_config": None,
         "anchor": 1330.0, "note": "greedy on held-out hydrapple"},
        {"id": "hold_slowking_tactical", "tier": "mid", "agent": "tactical-greedy",
         "deck": f"{CANDIDATES}/09_slowking.csv", "opp_config": None,
         "anchor": 1380.0, "note": "take-tactics greedy on held-out slowking"},
        {"id": "hold_typhlosion_mcts_low", "tier": "near_peer", "agent": "mcts",
         "deck": f"{CANDIDATES}/19_ethan_s_typhlosion.csv",
         "opp_config": mcts_at(m_near), "anchor": 1470.0,
         "note": f"real-ladder mcts @{m_near}x on held-out ethan's typhlosion"},
        {"id": "hold_crustle_antiex_mcts", "tier": "anti_ex", "agent": "mcts",
         "deck": f"{CANDIDATES}/16_crustle_mysterious_rock_inn.csv",
         "opp_config": mcts_at(m_peer), "anchor": 1520.0,
         "note": "anti-ex / single-prize meta: searching mcts on held-out "
                 "Crustle Mysterious Rock Inn (dominant real-ladder archetype)"},
        {"id": "hold_mewtwo_mcts_peer", "tier": "peer", "agent": "mcts",
         "deck": f"{CANDIDATES}/17_rocket_s_mewtwo_ex.csv",
         "opp_config": mcts_at(m_peer), "anchor": 1560.0,
         "note": f"real-ladder peer mcts @{m_peer}x on held-out rocket's mewtwo ex"},
        {"id": "hold_slowking_naic_mcts_high", "tier": "strong", "agent": "mcts",
         "deck": f"{CANDIDATES}/23_slowking_naic_4th.csv",
         "opp_config": mcts_at(m_strong), "anchor": 1660.0,
         "note": f"real-ladder strong mcts @{m_strong}x on held-out slowking "
                 "NAIC 4th (tournament list)"},
        {"id": "hold_zoroark_naic_mcts_elite", "tier": "elite", "agent": "mcts",
         "deck": f"{CANDIDATES}/24_n_s_zoroark_ex_naic_10th.csv",
         "opp_config": mcts_at(m_elite), "anchor": 1760.0,
         "note": f"real-ladder elite mcts @{m_elite}x on held-out N's Zoroark ex "
                 "NAIC 10th (@0.08s CV budget = 0.8s champion full budget)"},
    ]


# ---------------------------------------------------------------------------
# Leak-free guarantee: disjointness from the tuning surface
# ---------------------------------------------------------------------------
def train_provenance(budget: float = DEFAULT_BUDGET) -> dict:
    """The tuning surface the champion's parameters were co-adapted to.

    DERIVED from the shipped tuning harnesses (not a hand-maintained list):

    * ``field_ids`` — the co-adapted mirror-deck field cell ids from
      ``elo_gauntlet.build_field`` (the frozen gauntlet the champion tunes
      against).
    * ``decks`` — the basenames of every deck the ``opponent_pool`` robustness
      driver pits opponents on, plus the champion mirror deck and the
      champion-side candidate decks a tuning cycle exercised.
    * ``seed_band_max`` — tuning seeds live BELOW this; the held-out band starts
      at :data:`HOLDOUT_SEED_BASE`.

    Imported lazily so ``import eval.cv_holdout`` stays free of the
    ``opponent_pool`` module's import-time ``chdir``.
    """
    from eval.elo_gauntlet import build_field
    from eval.opponent_pool import POOL

    field_ids = {c["id"] for c in build_field(budget, include_elite=True)}
    tainted_decks = {os.path.basename(c["deck"])
                     for c in POOL if c.get("deck")}
    tainted_decks.add(os.path.basename(CHAMPION_DECK))
    tainted_decks |= _EXTRA_TAINTED_DECKS
    return {
        "field_ids": field_ids,
        "decks": tainted_decks,
        "seed_band_max": HOLDOUT_SEED_BASE,
    }


def disjointness_report(pool: List[dict], seeds: List[int],
                        budget: float = DEFAULT_BUDGET) -> dict:
    """Compute the train/holdout overlap along all three axes (opponent, deck,
    seed). Empty ``*_overlap`` lists + ``leak_free=True`` means the pool is
    leak-free. Pure/data-only — safe to call in tests."""
    prov = train_provenance(budget)
    opp_overlap = sorted({c["id"] for c in pool} & prov["field_ids"])
    deck_overlap = sorted({os.path.basename(c["deck"]) for c in pool}
                          & prov["decks"])
    seed_overlap = sorted(s for s in seeds if s < prov["seed_band_max"])
    leak_free = not (opp_overlap or deck_overlap or seed_overlap)
    return {
        "leak_free": leak_free,
        "opponent_overlap": opp_overlap,
        "deck_overlap": deck_overlap,
        "seed_overlap": seed_overlap,
        "n_holdout_cells": len(pool),
        "n_seeds": len(seeds),
        "seed_band_min": prov["seed_band_max"],
    }


def assert_disjoint(pool: List[dict], seeds: List[int],
                    budget: float = DEFAULT_BUDGET) -> dict:
    """Raise ``ValueError`` if the held-out pool/seeds leak into the tuning
    surface along any axis; otherwise return the disjointness report. This is
    the leak-free guard :func:`run_cv` calls before spending any compute."""
    rep = disjointness_report(pool, seeds, budget)
    if not rep["leak_free"]:
        raise ValueError(
            "leak-free CV violated — holdout overlaps the tuning surface: "
            f"opponent={rep['opponent_overlap']} deck={rep['deck_overlap']} "
            f"seed={rep['seed_overlap']} (seeds must be >= "
            f"{rep['seed_band_min']})")
    return rep


def holdout_seeds(k: int, base: int = HOLDOUT_SEED_BASE) -> List[int]:
    """``k`` independent seeds from the reserved held-out band."""
    return [base + i for i in range(k)]


# ---------------------------------------------------------------------------
# Statistics (pure; no engine import)
# ---------------------------------------------------------------------------
def wilson95(wins: int, n: int, z: float = _WILSON_Z95) -> List[float]:
    """Wilson 95% score interval for a binomial proportion (draws excluded by
    the caller). Returns ``[lo, hi]``; ``[0.0, 0.0]`` for ``n == 0``."""
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def improvement_z(r_new: float, r_ref: float,
                  sem_new: float, sem_ref: float) -> float:
    """z-score of an R* improvement (new vs reference) combining both SEMs.
    Promotion requires ``z > Z_IMPROVEMENT`` (=4); z in (2, 4] is treated as a
    likely false positive."""
    se = math.hypot(sem_new, sem_ref)
    if se == 0.0:
        return math.inf if r_new > r_ref else (-math.inf if r_new < r_ref else 0.0)
    return (r_new - r_ref) / se


def passes_improvement(r_new: float, r_ref: float, sem_new: float,
                       sem_ref: float, z: float = Z_IMPROVEMENT) -> bool:
    return improvement_z(r_new, r_ref, sem_new, sem_ref) > z


def rating_ci(per_seed_rstar: List[float],
              z: float = _WILSON_Z95) -> dict:
    """Mean R* and a normal 95% CI across INDEPENDENT seeds. Each seed yields
    one independent R* estimate; the across-seed spread is the CV uncertainty.
    A single seed gives a point estimate with an undefined CI."""
    k = len(per_seed_rstar)
    if k == 0:
        return {"mean": None, "std": None, "sem": None,
                "ci95": [None, None], "n_seeds": 0}
    mean = statistics.fmean(per_seed_rstar)
    if k < 2:
        return {"mean": mean, "std": 0.0, "sem": None,
                "ci95": [None, None], "n_seeds": k}
    sd = statistics.stdev(per_seed_rstar)
    sem = sd / math.sqrt(k)
    return {"mean": mean, "std": sd, "sem": sem,
            "ci95": [mean - z * sem, mean + z * sem], "n_seeds": k}


# ---------------------------------------------------------------------------
# Record building & aggregation
# ---------------------------------------------------------------------------
def _fault_total(rep: dict) -> int:
    """Fault count for a run_bench report: engine faults + either side's budget
    violations / planner fallbacks (acceptance gate: faults == 0)."""
    return int(
        rep.get("unfinished", 0) + rep.get("exceptions", 0)
        + rep.get("rejects", 0)
        + rep.get("budget_violations_a", 0) + rep.get("budget_violations_b", 0)
        + rep.get("planner_fallbacks_a", 0) + rep.get("planner_fallbacks_b", 0))


def cell_record(cell: dict, rep: dict, budget: float) -> dict:
    """One (cell, seed) CV record from a ``run_bench`` report. The champion is
    agent A, so ``wins_a`` are champion wins and ``wins_b`` are its losses."""
    wins = int(rep["wins_a"])
    losses = int(rep["wins_b"])
    draws = int(rep.get("draws", 0))
    decided = wins + losses
    return {
        "cell": cell["id"], "tier": cell["tier"], "anchor": cell["anchor"],
        "opp_agent": cell["agent"], "deck": os.path.basename(cell["deck"]),
        "seed": int(rep["seed"]), "n": int(rep["n_matches"]),
        "budget": budget,
        "wins": wins, "losses": losses, "draws": draws,
        "winrate": (wins / decided) if decided else None,
        "wilson95": wilson95(wins, decided),
        "faults": _fault_total(rep),
    }


def solve_seed_rating(cell_records: List[dict], k: float = DEFAULT_K) -> float:
    """Performance-rating R* for one seed's per-cell records, reusing the
    gauntlet's fixed-point solver (order-free; depends only on per-cell
    win/loss/draw counts + anchors)."""
    from eval.elo_gauntlet import solve_rating
    cells = [{"anchor": c["anchor"], "wins": c["wins"],
              "losses": c["losses"], "draws": c["draws"]}
             for c in cell_records]
    return solve_rating(cells, k=k)


def _pool_cells(records: List[dict]) -> List[dict]:
    """Pool per-(cell,seed) records into one aggregate per cell (summing across
    seeds), preserving anchor/tier and a pooled Wilson interval."""
    by_cell: Dict[str, dict] = {}
    for r in records:
        c = by_cell.setdefault(r["cell"], {
            "cell": r["cell"], "tier": r["tier"], "anchor": r["anchor"],
            "opp_agent": r["opp_agent"], "deck": r["deck"],
            "wins": 0, "losses": 0, "draws": 0, "faults": 0, "n": 0})
        c["wins"] += r["wins"]
        c["losses"] += r["losses"]
        c["draws"] += r["draws"]
        c["faults"] += r["faults"]
        c["n"] += r["n"]
    for c in by_cell.values():
        decided = c["wins"] + c["losses"]
        c["decided"] = decided
        c["winrate"] = (c["wins"] / decided) if decided else None
        c["wilson95"] = wilson95(c["wins"], decided)
    return list(by_cell.values())


def build_summary(pool: List[dict], seeds: List[int], records: List[dict],
                  per_seed_rstar: List[float], n_per_cell: int, budget: float,
                  recorded_at: Optional[str] = None,
                  champion_deck: str = CHAMPION_DECK) -> dict:
    """Assemble the CV summary: R* mean/CI across seeds, pooled per-cell
    win-rates + Wilson CIs, pooled overall win-rate, fault total, and the
    statistical-discipline gate (faults == 0 AND every pooled cell reaches
    MIN_CELL_N decided matches)."""
    pooled = _pool_cells(records)
    total_wins = sum(c["wins"] for c in pooled)
    total_losses = sum(c["losses"] for c in pooled)
    total_faults = sum(c["faults"] for c in pooled)
    decided = total_wins + total_losses
    rating = rating_ci(per_seed_rstar)
    min_decided = min((c["decided"] for c in pooled), default=0)
    gate_faults_ok = total_faults == 0
    gate_min_n_ok = min_decided >= MIN_CELL_N
    return {
        "harness": "leak_free_cv_holdout",
        "issue": "SOT-2557",
        "recordedAt": recorded_at,
        "seeds": list(seeds),
        "n_per_cell": n_per_cell,
        "budget_s": budget,
        "champion_entry": CHAMPION_ENTRY,
        "champion_deck": champion_deck,
        "disjointness": disjointness_report(pool, seeds, budget),
        "rating": rating,
        "per_seed_rstar": list(per_seed_rstar),
        "pooled_winrate": {
            "wins": total_wins, "losses": total_losses,
            "winrate": (total_wins / decided) if decided else None,
            "wilson95": wilson95(total_wins, decided),
            "n_decided": decided},
        "cells": sorted(pooled, key=lambda c: c["anchor"]),
        "faults_total": total_faults,
        "min_cell_decided": min_decided,
        "gate": {
            "faults_zero": gate_faults_ok,
            "min_cell_n_met": gate_min_n_ok,
            "min_cell_n": MIN_CELL_N,
            "pass": gate_faults_ok and gate_min_n_ok and rating["mean"] is not None,
        },
        "improvement_gate": {
            "z_threshold": Z_IMPROVEMENT,
            "note": "R* improvement claims require z>4 vs a reference arm; "
                    "z in (2,4] is a likely false positive (Orbit Wars).",
        },
    }


# ---------------------------------------------------------------------------
# CV <-> public-LB order-consistency hook (P3)
# ---------------------------------------------------------------------------
def cv_public_record(cv_summary: dict, public_rank: Optional[int] = None,
                     public_score: Optional[float] = None,
                     recorded_at: Optional[str] = None) -> dict:
    """CV vs public-LB order-consistency hook (record format + contract only).

    The gap value (does CV's R* order agree with the public-LB rank order?) is
    supplied in a LATER cycle; here we fix the RECORD FORMAT and the CONTRACT:
    **on CV<->public divergence, trust the pessimistic side = CV.** Returns a
    JSON-serializable dict; ``order_consistent`` stays ``None`` until the gap is
    supplied."""
    rating = cv_summary.get("rating", {})
    return {
        "recordedAt": recorded_at,
        "cv_rstar_mean": rating.get("mean"),
        "cv_rstar_ci95": rating.get("ci95"),
        "public_rank": public_rank,
        "public_score": public_score,
        "order_consistent": None,
        "contract": "on CV<->public divergence, trust CV (pessimistic side)",
    }


# ---------------------------------------------------------------------------
# Runtime prep (engine needs cwd == REPO for libcg.so & deck.csv)
# ---------------------------------------------------------------------------
def _prepare_runtime() -> None:
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    if os.path.abspath(os.getcwd()) != os.path.abspath(REPO):
        os.chdir(REPO)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_cv(seeds: Optional[List[int]] = None, n_per_cell: int = 16,
           budget: float = DEFAULT_BUDGET,
           bench_fn: Optional[Callable] = None,
           pool: Optional[List[dict]] = None,
           champion_config: Optional[dict] = None,
           recorded_at: Optional[str] = None,
           champion_deck: Optional[str] = None) -> dict:
    """Run the leak-free CV over the held-out pool and return the summary.

    * ``bench_fn`` — the match runner; defaults to ``eval.bench.run_bench``
      (imported lazily). Tests inject a deterministic fake to exercise the
      aggregation offline without engine matches.
    * ``champion_config`` — the champion's search config; defaults to a COPY of
      ``FABLE_CONFIG`` (with ``budget`` applied). Never mutated, so the shipped
      submission path stays byte-identical (diagnostic-only).
    * ``champion_deck`` — the deck the champion-under-test plays; defaults to the
      shipped ``deck.csv``. A candidate deck (e.g. a portable external archetype)
      may be passed to evaluate a JOINT leaf+deck candidate (SOT-2542) — the
      opponent pool is UNAFFECTED (its foreign held-out decks are separate), so
      the leak-free guarantee is preserved. Diagnostic-only; ``deck.csv`` on disk
      is never modified.

    Raises ``ValueError`` (via :func:`assert_disjoint`) before spending any
    compute if the pool/seeds leak into the tuning surface.
    """
    if seeds is None:
        seeds = holdout_seeds(3)
    seeds = list(seeds)
    if champion_deck is None:
        champion_deck = CHAMPION_DECK

    if champion_config is None:
        from main import FABLE_CONFIG
        champion_config = {**FABLE_CONFIG, "time_budget_s": budget}
    else:
        champion_config = dict(champion_config)

    if pool is None:
        pool = build_holdout_pool(budget, champion_config=champion_config)

    assert_disjoint(pool, seeds, budget)   # leak-free guard (raises on leak)

    if bench_fn is None:
        _prepare_runtime()
        from eval.bench import run_bench as bench_fn

    all_records: List[dict] = []
    per_seed_rstar: List[float] = []
    for seed in seeds:
        seed_records: List[dict] = []
        for cell in pool:
            rep = bench_fn(
                "mcts", cell["agent"], n_per_cell, seed, champion_deck,
                config_a=champion_config, config_b=cell.get("opp_config"),
                deck_b_path=cell["deck"])
            seed_records.append(cell_record(cell, rep, budget))
        per_seed_rstar.append(solve_seed_rating(seed_records))
        all_records.extend(seed_records)

    return build_summary(pool, seeds, all_records, per_seed_rstar,
                         n_per_cell, budget, recorded_at=recorded_at,
                         champion_deck=champion_deck)


# ---------------------------------------------------------------------------
# A/B on the leak-free CV (SOT-2559): isolated champion-under-test leaf swap
# ---------------------------------------------------------------------------
def run_ab(base_config: dict, cand_config: dict,
           seeds: Optional[List[int]] = None, n_per_cell: int = 16,
           budget: float = DEFAULT_BUDGET,
           bench_fn: Optional[Callable] = None,
           recorded_at: Optional[str] = None,
           base_deck: Optional[str] = None,
           cand_deck: Optional[str] = None) -> dict:
    """Isolated A/B of two champion-under-test configs on the SAME leak-free
    holdout, judged on performance-rating R*.

    The opponent pool is built ONCE from ``base_config`` and shared by both
    arms, so the ONLY thing that varies between arms is the champion-under-test
    (agent A) config — e.g. ``cand_config`` adds ``leaf_scorer="searchscorer"``.
    This mirrors ``elo_gauntlet``'s ``--champion-overrides`` isolation, but on
    the held-out (leak-free) field instead of the co-adapted gauntlet.

    ``base_deck`` / ``cand_deck`` (default ``deck.csv`` for both) let the
    candidate arm ALSO swap the champion-under-test deck — a JOINT leaf+deck
    candidate (SOT-2542). The 2×2 evidence motivating this: bare deck swap alone
    collapsed (SOT-2402, -168 R*) and the bare SearchScorer leaf alone gained
    +110 R* but z<4 (SOT-2559); the external top-solution's edge is attributed to
    "SearchScorer + deck jointly", so the joint cell is the untested corner.
    Only the champion-under-test deck changes — the held-out opponent pool is
    identical across arms, so the leak-free guarantee holds.

    Both arms run over the SAME seeds so per-seed R* are PAIRED; the promotion
    gate (relative_rating contract) requires **non-degradation AND a forward
    gain that is significant (z>Z_IMPROVEMENT) AND same-direction across every
    seed** — "維持 (frozen-field non-inferiority) だけ" never promotes.
    """
    if seeds is None:
        seeds = holdout_seeds(3)
    seeds = list(seeds)
    budgeted_base = {**base_config, "time_budget_s": budget}
    budgeted_cand = {**cand_config, "time_budget_s": budget}
    # Shared, fixed opponent pool derived from the BASE champion config.
    pool = build_holdout_pool(budget, champion_config=budgeted_base)

    base = run_cv(seeds=seeds, n_per_cell=n_per_cell, budget=budget,
                  bench_fn=bench_fn, pool=pool,
                  champion_config=budgeted_base, recorded_at=recorded_at,
                  champion_deck=base_deck)
    cand = run_cv(seeds=seeds, n_per_cell=n_per_cell, budget=budget,
                  bench_fn=bench_fn, pool=pool,
                  champion_config=budgeted_cand, recorded_at=recorded_at,
                  champion_deck=cand_deck)
    return build_ab_summary(base, cand, seeds, recorded_at=recorded_at)


def build_ab_summary(base: dict, cand: dict, seeds: List[int],
                     recorded_at: Optional[str] = None) -> dict:
    """Assemble the paired A/B verdict from two CV summaries (base vs cand).

    Verdict PROMOTE requires (relative_rating contract):
      * both arms clean (faults==0 AND per-cell min-N met);
      * mean R* non-degraded (cand >= base);
      * a significant forward gain (improvement z > Z_IMPROVEMENT); and
      * every paired per-seed gain strictly positive (same direction).
    A single seed cannot yield an improvement z (no SEM) => never PROMOTE at
    screen; screen only decides whether it is worth a confirm run.
    """
    b_r, c_r = base["rating"], cand["rating"]
    b_rs, c_rs = base["per_seed_rstar"], cand["per_seed_rstar"]
    per_seed_gain = [c - b for c, b in zip(c_rs, b_rs)]
    mean_gain = (c_r["mean"] - b_r["mean"]) if (
        c_r["mean"] is not None and b_r["mean"] is not None) else None
    z = None
    if (c_r.get("sem") is not None and b_r.get("sem") is not None):
        z = improvement_z(c_r["mean"], b_r["mean"], c_r["sem"], b_r["sem"])
    clean = base["gate"]["pass"] and cand["gate"]["pass"]
    all_up = bool(per_seed_gain) and all(g > 0 for g in per_seed_gain)
    non_degraded = mean_gain is not None and mean_gain >= 0.0
    z_ok = z is not None and z > Z_IMPROVEMENT
    promote = bool(clean and non_degraded and z_ok and all_up)
    base_deck = base.get("champion_deck", CHAMPION_DECK)
    cand_deck = cand.get("champion_deck", CHAMPION_DECK)
    joint = cand_deck != base_deck
    return {
        "harness": "leak_free_cv_ab",
        "issue": "SOT-2542" if joint else "SOT-2559",
        "recordedAt": recorded_at,
        "seeds": list(seeds),
        "base_deck": base_deck,
        "cand_deck": cand_deck,
        "joint_leaf_deck": joint,
        "base_rstar": {"mean": b_r["mean"], "ci95": b_r["ci95"],
                       "sem": b_r.get("sem"), "per_seed": list(b_rs)},
        "cand_rstar": {"mean": c_r["mean"], "ci95": c_r["ci95"],
                       "sem": c_r.get("sem"), "per_seed": list(c_rs)},
        "per_seed_gain": per_seed_gain,
        "mean_gain": mean_gain,
        "improvement_z": z,
        "z_threshold": Z_IMPROVEMENT,
        "base_faults": base["faults_total"],
        "cand_faults": cand["faults_total"],
        "gate": {
            "both_arms_clean": clean,
            "non_degraded": non_degraded,
            "improvement_z_ok": z_ok,
            "all_seeds_up": all_up,
        },
        "verdict": "PROMOTE" if promote else "NON-PROMOTE",
        "base": base,
        "cand": cand,
    }


def _print_ab(s: dict) -> None:
    print("=" * 68)
    print(f"LEAK-FREE CV A/B ({s['issue']})  seeds={s['seeds']}")
    if s.get("joint_leaf_deck"):
        print(f"  JOINT leaf+deck: base_deck={s['base_deck']} "
              f"cand_deck={s['cand_deck']}")
    b, c = s["base_rstar"], s["cand_rstar"]
    print(f"  BASE R*={b['mean']:.1f}  per-seed={[round(x,1) for x in b['per_seed']]}"
          f"  faults={s['base_faults']}")
    print(f"  CAND R*={c['mean']:.1f}  per-seed={[round(x,1) for x in c['per_seed']]}"
          f"  faults={s['cand_faults']}")
    zt = f"{s['improvement_z']:.2f}" if s["improvement_z"] is not None else "n/a(<2 seeds)"
    print(f"  mean_gain={s['mean_gain']:+.1f}  improvement_z={zt} (>{s['z_threshold']})"
          f"  per_seed_gain={[round(g,1) for g in s['per_seed_gain']]}")
    g = s["gate"]
    print(f"  gate: clean={g['both_arms_clean']} non_degraded={g['non_degraded']} "
          f"z_ok={g['improvement_z_ok']} all_seeds_up={g['all_seeds_up']}")
    print(f"  VERDICT: {s['verdict']}")
    print("=" * 68)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def cmd_run(args) -> int:
    _prepare_runtime()
    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else holdout_seeds(args.k_seeds))
    summary = run_cv(seeds=seeds, n_per_cell=args.n, budget=args.budget,
                     recorded_at=_now_iso())
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote CV summary -> {args.out}", flush=True)
    _print_summary(summary)
    return 0


def cmd_summary(args) -> int:
    for path in args.paths:
        with open(path) as f:
            _print_summary(json.load(f))
    return 0


def cmd_ab(args) -> int:
    """A/B the champion (base) vs a leaf-swapped candidate on the holdout CV."""
    _prepare_runtime()
    from main import FABLE_CONFIG
    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else holdout_seeds(args.k_seeds))
    base_config = dict(FABLE_CONFIG)
    cand_config = {**FABLE_CONFIG, "leaf_scorer": args.leaf} if args.leaf \
        else dict(FABLE_CONFIG)
    if args.cand_overrides:
        ov = json.loads(args.cand_overrides)
        # ss_* weight tweaks ride on eval_weights (merged with the champion's).
        base_ew = dict(FABLE_CONFIG.get("eval_weights") or {})
        cand_config["eval_weights"] = {**base_ew, **ov}
    if args.cand_config:
        # Arbitrary planner-config keys for the CANDIDATE arm (e.g.
        # {"policy_prior": true} for the SOT-2576 PUCT policy-prior lever). The
        # base arm keeps the champion config, so the ONLY variable is these keys.
        cand_config.update(json.loads(args.cand_config))
    summary = run_ab(base_config, cand_config, seeds=seeds, n_per_cell=args.n,
                     budget=args.budget, recorded_at=_now_iso(),
                     base_deck=args.base_deck, cand_deck=args.cand_deck)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote CV A/B summary -> {args.out}", flush=True)
    _print_ab(summary)
    return 0


def _print_summary(s: dict) -> None:
    r = s["rating"]
    dj = s["disjointness"]
    print("=" * 68)
    print(f"LEAK-FREE CV ({s['issue']})  seeds={s['seeds']} "
          f"n/cell={s['n_per_cell']} budget={s['budget_s']}s")
    print(f"  leak_free={dj['leak_free']}  "
          f"(opp_overlap={dj['opponent_overlap']} "
          f"deck_overlap={dj['deck_overlap']} seed_overlap={dj['seed_overlap']})")
    if r["mean"] is not None:
        ci = r["ci95"]
        ci_s = (f"[{ci[0]:.1f}, {ci[1]:.1f}]"
                if ci[0] is not None else "n/a (need >=2 seeds)")
        print(f"  R* = {r['mean']:.1f}  95%CI={ci_s}  "
              f"std={r['std']:.1f}  n_seeds={r['n_seeds']}")
        print(f"  per-seed R* = "
              f"{[round(x, 1) for x in s['per_seed_rstar']]}")
    pw = s["pooled_winrate"]
    if pw["winrate"] is not None:
        print(f"  pooled winrate = {pw['winrate']:.3f} "
              f"wilson95=[{pw['wilson95'][0]:.3f}, {pw['wilson95'][1]:.3f}] "
              f"(n={pw['n_decided']})")
    print(f"  faults_total={s['faults_total']}  "
          f"min_cell_decided={s['min_cell_decided']}  "
          f"GATE_PASS={s['gate']['pass']}")
    for c in s["cells"]:
        wr = f"{c['winrate']:.3f}" if c["winrate"] is not None else "n/a"
        print(f"    {c['cell']:<30} tier={c['tier']:<9} "
              f"anchor={c['anchor']:.0f}  wr={wr} "
              f"({c['wins']}-{c['losses']}-{c['draws']})  faults={c['faults']}")
    print("=" * 68)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="run the leak-free CV over the holdout pool")
    pr.add_argument("--n", type=int, default=16, help="matches per cell per seed")
    pr.add_argument("--seeds", default=None,
                    help="comma-separated seeds (>= %d); default = holdout band"
                         % HOLDOUT_SEED_BASE)
    pr.add_argument("--k-seeds", type=int, default=3,
                    help="number of holdout-band seeds when --seeds is omitted")
    pr.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    pr.add_argument("--out", default=None, help="write the summary JSON here")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("summary", help="print a recorded CV summary JSON")
    ps.add_argument("paths", nargs="+")
    ps.set_defaults(func=cmd_summary)

    pa = sub.add_parser("ab", help="A/B champion vs a leaf-swapped candidate "
                                   "on the leak-free holdout CV")
    pa.add_argument("--n", type=int, default=16, help="matches per cell per seed")
    pa.add_argument("--seeds", default=None,
                    help="comma-separated holdout seeds (>= %d)" % HOLDOUT_SEED_BASE)
    pa.add_argument("--k-seeds", type=int, default=3,
                    help="number of holdout-band seeds when --seeds is omitted")
    pa.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    pa.add_argument("--leaf", default="searchscorer",
                    help="candidate leaf_scorer spec (default: searchscorer; "
                         "pass empty to keep the champion leaf, e.g. for a "
                         "deck-only candidate)")
    pa.add_argument("--cand-overrides", default=None,
                    help="JSON ss_* weight overrides for the candidate leaf")
    pa.add_argument("--cand-config", default=None,
                    help="JSON planner-config keys for the CANDIDATE arm, e.g. "
                         '\'{"policy_prior": true}\' for the SOT-2576 PUCT '
                         "policy prior (pair with --leaf '' to keep the "
                         "champion leaf)")
    pa.add_argument("--cand-deck", default=None,
                    help="champion-under-test deck for the CANDIDATE arm "
                         "(default: shipped deck.csv). Set to a portable "
                         "external archetype for a JOINT leaf+deck A/B (SOT-2542)")
    pa.add_argument("--base-deck", default=None,
                    help="champion-under-test deck for the BASE arm "
                         "(default: shipped deck.csv)")
    pa.add_argument("--out", default=None, help="write the A/B summary JSON here")
    pa.set_defaults(func=cmd_ab)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
