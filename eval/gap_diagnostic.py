"""Generalization-gap diagnostic: frozen co-adapted field vs leak-free holdout.

WHY THIS EXISTS (SOT-2558, escalation-ladder rung 3)
----------------------------------------------------
cycle1-3 local A/B on ``eval/elo_gauntlet.py`` kept reading "saturated": every
defensive/attack/search/deck/eval lever came back rejected or inconclusive on
the FROZEN, CO-ADAPTED mirror-deck gauntlet. But that gauntlet is precisely the
surface the champion's ``eval_weights`` / 竹式 thresholds were tuned against, so
"no more gain here" is ambiguous:

* it could be a **true skill ceiling** (the champion really is near-optimal), or
* it could be **over-fit to the frozen field** — the apparent ceiling is an
  artifact of measuring on the co-adapted surface, and the champion would show
  head-room (and losses) the moment the opponent field stops mirroring the deck
  it was tuned against.

This module quantifies that ambiguity. It measures the SAME shipped champion on
two opponent fields and reports the **generalization gap** in performance-rating
``R*``:

* **frozen**  — ``elo_gauntlet.build_field`` (the co-adapted mirror-deck field;
  opponents play the champion's own ``deck.csv``); and
* **holdout** — ``cv_holdout.build_holdout_pool`` (the SOT-2557 leak-free pool;
  opponents play FOREIGN candidate decks the champion was never tuned against),
  guarded by ``cv_holdout.assert_disjoint``.

If ``R*_frozen - R*_holdout`` is significant (z>4, same sign across every seed)
the frozen-field "saturation" is over-fit-driven; if it is not, the saturation
is real (a new-holdout re-evaluation of the SOT-2282 inconclusive verdict).

CLEAN ISOLATION OF THE OVER-FIT LAYER
-------------------------------------
Both arms run through the SAME match runner (``elo_gauntlet.run_cell``) and the
SAME R* solver (``elo_gauntlet.solve_rating``), over the SAME reserved holdout
seed band, so the arms are PAIRED per seed and the ONLY axis that differs is the
opponent's deck. Every one of the 6 holdout cells has an anchor-matched twin in
the frozen field (greedy@1330, tactical@1380, mcts@1470/1560/1660/1760 — same
agent, same budget multiplier, same anchor), so the per-tier Δwin-rate at those
matched cells isolates **deck co-adaptation** with nothing else moving.

The champion is byte-identical in both arms (``FABLE_CONFIG`` + ``deck.csv`` are
COPIED, never mutated), so *which* champion sub-system is over-fit is read off
the loss-tag shift, not by toggling the champion:

* a gap that lands in ``board_wipe`` losses at upset tiers  => the 竹式 /
  defensive board-wipe thresholds are co-tuned to the mirror field;
* a gap that lands in ``prize_race_lost`` at strong/elite   => the eval-weight /
  attack racing lines are co-tuned to the mirror field;
* a gap spread across matched-tier win-rate with no single loss-tag dominating
  => plain deck-dependence (the parameters generalize but the deck matchup
  dynamics do not).

DIAGNOSTIC-ONLY / exec-COMPAT
-----------------------------
``main.py`` / ``deck.csv`` are NEVER touched. This module is ADDITIVE next to
``elo_gauntlet.py`` and ``cv_holdout.py`` (both preserved verbatim) and performs
NO Kaggle submission. Statistics helpers are pure (no engine import) and unit-
testable offline with an injected fake ``cell_runner``; the heavy engine imports
happen lazily inside :func:`run_field`.

Usage (from the repo root)::

    # run both fields over 3 held-out seeds, write the gap report
    python3 eval/gap_diagnostic.py run --n 8 --seeds 9100000,9100001,9100002 \
        --budget 0.08 --out docs/gap_diagnostic/sot2558_gap.json

    # re-print the verdict from a recorded report
    python3 eval/gap_diagnostic.py summary docs/gap_diagnostic/sot2558_gap.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from typing import Callable, Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ensure the repo root is importable when this file is run directly as a script
# (``python3 eval/gap_diagnostic.py``): sys.path[0] is then ``eval/`` and the
# ``eval`` package below would not resolve. Idempotent for the imported path.
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Reuse the leak-free CV statistics + pool + disjointness guard verbatim so the
# holdout arm here is byte-for-byte the SOT-2557 measurement surface.
from eval.cv_holdout import (  # noqa: E402
    DEFAULT_BUDGET,
    DEFAULT_K,
    MIN_CELL_N,
    Z_IMPROVEMENT,
    assert_disjoint,
    build_holdout_pool,
    holdout_seeds,
    improvement_z,
    rating_ci,
    wilson95,
)

CHAMPION_DECK = "deck.csv"          # byte-identical shipped mirror deck
CHAMPION_ENTRY = "main.py"          # byte-identical submission entry

# The loss-tag universe (mirrors analysis/local_loss_tags.py / elo_gauntlet).
LOSS_TAGS = ("prize_race_lost", "deck_out", "board_wipe", "card_effect",
             "unknown")
# Loss-tag -> the champion sub-system whose co-tuning it implicates when the gap
# concentrates there (attribution key). ``board_wipe`` -> the 竹式/defensive
# board-wipe thresholds; ``prize_race_lost`` -> the eval-weight/attack lines.
TAG_TO_LAYER = {
    "board_wipe": "takeshiki_defensive_threshold",
    "prize_race_lost": "eval_weight_attack_cotune",
    "deck_out": "eval_weight_attack_cotune",
    "card_effect": "eval_weight_attack_cotune",
}


# ---------------------------------------------------------------------------
# Aggregation (pure; no engine import) — one (cell, seed) -> counts record
# ---------------------------------------------------------------------------
def aggregate_rows(cell: dict, rows: List[dict], faults: int) -> dict:
    """Fold a ``run_cell`` per-match ``rows`` list into one cell record.

    ``rows`` entries carry ``outcome`` in ``{win, loss, draw}`` and, on losses,
    a ``reason_tag`` (+ a ``wipe_cause`` for board_wipe losses). The champion is
    always agent A, so ``win`` == champion win. Draws are excluded from decided.
    """
    wins = sum(1 for r in rows if r["outcome"] == "win")
    losses = sum(1 for r in rows if r["outcome"] == "loss")
    draws = sum(1 for r in rows if r["outcome"] == "draw")
    loss_by_tag: Dict[str, int] = {}
    bw_by_cause: Dict[str, int] = {}
    for r in rows:
        if r["outcome"] != "loss":
            continue
        tag = r.get("reason_tag") or "unknown"
        loss_by_tag[tag] = loss_by_tag.get(tag, 0) + 1
        if r.get("wipe_cause"):
            bw_by_cause[r["wipe_cause"]] = bw_by_cause.get(r["wipe_cause"], 0) + 1
    decided = wins + losses
    return {
        "cell": cell["id"], "tier": cell["tier"], "anchor": cell["anchor"],
        "opp_agent": cell["agent"],
        "deck": os.path.basename(cell["deck"]) if cell.get("deck")
        else CHAMPION_DECK,
        "wins": wins, "losses": losses, "draws": draws, "faults": int(faults),
        "n": len(rows),
        "winrate": (wins / decided) if decided else None,
        "wilson95": wilson95(wins, decided),
        "loss_by_tag": loss_by_tag, "board_wipe_by_cause": bw_by_cause,
    }


def pool_cells(records: List[dict]) -> List[dict]:
    """Pool per-(cell, seed) records into one aggregate per cell (summed across
    seeds), preserving anchor/tier and re-deriving the pooled Wilson interval."""
    by_cell: Dict[str, dict] = {}
    for r in records:
        c = by_cell.setdefault(r["cell"], {
            "cell": r["cell"], "tier": r["tier"], "anchor": r["anchor"],
            "opp_agent": r["opp_agent"], "deck": r["deck"],
            "wins": 0, "losses": 0, "draws": 0, "faults": 0, "n": 0,
            "loss_by_tag": {}, "board_wipe_by_cause": {}})
        c["wins"] += r["wins"]
        c["losses"] += r["losses"]
        c["draws"] += r["draws"]
        c["faults"] += r["faults"]
        c["n"] += r["n"]
        for tag, v in (r.get("loss_by_tag") or {}).items():
            c["loss_by_tag"][tag] = c["loss_by_tag"].get(tag, 0) + v
        for cause, v in (r.get("board_wipe_by_cause") or {}).items():
            c["board_wipe_by_cause"][cause] = (
                c["board_wipe_by_cause"].get(cause, 0) + v)
    for c in by_cell.values():
        decided = c["wins"] + c["losses"]
        c["decided"] = decided
        c["winrate"] = (c["wins"] / decided) if decided else None
        c["wilson95"] = wilson95(c["wins"], decided)
    return sorted(by_cell.values(), key=lambda c: c["anchor"])


def _solve(cells: List[dict], k: float = DEFAULT_K) -> float:
    """Performance-rating R* for a seed's cells (reuse the gauntlet solver)."""
    from eval.elo_gauntlet import solve_rating
    return solve_rating(
        [{"anchor": c["anchor"], "wins": c["wins"], "losses": c["losses"],
          "draws": c["draws"]} for c in cells], k=k)


# ---------------------------------------------------------------------------
# Field driver (engine imports are lazy / injectable for offline tests)
# ---------------------------------------------------------------------------
def run_field(field: List[dict], seeds: List[int], n: int, budget: float,
              champion_config: dict, field_name: str,
              cell_runner: Optional[Callable] = None,
              rng_factory: Optional[Callable] = None,
              deck_loader: Optional[Callable] = None) -> dict:
    """Run the byte-identical champion through one opponent ``field``.

    * ``cell_runner`` — defaults to ``elo_gauntlet.run_cell`` (imported lazily);
      tests inject a deterministic fake ``(cell, cfg, n, rng, champ_deck,
      field_deck) -> (rows, faults)`` to exercise aggregation without matches.
    * ``champion_config`` is COPIED (never mutated) so ``main.py``'s shipped
      submission path stays byte-identical.

    Cells that carry their own ``deck`` (the holdout foreign decks) make the
    opponent play that deck; cells without one (the frozen mirror field) fall
    back to ``field_deck`` == the champion ``deck.csv``. The champion always
    plays ``deck.csv``.
    """
    cfg = dict(champion_config)
    if cell_runner is None or rng_factory is None or deck_loader is None:
        _prepare_runtime()
        from eval.elo_gauntlet import run_cell, load_deck
        from agents.rng import Rng
        cell_runner = cell_runner or run_cell
        rng_factory = rng_factory or Rng
        deck_loader = deck_loader or load_deck

    champ_deck = deck_loader(CHAMPION_DECK)
    field_deck = champ_deck  # frozen-field mirror opponents play the champ deck

    records: List[dict] = []
    records_by_seed: List[List[dict]] = []
    per_seed_rstar: List[float] = []
    for seed in seeds:
        base = rng_factory(seed)
        seed_records: List[dict] = []
        for cell in field:
            rows, faults = cell_runner(cell, cfg, n, base, champ_deck,
                                       field_deck)
            seed_records.append(aggregate_rows(cell, rows, faults))
        per_seed_rstar.append(_solve(seed_records))
        records_by_seed.append(seed_records)
        records.extend(seed_records)

    pooled = pool_cells(records)
    rating = rating_ci(per_seed_rstar)
    total_faults = sum(c["faults"] for c in pooled)
    total_w = sum(c["wins"] for c in pooled)
    total_l = sum(c["losses"] for c in pooled)
    decided = total_w + total_l
    min_decided = min((c["decided"] for c in pooled), default=0)
    return {
        "field": field_name,
        "cells": pooled,
        "records_by_seed": records_by_seed,
        "per_seed_rstar": list(per_seed_rstar),
        "rating": rating,
        "pooled_winrate": {
            "wins": total_w, "losses": total_l,
            "winrate": (total_w / decided) if decided else None,
            "wilson95": wilson95(total_w, decided), "n_decided": decided},
        "faults_total": total_faults,
        "min_cell_decided": min_decided,
        "loss_by_tag": _sum_loss_tags(pooled),
        "clean": total_faults == 0 and min_decided >= MIN_CELL_N,
    }


def _sum_loss_tags(pooled: List[dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in pooled:
        for tag, v in (c.get("loss_by_tag") or {}).items():
            out[tag] = out.get(tag, 0) + v
    return out


# ---------------------------------------------------------------------------
# Gap statistics (pure)
# ---------------------------------------------------------------------------
def compute_gap(frozen: dict, holdout: dict) -> dict:
    """The frozen->holdout generalization gap in R*.

    ``gap = R*_frozen - R*_holdout`` (a POSITIVE gap means the champion rates
    HIGHER on the co-adapted field than on the leak-free holdout => the frozen
    field flatters it). Paired per seed (same seeds in both arms); significance
    reuses the CV ``improvement_z`` (combined SEM), and we additionally require
    the per-seed gap to be same-signed for robustness.
    """
    f_rs, h_rs = frozen["per_seed_rstar"], holdout["per_seed_rstar"]
    per_seed_gap = [f - h for f, h in zip(f_rs, h_rs)]
    f_r, h_r = frozen["rating"], holdout["rating"]
    gap_mean = (f_r["mean"] - h_r["mean"]) if (
        f_r["mean"] is not None and h_r["mean"] is not None) else None
    z = None
    if f_r.get("sem") is not None and h_r.get("sem") is not None:
        # z of (frozen - holdout); sign preserved (improvement_z is directional)
        z = improvement_z(f_r["mean"], h_r["mean"], f_r["sem"], h_r["sem"])
    all_same_sign = bool(per_seed_gap) and (
        all(g > 0 for g in per_seed_gap) or all(g < 0 for g in per_seed_gap))
    significant = z is not None and abs(z) > Z_IMPROVEMENT and all_same_sign
    gap_ci = None
    if per_seed_gap and len(per_seed_gap) >= 2:
        gc = rating_ci(per_seed_gap)
        gap_ci = gc["ci95"]
    return {
        "gap_mean": gap_mean,
        "per_seed_gap": per_seed_gap,
        "gap_ci95": gap_ci,
        "z": z,
        "z_threshold": Z_IMPROVEMENT,
        "all_seeds_same_sign": all_same_sign,
        "significant": significant,
        "holdout_below_frozen": gap_mean is not None and gap_mean > 0,
    }


# ---------------------------------------------------------------------------
# Layer attribution (pure)
# ---------------------------------------------------------------------------
def attribute(frozen_cells: List[dict], holdout_cells: List[dict]) -> dict:
    """Attribute the gap to a champion sub-system.

    1. Pair each holdout cell with its anchor-matched frozen twin (identical
       agent/budget/anchor; ONLY the opponent deck differs) and report the
       per-tier Δwin-rate + Δnet — this isolates deck co-adaptation.
    2. Compare the pooled loss-tag mix (frozen vs holdout): the tag carrying the
       largest share INCREASE on the holdout names the over-fit sub-system via
       ``TAG_TO_LAYER``.
    3. Compare upset-tier board_wipe drain/cause between the two fields.
    """
    frozen_by_anchor = {c["anchor"]: c for c in frozen_cells}
    per_tier = []
    for h in holdout_cells:
        f = frozen_by_anchor.get(h["anchor"])
        if f is None:
            continue
        dwr = (None if h["winrate"] is None or f["winrate"] is None
               else h["winrate"] - f["winrate"])
        per_tier.append({
            "tier": h["tier"], "anchor": h["anchor"], "opp_agent": h["opp_agent"],
            "frozen_deck": f["deck"], "holdout_deck": h["deck"],
            "frozen_winrate": f["winrate"], "holdout_winrate": h["winrate"],
            "delta_winrate": dwr,
            "frozen_loss_by_tag": dict(f.get("loss_by_tag") or {}),
            "holdout_loss_by_tag": dict(h.get("loss_by_tag") or {}),
        })
    # tier where the champion drops the most going frozen -> holdout
    drops = [t for t in per_tier if t["delta_winrate"] is not None]
    worst_tier = min(drops, key=lambda t: t["delta_winrate"]) if drops else None

    # loss-tag mix shift (share of decided-losses moving frozen -> holdout)
    frozen_mix = _loss_mix(frozen_cells)
    holdout_mix = _loss_mix(holdout_cells)
    tag_share_delta = {tag: holdout_mix["share"].get(tag, 0.0)
                       - frozen_mix["share"].get(tag, 0.0)
                       for tag in set(frozen_mix["share"]) | set(holdout_mix["share"])}
    # count shift matters too (a bigger absolute # of losses off the co-adapted
    # surface), so rank by absolute-count increase to pick the dominant tag.
    tag_count_delta = {tag: holdout_mix["count"].get(tag, 0)
                       - frozen_mix["count"].get(tag, 0)
                       for tag in set(frozen_mix["count"]) | set(holdout_mix["count"])}
    dominant_tag = None
    if tag_count_delta:
        cand = max(tag_count_delta, key=lambda t: tag_count_delta[t])
        if tag_count_delta[cand] > 0:
            dominant_tag = cand
    dominant_layer = TAG_TO_LAYER.get(dominant_tag) if dominant_tag else None

    # board_wipe upset drain per field (reuse the gauntlet decomposition)
    bw = {"frozen": _upset_board_wipe(frozen_cells),
          "holdout": _upset_board_wipe(holdout_cells)}

    # If no single loss-tag dominates but the matched-tier win-rate broadly
    # drops, the over-fit is deck-dependence rather than a champion sub-system.
    mean_matched_drop = (
        sum(t["delta_winrate"] for t in drops) / len(drops) if drops else None)
    if dominant_layer is None and mean_matched_drop is not None and (
            mean_matched_drop < 0):
        dominant_layer = "deck_dependence"

    return {
        "per_tier_deck_isolation": per_tier,
        "worst_matched_tier": worst_tier,
        "mean_matched_delta_winrate": mean_matched_drop,
        "loss_tag_share_delta": tag_share_delta,
        "loss_tag_count_delta": tag_count_delta,
        "dominant_loss_tag": dominant_tag,
        "dominant_layer": dominant_layer,
        "upset_board_wipe": bw,
    }


def _loss_mix(cells: List[dict]) -> dict:
    counts: Dict[str, int] = {}
    for c in cells:
        for tag, v in (c.get("loss_by_tag") or {}).items():
            counts[tag] = counts.get(tag, 0) + v
    total = sum(counts.values())
    share = {t: (v / total if total else 0.0) for t, v in counts.items()}
    return {"count": counts, "share": share, "total": total}


def _upset_board_wipe(cells: List[dict]) -> dict:
    """Upset-tier (anchor < R*) board_wipe drain + causes, via the gauntlet
    decomposition. R* is re-solved from these pooled cells."""
    from eval.elo_gauntlet import decompose, upset_board_wipe_breakdown
    r_star = _solve(cells)
    dec = decompose(cells, r_star)
    return upset_board_wipe_breakdown(dec)


# ---------------------------------------------------------------------------
# Verdict (pure)
# ---------------------------------------------------------------------------
def verdict(gap: dict, attribution: dict) -> dict:
    """Judge over-fit vs true saturation and name the next-cycle focus.

    * gap significant (z>4, same sign) AND holdout below frozen => the frozen-
      field "saturation" is OVER-FIT-driven; focus the next forward axis on the
      attributed layer, measured on the leak-free CV.
    * otherwise => the saturation is TRUE (a new-holdout re-evaluation of the
      SOT-2282 inconclusive verdict); further local tuning on the frozen field
      is not the lever — escalate the ladder (data/architecture/external).
    """
    if gap["significant"] and gap["holdout_below_frozen"]:
        return {
            "conclusion": "frozen_field_saturation_is_overfit",
            "label": "凍結field飽和は過適応由来",
            "focus_layer": attribution["dominant_layer"],
            "worst_tier": (attribution["worst_matched_tier"] or {}).get("tier"),
            "rationale": (
                "R* gap frozen->holdout is significant (z>4, same sign every "
                "seed) and the champion rates lower on the leak-free field: the "
                "apparent frozen-field ceiling is an artifact of co-adaptation. "
                "Next cycle should push the attributed layer on the leak-free CV."),
        }
    # else branch: NOT over-fit-driven. Two sub-cases share the "saturation is
    # true" conclusion (the frozen-field ceiling is not a co-adaptation artifact)
    # but differ in why, so report the accurate rationale for each.
    if gap["significant"]:
        # Significant gap in the REVERSE direction (holdout ABOVE frozen): the
        # champion rates HIGHER on the leak-free foreign field than on the
        # co-adapted mirror field, i.e. it is not over-fit to the frozen field —
        # if anything the co-adapted mirror field is the HARDER surface.
        rationale = (
            "R* gap is significant (z>4, same sign every seed) but in the "
            "REVERSE direction — the champion rates HIGHER on the leak-free "
            "holdout than on the co-adapted frozen field, so the frozen-field "
            "ceiling is NOT an over-fit artifact (the co-adapted mirror field is "
            "the harder surface). The frozen-field saturation is a genuine "
            "hard-opponent ceiling, not co-adaptation. Local tuning on the "
            "frozen field is not the lever — escalate the ladder "
            "(data/architecture/external).")
    else:
        rationale = (
            "No significant R* gap between the co-adapted field and the leak-"
            "free holdout: the frozen-field saturation is real (a new-holdout "
            "re-evaluation of SOT-2282). Local tuning on the frozen field is "
            "not the lever — escalate the ladder (data/architecture/external).")
    return {
        "conclusion": "saturation_is_true",
        "label": "飽和は真",
        "focus_layer": None,
        "worst_tier": (attribution["worst_matched_tier"] or {}).get("tier"),
        "rationale": rationale,
    }


# ---------------------------------------------------------------------------
# Report assembly + driver
# ---------------------------------------------------------------------------
def build_report(frozen: dict, holdout: dict, seeds: List[int], n: int,
                 budget: float, disjointness: dict,
                 recorded_at: Optional[str] = None) -> dict:
    gap = compute_gap(frozen, holdout)
    attribution = attribute(frozen["cells"], holdout["cells"])
    v = verdict(gap, attribution)
    return {
        "harness": "generalization_gap_diagnostic",
        "issue": "SOT-2558",
        "recordedAt": recorded_at,
        "seeds": list(seeds),
        "n_per_cell": n,
        "budget_s": budget,
        "champion_entry": CHAMPION_ENTRY,
        "champion_deck": CHAMPION_DECK,
        "disjointness": disjointness,
        "frozen": frozen,
        "holdout": holdout,
        "gap": gap,
        "attribution": attribution,
        "verdict": v,
        "gate": {
            "frozen_clean": frozen["clean"],
            "holdout_clean": holdout["clean"],
            "faults_zero": frozen["faults_total"] == 0
            and holdout["faults_total"] == 0,
            "leak_free": disjointness["leak_free"],
            "pass": frozen["clean"] and holdout["clean"]
            and disjointness["leak_free"],
        },
    }


def run_diagnostic(seeds: Optional[List[int]] = None, n: int = 16,
                   budget: float = DEFAULT_BUDGET,
                   champion_config: Optional[dict] = None,
                   cell_runner: Optional[Callable] = None,
                   rng_factory: Optional[Callable] = None,
                   deck_loader: Optional[Callable] = None,
                   recorded_at: Optional[str] = None) -> dict:
    """Run the full frozen-vs-holdout gap diagnostic and return the report.

    The champion config is a COPY of ``FABLE_CONFIG`` (with ``budget`` applied);
    both fields share it. The holdout pool/seeds are guarded by
    :func:`assert_disjoint` BEFORE any compute is spent.
    """
    if seeds is None:
        seeds = holdout_seeds(3)
    seeds = list(seeds)

    if champion_config is None:
        _prepare_runtime()
        from main import FABLE_CONFIG
        champion_config = {**FABLE_CONFIG, "time_budget_s": budget}
    else:
        champion_config = {**champion_config, "time_budget_s": budget}

    holdout_pool = build_holdout_pool(budget, champion_config=champion_config)
    disjointness = assert_disjoint(holdout_pool, seeds, budget)  # raises on leak

    if cell_runner is None or rng_factory is None or deck_loader is None:
        _prepare_runtime()
    from eval.elo_gauntlet import build_field  # pure: list of dicts, engine-free
    # The gap is a PAIRED measurement solved over the SET OF ANCHORS PRESENT IN
    # BOTH arms, so its sole moving axis stays the opponent's deck (mirror champ
    # deck vs foreign held-out deck). Two asymmetries are dropped to that shared
    # bracket:
    #   * build_field carries floor anchors random@1000 / rule@1230 with NO
    #     holdout twin (dropped from the frozen arm — the original SOT-2558 case);
    #   * SOT-2575 re-anchored the holdout pool with a NEW anti-ex/single-prize
    #     cell (Crustle @1520) that has no frozen mirror twin, so it is dropped
    #     from the *holdout* arm of the paired gap (symmetric to the floor drop).
    # Keeping either unpaired anchor would solve one arm over a wider bracket than
    # the other — a field-composition confound on R*. The FULL re-anchored pool is
    # still what assert_disjoint gates above and what the primary cv_holdout KPI
    # path measures; only this paired diagnostic restricts to the shared anchors.
    # attribute() already pairs strictly by anchor.
    frozen_all = build_field(budget, include_elite=True)
    frozen_anchors = {c["anchor"] for c in frozen_all}
    holdout_anchors = {c["anchor"] for c in holdout_pool}
    paired_anchors = frozen_anchors & holdout_anchors
    frozen_field = [c for c in frozen_all if c["anchor"] in paired_anchors]
    holdout_paired = [c for c in holdout_pool if c["anchor"] in paired_anchors]

    frozen = run_field(frozen_field, seeds, n, budget, champion_config,
                       "frozen_elo_gauntlet", cell_runner=cell_runner,
                       rng_factory=rng_factory, deck_loader=deck_loader)
    holdout = run_field(holdout_paired, seeds, n, budget, champion_config,
                        "leak_free_holdout", cell_runner=cell_runner,
                        rng_factory=rng_factory, deck_loader=deck_loader)
    return build_report(frozen, holdout, seeds, n, budget, disjointness,
                        recorded_at=recorded_at)


def _prepare_runtime() -> None:
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    if os.path.abspath(os.getcwd()) != os.path.abspath(REPO):
        os.chdir(REPO)


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------
def _fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def print_report(rep: dict) -> None:
    g, a, v = rep["gap"], rep["attribution"], rep["verdict"]
    fr, ho = rep["frozen"], rep["holdout"]
    print("=" * 72)
    print(f"GENERALIZATION-GAP DIAGNOSTIC (SOT-2558)  seeds={rep['seeds']} "
          f"n/cell={rep['n_per_cell']} budget={rep['budget_s']}s")
    dj = rep["disjointness"]
    print(f"  leak_free={dj['leak_free']} (opp={dj['opponent_overlap']} "
          f"deck={dj['deck_overlap']} seed={dj['seed_overlap']})")
    print(f"  R*_frozen  = {_fmt(fr['rating']['mean'])}  "
          f"95%CI=[{_fmt((fr['rating']['ci95'] or [None])[0])}, "
          f"{_fmt((fr['rating']['ci95'] or [None, None])[1])}]  "
          f"per-seed={[round(x,1) for x in fr['per_seed_rstar']]}")
    print(f"  R*_holdout = {_fmt(ho['rating']['mean'])}  "
          f"95%CI=[{_fmt((ho['rating']['ci95'] or [None])[0])}, "
          f"{_fmt((ho['rating']['ci95'] or [None, None])[1])}]  "
          f"per-seed={[round(x,1) for x in ho['per_seed_rstar']]}")
    print(f"  GAP (frozen-holdout) = {_fmt(g['gap_mean'])}  "
          f"per-seed={[round(x,1) for x in g['per_seed_gap']]}  "
          f"z={_fmt(g['z'],2)} (thr {g['z_threshold']})  "
          f"same_sign={g['all_seeds_same_sign']}  SIGNIFICANT={g['significant']}")
    print(f"  faults: frozen={fr['faults_total']} holdout={ho['faults_total']}  "
          f"min_cell_decided: frozen={fr['min_cell_decided']} "
          f"holdout={ho['min_cell_decided']}  GATE_PASS={rep['gate']['pass']}")
    print("  --- per-tier deck-isolation (anchor-matched; only deck differs) ---")
    for t in a["per_tier_deck_isolation"]:
        print(f"    {t['tier']:<10} anchor={t['anchor']:.0f} "
              f"{t['opp_agent']:<15} wr frozen={_fmt(t['frozen_winrate'],3)} "
              f"holdout={_fmt(t['holdout_winrate'],3)} "
              f"Δ={_fmt(t['delta_winrate'],3)}")
    print(f"  loss-tag count Δ (holdout-frozen): {a['loss_tag_count_delta']}")
    print(f"  dominant loss-tag: {a['dominant_loss_tag']} -> "
          f"layer={a['dominant_layer']}")
    print(f"  upset board_wipe net  frozen={_fmt(a['upset_board_wipe']['frozen']['net'])} "
          f"holdout={_fmt(a['upset_board_wipe']['holdout']['net'])}")
    print(f"  VERDICT: {v['label']} ({v['conclusion']})  "
          f"focus_layer={v['focus_layer']}  worst_tier={v['worst_tier']}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def cmd_run(args) -> None:
    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else holdout_seeds(args.k_seeds))
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"seeds must be distinct, got {seeds}")
    rep = run_diagnostic(seeds=seeds, n=args.n, budget=args.budget,
                         recorded_at=_now())
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2, sort_keys=True)
        print(f"wrote gap report -> {args.out}")
    print_report(rep)


def cmd_summary(args) -> None:
    with open(args.path) as f:
        rep = json.load(f)
    print_report(rep)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the frozen-vs-holdout gap diagnostic")
    r.add_argument("--n", type=int, default=16, help="matches per cell per seed")
    r.add_argument("--seeds", type=str, default="",
                   help="comma seeds (>= 9_100_000); default holdout band")
    r.add_argument("--k-seeds", type=int, default=3,
                   help="number of held-out seeds when --seeds omitted")
    r.add_argument("--budget", type=float, default=DEFAULT_BUDGET,
                   help="champion per-move time budget (s)")
    r.add_argument("--out", type=str, default="",
                   help="write the JSON report here")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("summary", help="re-print a recorded report")
    s.add_argument("path", help="path to a gap report JSON")
    s.set_defaults(func=cmd_summary)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
