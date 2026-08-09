"""CV↔public gap diagnostic (SOT-2543): the THIRD leg of the gap picture.

WHY THIS EXISTS (escalation-ladder rung 3 — generalization-gap diagnosis)
-------------------------------------------------------------------------
``eval/gap_diagnostic.py`` (SOT-2558) measures the champion on TWO local
opponent fields and reports the frozen↔holdout R* gap. SOT-2557 established the
leak-free CV harness (``eval/cv_holdout.py``) and reserved a hook
(``cv_holdout.cv_public_record``, ``order_consistent=None``) with the contract
"on CV↔public divergence, trust the pessimistic side = CV", to be *supplied in a
later cycle*. THIS module is that later cycle: it adds the **third leg — the real
public LB** — and quantifies the divergence between the local proxies (frozen R*,
leak-free holdout R*) and the real public leaderboard so the next cycle can decide
**"continue local A/B" vs "re-anchor the oracle"** (the escalation-ladder step-3
call).

The three signals it produces (all pure / offline-computable):

1. **frozen − holdout gap** (over-fit amount): a POSITIVE gap means the co-adapted
   frozen field rates the champion HIGHER than the leak-free holdout, i.e. the
   frozen field FLATTERS it (over-fit proxy). (SOT-2558 measured this NEGATIVE:
   the co-adapted mirror is the harder surface — over-fit refuted.)
2. **public trend**: is the real public score getting WORSE over time
   (direction-aware for ``relative_rating``: higher score = better, so a declining
   series is worsening)?
3. **CV↔public order agreement** (playbook "CV と LB は同じオーダーか"): does the
   champion's standing implied by the local CV agree with its standing on the real
   public LB? If the CV says "near top of field" (high held-out win-rate) while the
   public LB says "bottom quartile", the CV absolute level OVER-READS — the exact
   caveat SOT-2557 flagged (the held-out opponents are weaker than the real ladder).

DRIFT VERDICT (explicit, unit-tested rules)
-------------------------------------------
* ``public worsening`` AND ``local CV non-regressed``  => **oracle drift /
  generalization gap suspected** — the local proxy is saturated/blind while the
  real ladder drops. Recommendation: **re-anchor** (strengthen the holdout toward
  real-field strength / rebuild the oracle) instead of more local A/B.
* CV↔public order divergent with CV HIGHER  => the CV over-reads the absolute
  level; trust CV pessimistically (same re-anchor recommendation).
* frozen−holdout gap significant AND frozen over-reads  => the *frozen* field is
  an over-fit proxy; prefer the holdout as the primary judge (already the SOT-2541
  contract).
* otherwise  => CV and public agree => the local CV is trustworthy; **continue
  local A/B**.

DIAGNOSTIC-ONLY / exec-COMPAT
-----------------------------
``main.py`` / ``deck.csv`` are NEVER touched. This module is pure Python with NO
engine import: it consumes a recorded ``gap_diagnostic`` report JSON (or explicit
R* numbers) plus a public-LB history JSONL, so it is fully offline / unit-testable
and performs NO Kaggle submission. It records the gap as a time series
(``docs/ai/kaggle/cv_public_gap.jsonl``) so the value the SOT-2557 hook reserved is
now supplied to future cycles.

Usage (from the repo root)::

    # compute the CV<->public gap from a recorded gap_diagnostic report + LB history
    python3 analysis/cv_public_gap.py report \
        --gap-report docs/gap_diagnostic/sot2558_gap.json \
        --public-history docs/ai/kaggle/public_lb_history.jsonl \
        --append docs/ai/kaggle/cv_public_gap.jsonl \
        --out docs/cv_public_gap/sot2543_gap.json

    # re-print a recorded report
    python3 analysis/cv_public_gap.py summary docs/cv_public_gap/sot2543_gap.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Reuse the leak-free CV statistics (combined-SEM z, the z>4 discipline threshold)
# so the frozen↔holdout significance test is byte-identical to SOT-2557/2558.
from eval.cv_holdout import improvement_z, Z_IMPROVEMENT  # noqa: E402

# pokemon-tcg-ai-battle is a relative_rating competition => higher score = better.
SCORE_DIRECTION_HIGHER = "higher_is_better"
SCORE_DIRECTION_LOWER = "lower_is_better"

DEFAULT_PUBLIC_HISTORY = "docs/ai/kaggle/public_lb_history.jsonl"
DEFAULT_TIMESERIES = "docs/ai/kaggle/cv_public_gap.jsonl"

# |cv_standing - public_standing| within this band => "same region of the field"
# (order-consistent). Standing is in [0,1], 1 = top of field. 0.15 ≈ one and a
# half deciles; a divergence larger than that is a real order disagreement.
ORDER_TOL = 0.15


# ---------------------------------------------------------------------------
# Public-LB history (time series of the REAL leaderboard)
# ---------------------------------------------------------------------------
def load_public_history(path: str) -> List[dict]:
    """Load a public-LB history JSONL (one submission observation per line).

    Each record carries at least ``score``; optionally ``seq`` (explicit order),
    ``observedAt``, ``rank``, ``field_size``, ``standing`` (0..1, 1=top). Records
    are returned time-ordered by ``seq`` when present, else by ``observedAt``,
    else in file order. Blank lines are skipped."""
    recs: List[dict] = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r.setdefault("_line", i)
            recs.append(r)
    recs.sort(key=lambda r: (r.get("seq") is None, r.get("seq", 0),
                             r.get("observedAt") or "", r["_line"]))
    for r in recs:
        r.pop("_line", None)
    return recs


def latest_public(history: List[dict]) -> Optional[dict]:
    """The most recent observation with a numeric ``score`` (else None)."""
    scored = [h for h in history if h.get("score") is not None]
    return scored[-1] if scored else None


def public_standing(record: Optional[dict]) -> Optional[float]:
    """Champion standing on the public LB in [0,1] (1 = top of field).

    Prefers an explicit ``standing``; else derives it from ``rank`` +
    ``field_size`` as ``1 - (rank-1)/(field_size-1)`` (rank 1 => 1.0, last => 0.0).
    Returns None when neither is available."""
    if record is None:
        return None
    if record.get("standing") is not None:
        return float(record["standing"])
    rank, size = record.get("rank"), record.get("field_size")
    if rank is not None and size is not None and size > 1:
        return max(0.0, min(1.0, 1.0 - (float(rank) - 1.0) / (float(size) - 1.0)))
    return None


def public_trend(history: List[dict],
                 direction: str = SCORE_DIRECTION_HIGHER) -> dict:
    """Direction-aware trend of the public score series over time.

    ``raw_monotone`` describes the raw score path (``declining`` / ``improving`` /
    ``flat`` / ``mixed``); ``worsening_monotone`` and ``net_worse`` re-interpret it
    for the competition direction (for ``higher_is_better`` a *declining* score is
    worsening). ``strictly_monotone`` is True only when every step moves the same
    non-zero way."""
    scores = [float(h["score"]) for h in history if h.get("score") is not None]
    n = len(scores)
    if n == 0:
        return {"n": 0, "first": None, "last": None, "delta": None,
                "raw_monotone": None, "worsening_monotone": False,
                "net_worse": False, "strictly_monotone": False,
                "direction": direction}
    first, last = scores[0], scores[-1]
    delta = last - first
    diffs = [b - a for a, b in zip(scores, scores[1:])]
    nonpos = all(d <= 0 for d in diffs)
    nonneg = all(d >= 0 for d in diffs)
    any_neg = any(d < 0 for d in diffs)
    any_pos = any(d > 0 for d in diffs)
    if not diffs or (nonpos and nonneg):          # 0 or 1 point, or all-equal
        raw = "flat"
    elif nonpos and any_neg:
        raw = "declining"
    elif nonneg and any_pos:
        raw = "improving"
    else:
        raw = "mixed"
    higher_better = direction != SCORE_DIRECTION_LOWER
    if higher_better:
        net_worse = delta < 0
        worsening_monotone = raw == "declining"
    else:
        net_worse = delta > 0
        worsening_monotone = raw == "improving"
    strictly_monotone = bool(diffs) and (
        all(d < 0 for d in diffs) or all(d > 0 for d in diffs))
    return {"n": n, "first": first, "last": last, "delta": delta,
            "raw_monotone": raw, "worsening_monotone": worsening_monotone,
            "net_worse": net_worse, "strictly_monotone": strictly_monotone,
            "direction": direction}


# ---------------------------------------------------------------------------
# Frozen ↔ holdout R* gap (the over-fit leg)
# ---------------------------------------------------------------------------
def frozen_holdout_gap(frozen_rstar: Optional[float],
                       holdout_rstar: Optional[float],
                       frozen_sem: Optional[float] = None,
                       holdout_sem: Optional[float] = None,
                       z_threshold: float = Z_IMPROVEMENT) -> dict:
    """``gap = frozen - holdout``. POSITIVE => the co-adapted frozen field rates
    the champion HIGHER than the leak-free holdout (frozen FLATTERS it = over-fit
    proxy). Significance reuses the CV combined-SEM z with the z>4 discipline."""
    gap = (None if frozen_rstar is None or holdout_rstar is None
           else frozen_rstar - holdout_rstar)
    z = None
    if (frozen_rstar is not None and holdout_rstar is not None
            and frozen_sem is not None and holdout_sem is not None):
        z = improvement_z(frozen_rstar, holdout_rstar, frozen_sem, holdout_sem)
    significant = z is not None and abs(z) > z_threshold
    return {
        "frozen_rstar": frozen_rstar,
        "holdout_rstar": holdout_rstar,
        "gap": gap,
        "z": z,
        "z_threshold": z_threshold,
        "significant": significant,
        # frozen over-reads only when it rates the champion strictly higher.
        "frozen_over_reads": gap is not None and gap > 0,
    }


# ---------------------------------------------------------------------------
# CV ↔ public order agreement (the "same order?" leg)
# ---------------------------------------------------------------------------
def cv_public_order(cv_standing: Optional[float],
                    public_standing_val: Optional[float],
                    tol: float = ORDER_TOL) -> dict:
    """Do the local CV and the real public LB place the champion in the SAME
    region of the field? ``divergence = cv_standing - public_standing``; POSITIVE
    => the CV rates the champion HIGHER than the public reality (CV over-reads).
    ``order_consistent`` stays None when either standing is unavailable."""
    if cv_standing is None or public_standing_val is None:
        return {"cv_standing": cv_standing,
                "public_standing": public_standing_val,
                "divergence": None, "order_consistent": None,
                "cv_higher": None, "tol": tol}
    div = cv_standing - public_standing_val
    return {"cv_standing": cv_standing, "public_standing": public_standing_val,
            "divergence": div, "order_consistent": abs(div) <= tol,
            "cv_higher": div > 0, "tol": tol}


# ---------------------------------------------------------------------------
# Drift verdict (explicit rules; pure)
# ---------------------------------------------------------------------------
def drift_verdict(fh_gap: dict, ptrend: dict, order: dict,
                  cv_nonregressed: bool = True) -> dict:
    """Judge oracle-drift / generalization-gap and name the next-cycle call.

    ``cv_nonregressed`` = the local CV R* has NOT declined across cycles (default
    True; SOT-2557/2559 hold the holdout R* stable/up at ~1897–1955). The rules,
    in priority order:

    1. public worsening AND local CV non-regressed  => oracle drift suspected.
    2. CV↔public order divergent with CV higher      => CV over-reads absolute level.
       (1) and (2) both conclude "oracle_drift_or_generalization_gap" =>
       recommendation ``re_anchor``.
    3. frozen↔holdout gap significant AND frozen over-reads => the frozen field is
       an over-fit proxy => recommendation ``prefer_holdout_primary``.
    4. otherwise => CV and public agree => recommendation ``continue_local_ab``.
    """
    public_worsening = bool(
        ptrend.get("worsening_monotone") or ptrend.get("net_worse"))
    oracle_drift = public_worsening and cv_nonregressed
    cv_over_reads = (order.get("order_consistent") is False
                     and bool(order.get("cv_higher")))
    frozen_overfit = bool(fh_gap.get("significant")
                          and fh_gap.get("frozen_over_reads"))

    signals = {
        "public_worsening": public_worsening,
        "cv_nonregressed": cv_nonregressed,
        "oracle_drift_suspected": oracle_drift,
        "cv_over_reads_absolute": cv_over_reads,
        "frozen_overfit_proxy": frozen_overfit,
    }

    if oracle_drift or cv_over_reads:
        why = []
        if oracle_drift:
            why.append(
                "public score is worsening over time while the local CV R* has "
                "not regressed — the local proxy is saturated/blind to the real "
                "ladder drop")
        if cv_over_reads:
            why.append(
                "the CV places the champion near the top of the field "
                f"(standing={_fmt(order.get('cv_standing'), 3)}) while the public "
                f"LB places it far lower (standing={_fmt(order.get('public_standing'), 3)}) "
                "— the leak-free holdout opponents are weaker than the real ladder, "
                "so the CV absolute level over-reads")
        return {
            "conclusion": "oracle_drift_or_generalization_gap",
            "label": "oracleドリフト/汎化ギャップの疑い",
            "recommendation": "re_anchor",
            "recommendation_ja": (
                "局所A/Bを続けず再アンカリングへ — holdoutを実ラダー強度へ強化/"
                "oracle再構築してから昇格を判断する（乖離時は悲観側=CVを信じる）"),
            "signals": signals,
            "rationale": "; ".join(why),
        }
    if frozen_overfit:
        return {
            "conclusion": "frozen_overfit_proxy",
            "label": "凍結fieldは過適応proxy",
            "recommendation": "prefer_holdout_primary",
            "recommendation_ja": (
                "凍結fieldがchampionを過大評価（過適応）— 一次judgeはleak-free "
                "holdoutを用いる（SOT-2541契約どおり）"),
            "signals": signals,
            "rationale": (
                "the frozen co-adapted field rates the champion significantly "
                f"higher than the leak-free holdout (gap={_fmt(fh_gap.get('gap'))}, "
                f"z={_fmt(fh_gap.get('z'), 2)}>{fh_gap.get('z_threshold')}): the "
                "frozen R* is an over-fit proxy"),
        }
    return {
        "conclusion": "cv_public_consistent",
        "label": "CV↔public 整合",
        "recommendation": "continue_local_ab",
        "recommendation_ja": (
            "CVとpublicが整合 — 局所CV上のA/Bを継続してよい（前進軸を探索）"),
        "signals": signals,
        "rationale": (
            "public is not worsening (or the CV also reflects it) and the CV↔public "
            "order is consistent — the local CV is trustworthy for promotion"),
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
def build_report(*, frozen_rstar: Optional[float], holdout_rstar: Optional[float],
                 frozen_sem: Optional[float] = None,
                 holdout_sem: Optional[float] = None,
                 cv_standing: Optional[float] = None,
                 public_history: Optional[List[dict]] = None,
                 direction: str = SCORE_DIRECTION_HIGHER,
                 cv_nonregressed: bool = True,
                 seeds: Optional[List[int]] = None,
                 source_gap_report: Optional[str] = None,
                 order_tol: float = ORDER_TOL,
                 recorded_at: Optional[str] = None) -> dict:
    """Assemble the three-leg CV↔public gap report + drift verdict."""
    public_history = public_history or []
    latest = latest_public(public_history)
    pstanding = public_standing(latest)
    ptrend = public_trend(public_history, direction=direction)
    fh_gap = frozen_holdout_gap(frozen_rstar, holdout_rstar, frozen_sem,
                                holdout_sem)
    order = cv_public_order(cv_standing, pstanding, tol=order_tol)
    verdict = drift_verdict(fh_gap, ptrend, order, cv_nonregressed=cv_nonregressed)
    return {
        "harness": "cv_public_gap",
        "issue": "SOT-2543",
        "recordedAt": recorded_at,
        "score_direction": direction,
        "seeds": list(seeds) if seeds else None,
        "source_gap_report": source_gap_report,
        "three_leg": {
            "frozen_rstar": frozen_rstar,
            "holdout_rstar": holdout_rstar,
            "public_latest_score": (latest or {}).get("score"),
            "public_latest_rank": (latest or {}).get("rank"),
            "public_standing": pstanding,
            "cv_standing": cv_standing,
        },
        "frozen_holdout_gap": fh_gap,
        "public_trend": ptrend,
        "cv_public_order": order,
        "verdict": verdict,
        "gate": {
            # A gap report is well-formed when both proxy legs and at least one
            # public observation are present (the drift call rests on all three).
            "has_frozen": frozen_rstar is not None,
            "has_holdout": holdout_rstar is not None,
            "has_public": bool(public_history) and latest is not None,
            "pass": frozen_rstar is not None and holdout_rstar is not None
            and latest is not None,
        },
    }


def report_from_gap_diagnostic(gap_report_path: str,
                               public_history_path: str,
                               direction: str = SCORE_DIRECTION_HIGHER,
                               cv_standing: Optional[float] = None,
                               cv_nonregressed: bool = True,
                               order_tol: float = ORDER_TOL,
                               recorded_at: Optional[str] = None) -> dict:
    """Build the report from a recorded ``eval/gap_diagnostic.py`` report JSON and
    a public-LB history JSONL. ``cv_standing`` defaults to the holdout pooled
    win-rate (share of the held-out field the champion beats)."""
    with open(gap_report_path) as f:
        gap = json.load(f)
    fr = (gap.get("frozen") or {}).get("rating") or {}
    ho = (gap.get("holdout") or {}).get("rating") or {}
    if cv_standing is None:
        cv_standing = (((gap.get("holdout") or {}).get("pooled_winrate") or {})
                       .get("winrate"))
    history = load_public_history(public_history_path)
    return build_report(
        frozen_rstar=fr.get("mean"), holdout_rstar=ho.get("mean"),
        frozen_sem=fr.get("sem"), holdout_sem=ho.get("sem"),
        cv_standing=cv_standing, public_history=history, direction=direction,
        cv_nonregressed=cv_nonregressed, seeds=gap.get("seeds"),
        source_gap_report=os.path.basename(gap_report_path),
        order_tol=order_tol, recorded_at=recorded_at)


# ---------------------------------------------------------------------------
# Time series (supply the gap value to future cycles)
# ---------------------------------------------------------------------------
def timeseries_record(report: dict) -> dict:
    """Compact one-line JSONL record of the gap for the time series."""
    tl, g, t, o, v = (report["three_leg"], report["frozen_holdout_gap"],
                      report["public_trend"], report["cv_public_order"],
                      report["verdict"])
    return {
        "recordedAt": report.get("recordedAt"),
        "issue": report.get("issue"),
        "frozen_rstar": tl["frozen_rstar"],
        "holdout_rstar": tl["holdout_rstar"],
        "frozen_holdout_gap": g["gap"],
        "frozen_holdout_z": g["z"],
        "public_latest_score": tl["public_latest_score"],
        "public_latest_rank": tl["public_latest_rank"],
        "public_raw_monotone": t["raw_monotone"],
        "public_worsening": bool(t["worsening_monotone"] or t["net_worse"]),
        "cv_standing": o["cv_standing"],
        "public_standing": o["public_standing"],
        "cv_public_divergence": o["divergence"],
        "order_consistent": o["order_consistent"],
        "conclusion": v["conclusion"],
        "recommendation": v["recommendation"],
    }


def append_timeseries(path: str, record: dict) -> None:
    """Append one gap record to the time-series JSONL (created if absent)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------
def _fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def print_report(rep: dict) -> None:
    tl, g, t = rep["three_leg"], rep["frozen_holdout_gap"], rep["public_trend"]
    o, v = rep["cv_public_order"], rep["verdict"]
    print("=" * 72)
    print(f"CV↔PUBLIC GAP DIAGNOSTIC (SOT-2543)  dir={rep['score_direction']}  "
          f"seeds={rep.get('seeds')}  src={rep.get('source_gap_report')}")
    print("  --- three legs ---")
    print(f"  R*_frozen  = {_fmt(tl['frozen_rstar'])}")
    print(f"  R*_holdout = {_fmt(tl['holdout_rstar'])}  "
          f"cv_standing={_fmt(o['cv_standing'], 3)}")
    print(f"  public LB  = score {_fmt(tl['public_latest_score'])} "
          f"rank {tl['public_latest_rank']}  "
          f"public_standing={_fmt(o['public_standing'], 3)}")
    print("  --- legs ---")
    print(f"  frozen-holdout gap = {_fmt(g['gap'])}  z={_fmt(g['z'], 2)}"
          f"(thr {g['z_threshold']})  significant={g['significant']}  "
          f"frozen_over_reads={g['frozen_over_reads']}")
    print(f"  public trend: raw={t['raw_monotone']} "
          f"worsening_monotone={t['worsening_monotone']} "
          f"net_worse={t['net_worse']} (first={_fmt(t['first'])} "
          f"last={_fmt(t['last'])} Δ={_fmt(t['delta'])})")
    print(f"  CV↔public order: divergence={_fmt(o['divergence'], 3)} "
          f"consistent={o['order_consistent']} cv_higher={o['cv_higher']} "
          f"(tol={o['tol']})")
    print(f"  VERDICT: {v['label']} ({v['conclusion']})")
    print(f"    -> recommendation: {v['recommendation']} — {v['recommendation_ja']}")
    print(f"    rationale: {v['rationale']}")
    print(f"  gate_pass={rep['gate']['pass']}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def cmd_report(args) -> int:
    direction = (SCORE_DIRECTION_LOWER if args.lower_is_better
                 else SCORE_DIRECTION_HIGHER)
    rep = report_from_gap_diagnostic(
        args.gap_report, args.public_history, direction=direction,
        cv_standing=args.cv_standing, cv_nonregressed=not args.cv_regressed,
        order_tol=args.order_tol, recorded_at=_now())
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2, sort_keys=True)
        print(f"wrote gap report -> {args.out}")
    if args.append:
        append_timeseries(args.append, timeseries_record(rep))
        print(f"appended time-series record -> {args.append}")
    print_report(rep)
    return 0


def cmd_summary(args) -> int:
    with open(args.path) as f:
        rep = json.load(f)
    print_report(rep)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="compute the CV↔public gap report")
    r.add_argument("--gap-report", required=True,
                   help="path to an eval/gap_diagnostic.py report JSON")
    r.add_argument("--public-history", default=DEFAULT_PUBLIC_HISTORY,
                   help="path to the public-LB history JSONL")
    r.add_argument("--cv-standing", type=float, default=None,
                   help="override CV standing in [0,1] (default: holdout win-rate)")
    r.add_argument("--cv-regressed", action="store_true",
                   help="mark the local CV R* as having regressed across cycles")
    r.add_argument("--lower-is-better", action="store_true",
                   help="public score is lower-is-better (default: higher)")
    r.add_argument("--order-tol", type=float, default=ORDER_TOL,
                   help="|cv-public| standing tolerance for order-consistency")
    r.add_argument("--append", default="",
                   help="append a time-series record to this JSONL")
    r.add_argument("--out", default="", help="write the full JSON report here")
    r.set_defaults(func=cmd_report)

    s = sub.add_parser("summary", help="re-print a recorded report")
    s.add_argument("path", help="path to a cv_public_gap report JSON")
    s.set_defaults(func=cmd_summary)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
