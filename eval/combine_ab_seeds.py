#!/usr/bin/env python3
"""Combine two paired leak-free CV A/B runs (independent seed bands) into ONE
higher-power pooled verdict.

SOT-2577: SOT-2559 measured the SearchScorer leaf at 3 seeds x n=8 (z=3.70<4).
This pools the pre-registered screen band (3 seeds) with the confirm band
(3 seeds) into a single 6-seed estimate and re-estimates the improvement z, using
the harness's OWN rating_ci / improvement_z (no bespoke statistics). The per-seed
R* of each arm are PAIRED and independent across seeds, so concatenating the two
bands is a valid power increase — NOT optional-stopping, because both bands were
declared and run in full before pooling.

Usage:
    python3 eval/combine_ab_seeds.py SCREEN.json CONFIRM.json --out OUT.json
"""
import argparse
import json
import sys

from cv_holdout import Z_IMPROVEMENT, improvement_z, rating_ci


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def combine(screen: dict, confirm: dict) -> dict:
    # Guard: identical champion-under-test config across the two bands.
    for key in ("base_deck", "cand_deck", "joint_leaf_deck"):
        if screen.get(key) != confirm.get(key):
            raise SystemExit(f"band mismatch on {key}: "
                             f"{screen.get(key)} != {confirm.get(key)}")
    # Guard: seed bands must be disjoint (no double-counted seed).
    s_seeds, c_seeds = list(screen["seeds"]), list(confirm["seeds"])
    if set(s_seeds) & set(c_seeds):
        raise SystemExit(f"seed bands overlap: {set(s_seeds) & set(c_seeds)}")

    seeds = s_seeds + c_seeds
    base_ps = list(screen["base_rstar"]["per_seed"]) + \
        list(confirm["base_rstar"]["per_seed"])
    cand_ps = list(screen["cand_rstar"]["per_seed"]) + \
        list(confirm["cand_rstar"]["per_seed"])

    b = rating_ci(base_ps)
    c = rating_ci(cand_ps)
    per_seed_gain = [cc - bb for cc, bb in zip(cand_ps, base_ps)]
    mean_gain = c["mean"] - b["mean"]
    z = improvement_z(c["mean"], b["mean"], c["sem"], b["sem"])

    base_faults = int(screen["base_faults"]) + int(confirm["base_faults"])
    cand_faults = int(screen["cand_faults"]) + int(confirm["cand_faults"])
    both_clean = (base_faults == 0 and cand_faults == 0
                  and screen["base"]["gate"]["pass"]
                  and screen["cand"]["gate"]["pass"]
                  and confirm["base"]["gate"]["pass"]
                  and confirm["cand"]["gate"]["pass"])
    non_degraded = mean_gain >= 0.0
    all_up = bool(per_seed_gain) and all(g > 0 for g in per_seed_gain)
    z_ok = z is not None and z > Z_IMPROVEMENT
    promote = bool(both_clean and non_degraded and z_ok and all_up)

    return {
        "harness": "leak_free_cv_ab_pooled",
        "issue": "SOT-2577",
        "note": ("6-seed pooled re-estimate of the SearchScorer leaf on the "
                 "SOT-2575 re-anchored leak-free holdout; ref SOT-2559 z=3.70"),
        "component_runs": {
            "screen": {"seeds": s_seeds,
                       "improvement_z": screen["improvement_z"],
                       "mean_gain": screen["mean_gain"],
                       "verdict": screen["verdict"]},
            "confirm": {"seeds": c_seeds,
                        "improvement_z": confirm["improvement_z"],
                        "mean_gain": confirm["mean_gain"],
                        "verdict": confirm["verdict"]},
        },
        "seeds": seeds,
        "n_seeds": len(seeds),
        "base_deck": screen["base_deck"],
        "cand_deck": screen["cand_deck"],
        "joint_leaf_deck": screen["joint_leaf_deck"],
        "base_rstar": {"mean": b["mean"], "ci95": b["ci95"],
                       "sem": b["sem"], "per_seed": base_ps},
        "cand_rstar": {"mean": c["mean"], "ci95": c["ci95"],
                       "sem": c["sem"], "per_seed": cand_ps},
        "per_seed_gain": per_seed_gain,
        "mean_gain": mean_gain,
        "improvement_z": z,
        "z_threshold": Z_IMPROVEMENT,
        "base_faults": base_faults,
        "cand_faults": cand_faults,
        "gate": {
            "both_arms_clean": both_clean,
            "non_degraded": non_degraded,
            "improvement_z_ok": z_ok,
            "all_seeds_up": all_up,
        },
        "ref_sot2559_z": 3.70,
        "verdict": "PROMOTE" if promote else "NON-PROMOTE",
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen")
    p.add_argument("confirm")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    s = combine(_load(a.screen), _load(a.confirm))
    txt = json.dumps(s, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n")
        print(f"wrote pooled A/B -> {a.out}")
    b, c = s["base_rstar"], s["cand_rstar"]
    print("=" * 68)
    print(f"POOLED LEAK-FREE CV A/B (SOT-2577)  n_seeds={s['n_seeds']}  "
          f"seeds={s['seeds']}")
    print(f"  BASE R*={b['mean']:.1f}  per-seed={[round(x,1) for x in b['per_seed']]}")
    print(f"  CAND R*={c['mean']:.1f}  per-seed={[round(x,1) for x in c['per_seed']]}")
    print(f"  mean_gain={s['mean_gain']:+.1f}  improvement_z={s['improvement_z']:.2f} "
          f"(>{s['z_threshold']})  per_seed_gain="
          f"{[round(g,1) for g in s['per_seed_gain']]}")
    g = s["gate"]
    print(f"  gate: clean={g['both_arms_clean']} non_degraded={g['non_degraded']} "
          f"z_ok={g['improvement_z_ok']} all_seeds_up={g['all_seeds_up']}")
    print(f"  ref SOT-2559 z=3.70  ->  pooled z={s['improvement_z']:.2f}")
    print(f"  VERDICT: {s['verdict']}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
