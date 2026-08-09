"""Unit tests for the CV↔public gap diagnostic (SOT-2543).

All tests run OFFLINE: the module is pure Python with no engine import, so every
leg (frozen↔holdout gap, public trend, CV↔public order, drift verdict) and the
end-to-end report are exercised with recorded numbers / small fixtures. Boundary
cases (single-point / flat / mixed series, z at the threshold, standing at the
order tolerance, public-worsening-but-CV-regressed) are covered explicitly.
"""
import json
import os
import tempfile
import unittest

from analysis import cv_public_gap as g


# ---------------------------------------------------------------------------
# public_trend
# ---------------------------------------------------------------------------
class TestPublicTrend(unittest.TestCase):
    def _hist(self, scores):
        return [{"seq": i, "score": s} for i, s in enumerate(scores)]

    def test_declining_is_worsening_for_higher_is_better(self):
        t = g.public_trend(self._hist([502.9, 492.0, 487.9]))
        self.assertEqual(t["raw_monotone"], "declining")
        self.assertTrue(t["worsening_monotone"])
        self.assertTrue(t["net_worse"])
        self.assertTrue(t["strictly_monotone"])
        self.assertAlmostEqual(t["delta"], 487.9 - 502.9)

    def test_improving_is_not_worsening_for_higher_is_better(self):
        t = g.public_trend(self._hist([480.0, 490.0, 500.0]))
        self.assertEqual(t["raw_monotone"], "improving")
        self.assertFalse(t["worsening_monotone"])
        self.assertFalse(t["net_worse"])

    def test_declining_is_improving_for_lower_is_better(self):
        # lower_is_better: a declining score is GETTING BETTER, not worsening.
        t = g.public_trend(self._hist([5.0, 4.0, 3.0]),
                           direction=g.SCORE_DIRECTION_LOWER)
        self.assertEqual(t["raw_monotone"], "declining")
        self.assertFalse(t["worsening_monotone"])
        self.assertFalse(t["net_worse"])

    def test_flat_series(self):
        t = g.public_trend(self._hist([500.0, 500.0, 500.0]))
        self.assertEqual(t["raw_monotone"], "flat")
        self.assertFalse(t["worsening_monotone"])
        self.assertFalse(t["net_worse"])
        self.assertFalse(t["strictly_monotone"])

    def test_mixed_series_net_worse(self):
        # down then up but net below start => not monotone, but net_worse True.
        t = g.public_trend(self._hist([500.0, 480.0, 495.0]))
        self.assertEqual(t["raw_monotone"], "mixed")
        self.assertFalse(t["worsening_monotone"])
        self.assertTrue(t["net_worse"])

    def test_single_point_and_empty(self):
        t1 = g.public_trend(self._hist([500.0]))
        self.assertEqual(t1["n"], 1)
        self.assertEqual(t1["raw_monotone"], "flat")
        self.assertEqual(t1["delta"], 0.0)
        t0 = g.public_trend([])
        self.assertEqual(t0["n"], 0)
        self.assertFalse(t0["worsening_monotone"])
        self.assertIsNone(t0["delta"])


# ---------------------------------------------------------------------------
# frozen_holdout_gap
# ---------------------------------------------------------------------------
class TestFrozenHoldoutGap(unittest.TestCase):
    def test_positive_gap_frozen_over_reads_significant(self):
        r = g.frozen_holdout_gap(1900.0, 1500.0, frozen_sem=10.0, holdout_sem=10.0)
        self.assertAlmostEqual(r["gap"], 400.0)
        self.assertTrue(r["frozen_over_reads"])
        self.assertGreater(r["z"], g.Z_IMPROVEMENT)
        self.assertTrue(r["significant"])

    def test_negative_gap_frozen_does_not_over_read(self):
        # SOT-2558 measured this direction: holdout ABOVE frozen.
        r = g.frozen_holdout_gap(1559.5, 1955.6, frozen_sem=20.0, holdout_sem=34.0)
        self.assertLess(r["gap"], 0)
        self.assertFalse(r["frozen_over_reads"])
        self.assertLess(r["z"], 0)            # directional, sign preserved
        self.assertTrue(r["significant"])     # |z|>4 but reverse direction

    def test_small_gap_not_significant(self):
        r = g.frozen_holdout_gap(1560.0, 1550.0, frozen_sem=30.0, holdout_sem=30.0)
        self.assertTrue(r["frozen_over_reads"])   # gap>0
        self.assertFalse(r["significant"])        # z ~ 0.24 < 4

    def test_missing_sems_gives_none_z(self):
        r = g.frozen_holdout_gap(1900.0, 1500.0)
        self.assertIsNone(r["z"])
        self.assertFalse(r["significant"])
        self.assertTrue(r["frozen_over_reads"])

    def test_none_inputs(self):
        r = g.frozen_holdout_gap(None, 1500.0)
        self.assertIsNone(r["gap"])
        self.assertFalse(r["frozen_over_reads"])
        self.assertFalse(r["significant"])


# ---------------------------------------------------------------------------
# public_standing + cv_public_order
# ---------------------------------------------------------------------------
class TestStandingAndOrder(unittest.TestCase):
    def test_explicit_standing_preferred(self):
        self.assertEqual(g.public_standing({"standing": 0.22, "rank": 468,
                                             "field_size": 600}), 0.22)

    def test_standing_derived_from_rank(self):
        # rank 1 => top (1.0), last => 0.0, middle interpolates.
        self.assertAlmostEqual(g.public_standing({"rank": 1, "field_size": 601}), 1.0)
        self.assertAlmostEqual(g.public_standing({"rank": 601, "field_size": 601}), 0.0)
        self.assertAlmostEqual(
            g.public_standing({"rank": 468, "field_size": 600}),
            1.0 - 467.0 / 599.0, places=6)

    def test_standing_none_when_unavailable(self):
        self.assertIsNone(g.public_standing({"score": 500.0}))
        self.assertIsNone(g.public_standing(None))

    def test_order_consistent_within_tol(self):
        o = g.cv_public_order(0.30, 0.22, tol=0.15)
        self.assertTrue(o["order_consistent"])
        self.assertTrue(o["cv_higher"])

    def test_order_divergent_cv_higher(self):
        o = g.cv_public_order(0.88, 0.22, tol=0.15)
        self.assertFalse(o["order_consistent"])
        self.assertTrue(o["cv_higher"])
        self.assertAlmostEqual(o["divergence"], 0.66)

    def test_order_boundary_exactly_at_tol_is_consistent(self):
        o = g.cv_public_order(0.37, 0.22, tol=0.15)   # divergence == tol
        self.assertTrue(o["order_consistent"])

    def test_order_none_when_standing_missing(self):
        o = g.cv_public_order(0.88, None)
        self.assertIsNone(o["order_consistent"])
        self.assertIsNone(o["divergence"])


# ---------------------------------------------------------------------------
# drift_verdict
# ---------------------------------------------------------------------------
def _gap(gap_val, sig=False, over=False):
    return {"gap": gap_val, "z": None, "z_threshold": g.Z_IMPROVEMENT,
            "significant": sig, "frozen_over_reads": over}


def _trend(worsening=False, net_worse=False):
    return {"worsening_monotone": worsening, "net_worse": net_worse}


def _order(consistent, cv_higher=False):
    return {"order_consistent": consistent, "cv_higher": cv_higher,
            "cv_standing": 0.88, "public_standing": 0.22}


class TestDriftVerdict(unittest.TestCase):
    def test_oracle_drift_public_worsening_cv_nonregressed(self):
        v = g.drift_verdict(_gap(-396.0), _trend(worsening=True),
                            _order(None), cv_nonregressed=True)
        self.assertEqual(v["conclusion"], "oracle_drift_or_generalization_gap")
        self.assertEqual(v["recommendation"], "re_anchor")
        self.assertTrue(v["signals"]["oracle_drift_suspected"])

    def test_public_worsening_but_cv_regressed_is_not_oracle_drift(self):
        # boundary: if the local CV ALSO regressed, public drop is explained =>
        # not the oracle-drift signature; with consistent order => continue local.
        v = g.drift_verdict(_gap(-396.0), _trend(worsening=True),
                            _order(True), cv_nonregressed=False)
        self.assertFalse(v["signals"]["oracle_drift_suspected"])
        self.assertEqual(v["conclusion"], "cv_public_consistent")
        self.assertEqual(v["recommendation"], "continue_local_ab")

    def test_cv_over_reads_absolute_triggers_re_anchor(self):
        v = g.drift_verdict(_gap(-396.0), _trend(worsening=False),
                            _order(False, cv_higher=True), cv_nonregressed=True)
        self.assertTrue(v["signals"]["cv_over_reads_absolute"])
        self.assertEqual(v["recommendation"], "re_anchor")

    def test_frozen_overfit_when_gap_positive_significant(self):
        v = g.drift_verdict(_gap(400.0, sig=True, over=True),
                            _trend(worsening=False), _order(True),
                            cv_nonregressed=True)
        self.assertEqual(v["conclusion"], "frozen_overfit_proxy")
        self.assertEqual(v["recommendation"], "prefer_holdout_primary")

    def test_consistent_continue_local(self):
        v = g.drift_verdict(_gap(-10.0), _trend(worsening=False),
                            _order(True), cv_nonregressed=True)
        self.assertEqual(v["conclusion"], "cv_public_consistent")
        self.assertEqual(v["recommendation"], "continue_local_ab")

    def test_order_divergent_but_public_higher_not_cv_over_read(self):
        # divergent order with PUBLIC higher (CV under-reads) is NOT the
        # over-read failure; with no worsening it stays consistent-path.
        v = g.drift_verdict(_gap(-10.0), _trend(worsening=False),
                            _order(False, cv_higher=False), cv_nonregressed=True)
        self.assertFalse(v["signals"]["cv_over_reads_absolute"])
        self.assertEqual(v["conclusion"], "cv_public_consistent")


# ---------------------------------------------------------------------------
# load_public_history ordering
# ---------------------------------------------------------------------------
class TestLoadHistory(unittest.TestCase):
    def test_orders_by_seq(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps({"seq": 2, "score": 487.9}) + "\n")
                f.write("\n")  # blank line skipped
                f.write(json.dumps({"seq": 0, "score": 502.9}) + "\n")
                f.write(json.dumps({"seq": 1, "score": 492.0}) + "\n")
            hist = g.load_public_history(p)
            self.assertEqual([r["score"] for r in hist], [502.9, 492.0, 487.9])
            self.assertEqual(g.latest_public(hist)["score"], 487.9)


# ---------------------------------------------------------------------------
# build_report end-to-end (SOT-2558 numbers + seeded public history)
# ---------------------------------------------------------------------------
class TestBuildReport(unittest.TestCase):
    def _report(self):
        history = [{"seq": 0, "score": 502.9, "rank": 570, "field_size": 600},
                   {"seq": 1, "score": 492.0},
                   {"seq": 2, "score": 487.9, "rank": 468, "field_size": 600,
                    "standing": 0.22}]
        return g.build_report(
            frozen_rstar=1559.5, holdout_rstar=1955.6,
            frozen_sem=20.0, holdout_sem=34.0,
            cv_standing=0.878, public_history=history,
            seeds=[9100000, 9100001, 9100002], recorded_at="2026-08-09T00:00:00Z")

    def test_three_leg_and_verdict(self):
        rep = self._report()
        tl = rep["three_leg"]
        self.assertEqual(tl["frozen_rstar"], 1559.5)
        self.assertEqual(tl["holdout_rstar"], 1955.6)
        self.assertEqual(tl["public_latest_score"], 487.9)
        self.assertEqual(tl["public_latest_rank"], 468)
        self.assertAlmostEqual(tl["public_standing"], 0.22)
        # frozen does NOT over-read (SOT-2558: holdout above frozen)
        self.assertFalse(rep["frozen_holdout_gap"]["frozen_over_reads"])
        # public declining + CV over-reads => oracle drift / re-anchor
        self.assertEqual(rep["verdict"]["conclusion"],
                         "oracle_drift_or_generalization_gap")
        self.assertEqual(rep["verdict"]["recommendation"], "re_anchor")
        self.assertFalse(rep["cv_public_order"]["order_consistent"])
        self.assertTrue(rep["cv_public_order"]["cv_higher"])
        self.assertTrue(rep["gate"]["pass"])

    def test_timeseries_record_shape(self):
        rec = g.timeseries_record(self._report())
        for key in ("recordedAt", "frozen_rstar", "holdout_rstar",
                    "frozen_holdout_gap", "public_latest_score",
                    "public_worsening", "cv_public_divergence",
                    "order_consistent", "conclusion", "recommendation"):
            self.assertIn(key, rec)
        self.assertTrue(rec["public_worsening"])
        self.assertEqual(rec["recommendation"], "re_anchor")
        # JSON-serializable (time-series is JSONL)
        json.loads(json.dumps(rec))

    def test_append_timeseries_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "ts.jsonl")
            g.append_timeseries(p, g.timeseries_record(self._report()))
            g.append_timeseries(p, g.timeseries_record(self._report()))
            with open(p) as f:
                lines = [json.loads(x) for x in f if x.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["conclusion"],
                             "oracle_drift_or_generalization_gap")


if __name__ == "__main__":
    unittest.main()
