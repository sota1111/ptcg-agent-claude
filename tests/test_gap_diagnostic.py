"""Unit tests for the generalization-gap diagnostic (SOT-2558).

All tests run OFFLINE: the aggregation / gap-statistics / attribution / verdict
logic is exercised with a deterministic fake ``cell_runner`` (fake ``run_cell``)
so NO engine matches are played. The live R*/gap behaviour is verified
separately by a real ``run`` invocation.
"""
import copy
import math
import unittest

from eval import gap_diagnostic as gd


def rows(wins, losses, draws=0, loss_tag="prize_race_lost", wipe_cause=""):
    """Build a per-match ``rows`` list like ``elo_gauntlet.run_cell`` returns."""
    out = []
    i = 0
    for _ in range(wins):
        out.append({"match": i, "outcome": "win", "score": 1.0,
                    "reason_tag": "", "wipe_cause": ""})
        i += 1
    for _ in range(losses):
        out.append({"match": i, "outcome": "loss", "score": 0.0,
                    "reason_tag": loss_tag,
                    "wipe_cause": wipe_cause if loss_tag == "board_wipe" else ""})
        i += 1
    for _ in range(draws):
        out.append({"match": i, "outcome": "draw", "score": 0.5,
                    "reason_tag": "draw", "wipe_cause": ""})
        i += 1
    return out


def make_fake_runner(frozen_spec, holdout_spec):
    """Fake ``run_cell``. A cell that carries its own ``deck`` (holdout foreign
    deck) uses ``holdout_spec``; a mirror cell (no ``deck``) uses
    ``frozen_spec``. Each spec is ``(wins, losses, draws, loss_tag, wipe_cause)``.
    """
    def _runner(cell, cfg, n, base_rng, champ_deck, field_deck):
        spec = holdout_spec if cell.get("deck") else frozen_spec
        w, l, d, tag, cause = spec
        return rows(w, l, d, tag, cause), 0
    _runner.calls = []
    return _runner


def _dummy_rng(seed):
    return seed


def _dummy_deck(path):
    return path


CFG = {"time_budget_s": 0.5, "eval_weights": {"a": 1.0}, "deviate_margin": 0.1}


class TestAggregateRows(unittest.TestCase):
    def test_counts_and_loss_tags(self):
        cell = {"id": "mcts_high", "tier": "strong", "anchor": 1660.0,
                "agent": "mcts", "deck": "decks/candidates/23_slowking_naic_4th.csv"}
        r = gd.aggregate_rows(cell, rows(5, 3, 2, "board_wipe", "unpromotable"), 0)
        self.assertEqual((r["wins"], r["losses"], r["draws"]), (5, 3, 2))
        self.assertEqual(r["n"], 10)
        self.assertEqual(r["loss_by_tag"], {"board_wipe": 3})
        self.assertEqual(r["board_wipe_by_cause"], {"unpromotable": 3})
        self.assertEqual(r["deck"], "23_slowking_naic_4th.csv")
        self.assertAlmostEqual(r["winrate"], 5 / 8)

    def test_mirror_cell_uses_champion_deck_name(self):
        cell = {"id": "mcts_peer", "tier": "peer", "anchor": 1560.0,
                "agent": "mcts"}  # no deck => mirror
        r = gd.aggregate_rows(cell, rows(6, 2), 0)
        self.assertEqual(r["deck"], gd.CHAMPION_DECK)

    def test_untagged_loss_defaults_unknown(self):
        cell = {"id": "x", "tier": "peer", "anchor": 1560.0, "agent": "mcts"}
        raw = [{"match": 0, "outcome": "loss", "reason_tag": "", "wipe_cause": ""}]
        r = gd.aggregate_rows(cell, raw, 0)
        self.assertEqual(r["loss_by_tag"], {"unknown": 1})


class TestPoolCells(unittest.TestCase):
    def test_sums_across_seeds(self):
        cell = {"id": "a", "tier": "peer", "anchor": 1560.0, "agent": "mcts"}
        recs = [gd.aggregate_rows(cell, rows(4, 1, 0, "board_wipe", "other_wipe"), 0)
                for _ in range(3)]
        pooled = gd.pool_cells(recs)
        self.assertEqual(len(pooled), 1)
        self.assertEqual(pooled[0]["wins"], 12)
        self.assertEqual(pooled[0]["losses"], 3)
        self.assertEqual(pooled[0]["decided"], 15)
        self.assertEqual(pooled[0]["loss_by_tag"], {"board_wipe": 3})


class TestComputeGap(unittest.TestCase):
    def _arm(self, rstars):
        return {"per_seed_rstar": rstars, "rating": gd.rating_ci(rstars)}

    def test_positive_gap_same_sign_significant(self):
        # frozen consistently above holdout, tiny across-seed spread => large z
        frozen = self._arm([1700.0, 1710.0, 1705.0])
        holdout = self._arm([1500.0, 1505.0, 1502.0])
        g = gd.compute_gap(frozen, holdout)
        self.assertGreater(g["gap_mean"], 150)
        self.assertTrue(g["all_seeds_same_sign"])
        self.assertTrue(g["holdout_below_frozen"])
        self.assertGreater(abs(g["z"]), gd.Z_IMPROVEMENT)
        self.assertTrue(g["significant"])

    def test_no_gap_not_significant(self):
        frozen = self._arm([1600.0, 1605.0, 1602.0])
        holdout = self._arm([1601.0, 1604.0, 1603.0])
        g = gd.compute_gap(frozen, holdout)
        self.assertFalse(g["significant"])

    def test_mixed_sign_not_significant(self):
        frozen = self._arm([1600.0, 1400.0, 1600.0])
        holdout = self._arm([1500.0, 1500.0, 1500.0])
        g = gd.compute_gap(frozen, holdout)
        self.assertFalse(g["all_seeds_same_sign"])
        self.assertFalse(g["significant"])


class TestAttribute(unittest.TestCase):
    def _cells(self, anchor_tiers, winrate, loss_tag, n_loss):
        out = []
        for (anchor, tier, agent, deck) in anchor_tiers:
            wins = int(round(winrate * 10))
            losses = 10 - wins
            c = {"cell": tier, "tier": tier, "anchor": anchor, "opp_agent": agent,
                 "deck": deck, "wins": wins, "losses": losses, "draws": 0,
                 "winrate": winrate,
                 "loss_by_tag": {loss_tag: n_loss} if n_loss else {},
                 "board_wipe_by_cause": {}}
            out.append(c)
        return out

    def test_anchor_matched_pairing_only(self):
        frozen = self._cells(
            [(1000.0, "weak", "random", "deck.csv"),
             (1560.0, "peer", "mcts", "deck.csv"),
             (1660.0, "strong", "mcts", "deck.csv")], 0.9, "prize_race_lost", 1)
        holdout = self._cells(
            [(1560.0, "peer", "mcts", "17_rocket.csv"),
             (1660.0, "strong", "mcts", "23_slowking.csv")], 0.5, "board_wipe", 5)
        a = gd.attribute(frozen, holdout)
        # random@1000 has no holdout twin => only the 2 matched anchors appear
        self.assertEqual(len(a["per_tier_deck_isolation"]), 2)
        anchors = {t["anchor"] for t in a["per_tier_deck_isolation"]}
        self.assertEqual(anchors, {1560.0, 1660.0})
        # champion drops on the holdout foreign decks
        self.assertTrue(all(t["delta_winrate"] < 0
                            for t in a["per_tier_deck_isolation"]))

    def test_board_wipe_dominant_maps_to_takeshiki_layer(self):
        frozen = self._cells([(1560.0, "peer", "mcts", "deck.csv")], 0.9,
                             "prize_race_lost", 1)
        holdout = self._cells([(1560.0, "peer", "mcts", "17_rocket.csv")], 0.4,
                              "board_wipe", 6)
        a = gd.attribute(frozen, holdout)
        self.assertEqual(a["dominant_loss_tag"], "board_wipe")
        self.assertEqual(a["dominant_layer"], "takeshiki_defensive_threshold")

    def test_prize_race_dominant_maps_to_eval_weight_layer(self):
        frozen = self._cells([(1560.0, "peer", "mcts", "deck.csv")], 0.9,
                             "board_wipe", 1)
        holdout = self._cells([(1560.0, "peer", "mcts", "17_rocket.csv")], 0.4,
                              "prize_race_lost", 6)
        a = gd.attribute(frozen, holdout)
        self.assertEqual(a["dominant_loss_tag"], "prize_race_lost")
        self.assertEqual(a["dominant_layer"], "eval_weight_attack_cotune")

    def test_no_tag_increase_but_broad_drop_is_deck_dependence(self):
        # identical loss-tag counts (no increase) but a broad win-rate drop
        frozen = self._cells([(1560.0, "peer", "mcts", "deck.csv")], 0.9,
                             "prize_race_lost", 2)
        holdout = self._cells([(1560.0, "peer", "mcts", "17_rocket.csv")], 0.6,
                              "prize_race_lost", 2)
        a = gd.attribute(frozen, holdout)
        self.assertIsNone(a["dominant_loss_tag"])
        self.assertEqual(a["dominant_layer"], "deck_dependence")


class TestVerdict(unittest.TestCase):
    def test_significant_gap_is_overfit(self):
        gap = {"significant": True, "holdout_below_frozen": True}
        attr = {"dominant_layer": "takeshiki_defensive_threshold",
                "worst_matched_tier": {"tier": "strong"}}
        v = gd.verdict(gap, attr)
        self.assertEqual(v["conclusion"], "frozen_field_saturation_is_overfit")
        self.assertEqual(v["focus_layer"], "takeshiki_defensive_threshold")

    def test_insignificant_gap_is_true_saturation(self):
        gap = {"significant": False, "holdout_below_frozen": False}
        attr = {"dominant_layer": None, "worst_matched_tier": None}
        v = gd.verdict(gap, attr)
        self.assertEqual(v["conclusion"], "saturation_is_true")
        self.assertIsNone(v["focus_layer"])
        self.assertIn("No significant R* gap", v["rationale"])

    def test_significant_reverse_gap_is_true_saturation(self):
        # significant gap but holdout ABOVE frozen (our real SOT-2558 result):
        # NOT over-fit — conclusion is still true-saturation, but the rationale
        # must accurately name the reverse direction, not claim "no gap".
        gap = {"significant": True, "holdout_below_frozen": False}
        attr = {"dominant_layer": None, "worst_matched_tier": {"tier": "weak"}}
        v = gd.verdict(gap, attr)
        self.assertEqual(v["conclusion"], "saturation_is_true")
        self.assertIsNone(v["focus_layer"])
        self.assertIn("REVERSE", v["rationale"])
        self.assertNotIn("No significant R* gap", v["rationale"])


class TestRunDiagnosticOffline(unittest.TestCase):
    def _run(self, frozen_spec, holdout_spec, cfg=None):
        runner = make_fake_runner(frozen_spec, holdout_spec)
        return gd.run_diagnostic(
            seeds=gd.holdout_seeds(3), n=10, budget=0.08,
            champion_config=cfg if cfg is not None else copy.deepcopy(CFG),
            cell_runner=runner, rng_factory=_dummy_rng, deck_loader=_dummy_deck,
            recorded_at="2026-08-09T00:00:00Z")

    def test_full_report_shape_and_overfit_case(self):
        # champion strong on the co-adapted mirror, weak on foreign decks, with
        # the extra holdout losses concentrated in board_wipe.
        rep = self._run((8, 2, 0, "prize_race_lost", ""),
                        (3, 7, 0, "board_wipe", "unpromotable"))
        self.assertEqual(rep["issue"], "SOT-2558")
        self.assertTrue(rep["gate"]["leak_free"])
        self.assertTrue(rep["gate"]["pass"])
        self.assertEqual(rep["frozen"]["faults_total"], 0)
        self.assertEqual(rep["holdout"]["faults_total"], 0)
        # frozen R* strictly above holdout R*
        self.assertGreater(rep["frozen"]["rating"]["mean"],
                           rep["holdout"]["rating"]["mean"])
        self.assertTrue(rep["gap"]["holdout_below_frozen"])
        self.assertTrue(rep["gap"]["significant"])  # deterministic => inf z
        self.assertEqual(rep["verdict"]["conclusion"],
                         "frozen_field_saturation_is_overfit")
        self.assertEqual(rep["attribution"]["dominant_layer"],
                         "takeshiki_defensive_threshold")
        # all 6 holdout tiers are anchor-matched to a frozen twin
        self.assertEqual(len(rep["attribution"]["per_tier_deck_isolation"]), 6)

    def test_true_saturation_case(self):
        rep = self._run((6, 4, 0, "prize_race_lost", ""),
                        (6, 4, 0, "prize_race_lost", ""))
        self.assertFalse(rep["gap"]["significant"])
        self.assertEqual(rep["verdict"]["conclusion"], "saturation_is_true")

    def test_champion_config_not_mutated(self):
        original = copy.deepcopy(CFG)
        self._run((7, 3, 0, "prize_race_lost", ""),
                  (4, 6, 0, "board_wipe", "other_wipe"), cfg=CFG)
        self.assertEqual(CFG, original, "champion config must not be mutated")

    def test_leak_guard_rejects_tuning_seed(self):
        runner = make_fake_runner((7, 3, 0, "prize_race_lost", ""),
                                  (4, 6, 0, "board_wipe", ""))
        with self.assertRaises(ValueError):
            gd.run_diagnostic(seeds=[2334, 2402, 2403], n=10, budget=0.08,
                              champion_config=copy.deepcopy(CFG),
                              cell_runner=runner, rng_factory=_dummy_rng,
                              deck_loader=_dummy_deck)


if __name__ == "__main__":
    unittest.main()
