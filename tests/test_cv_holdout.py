"""Unit tests for the leak-free CV harness (SOT-2557).

All tests run OFFLINE: the aggregation/statistics/leak-free logic is exercised
with a deterministic fake ``bench_fn`` so no engine matches are played. The
live R*/CI behaviour is verified separately by a real ``run`` invocation.
"""
import copy
import math
import unittest

from eval import cv_holdout as cv


def make_fake_bench(win_by_deck):
    """A deterministic fake run_bench: ``win_by_deck`` maps a deck basename to
    ``(wins, losses[, faults_kwargs])`` for the champion (agent A)."""
    def _bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
               config_b=None, deck_b_path=None):
        base = win_by_deck[deck_b_path.split("/")[-1]]
        wins, losses = base[0], base[1]
        extra = base[2] if len(base) > 2 else {}
        draws = n - wins - losses
        rep = {
            "agent_a": agent_a, "agent_b": agent_b, "n_matches": n,
            "seed": seed, "wins_a": wins, "wins_b": losses, "draws": draws,
            "unfinished": 0, "exceptions": 0, "rejects": 0,
            "budget_violations_a": 0, "budget_violations_b": 0,
            "planner_fallbacks_a": 0, "planner_fallbacks_b": 0,
        }
        rep.update(extra)
        return _bench.calls.append((agent_a, agent_b, n, seed, deck_b_path)) or rep
    _bench.calls = []
    return _bench


def uniform_win_map(pool, wins, losses):
    return {c["deck"].split("/")[-1]: (wins, losses) for c in pool}


class TestDisjointness(unittest.TestCase):
    def test_shipped_pool_is_leak_free(self):
        pool = cv.build_holdout_pool()
        seeds = cv.holdout_seeds(3)
        rep = cv.assert_disjoint(pool, seeds)  # must not raise
        self.assertTrue(rep["leak_free"])
        self.assertEqual(rep["opponent_overlap"], [])
        self.assertEqual(rep["deck_overlap"], [])
        self.assertEqual(rep["seed_overlap"], [])

    def test_holdout_decks_disjoint_from_tuning_surface(self):
        pool = cv.build_holdout_pool()
        prov = cv.train_provenance()
        pool_decks = {c["deck"].split("/")[-1] for c in pool}
        self.assertEqual(pool_decks & prov["decks"], set(),
                         "holdout decks must not appear in the tuning surface")

    def test_champion_deck_is_tainted(self):
        # deck.csv (the co-tuned mirror deck) must be in the tainted set.
        self.assertIn("deck.csv", cv.train_provenance()["decks"])

    def test_deck_leak_is_detected(self):
        pool = cv.build_holdout_pool()
        leaky = copy.deepcopy(pool)
        leaky[0]["deck"] = "deck.csv"  # the champion mirror deck = a leak
        with self.assertRaises(ValueError):
            cv.assert_disjoint(leaky, cv.holdout_seeds(2))

    def test_opponent_id_leak_is_detected(self):
        from eval.elo_gauntlet import build_field
        field_id = build_field(cv.DEFAULT_BUDGET)[0]["id"]
        pool = cv.build_holdout_pool()
        leaky = copy.deepcopy(pool)
        leaky[0]["id"] = field_id  # collide with a co-adapted field cell id
        with self.assertRaises(ValueError):
            cv.assert_disjoint(leaky, cv.holdout_seeds(2))

    def test_seed_band_holdout(self):
        seeds = cv.holdout_seeds(5)
        self.assertTrue(all(s >= cv.HOLDOUT_SEED_BASE for s in seeds))
        # a tuning-band seed must be rejected
        pool = cv.build_holdout_pool()
        with self.assertRaises(ValueError):
            cv.assert_disjoint(pool, [cv.HOLDOUT_SEED_BASE, 2402])


class TestStatistics(unittest.TestCase):
    def test_wilson95_known_values(self):
        lo, hi = cv.wilson95(8, 10)
        self.assertAlmostEqual(lo, 0.4901, places=3)
        self.assertAlmostEqual(hi, 0.9430, places=3)
        self.assertEqual(cv.wilson95(0, 0), [0.0, 0.0])
        self.assertAlmostEqual(cv.wilson95(10, 10)[1], 1.0, places=6)

    def test_rating_ci_single_seed_has_no_ci(self):
        r = cv.rating_ci([1500.0])
        self.assertEqual(r["mean"], 1500.0)
        self.assertEqual(r["ci95"], [None, None])
        self.assertEqual(r["n_seeds"], 1)

    def test_rating_ci_multi_seed(self):
        r = cv.rating_ci([1500.0, 1520.0, 1510.0])
        self.assertAlmostEqual(r["mean"], 1510.0, places=6)
        self.assertGreater(r["ci95"][1], r["ci95"][0])
        # CI centred on the mean
        self.assertAlmostEqual((r["ci95"][0] + r["ci95"][1]) / 2, 1510.0, places=6)

    def test_rating_ci_zero_spread(self):
        r = cv.rating_ci([1500.0, 1500.0, 1500.0])
        self.assertEqual(r["std"], 0.0)
        self.assertAlmostEqual(r["ci95"][0], 1500.0)
        self.assertAlmostEqual(r["ci95"][1], 1500.0)

    def test_improvement_gate_z_threshold(self):
        # z just above 4 passes, z==3 fails, z in (2,4] is a false positive.
        self.assertTrue(cv.passes_improvement(1520.0, 1500.0, 2.0, 2.0))   # z≈7
        self.assertFalse(cv.passes_improvement(1509.0, 1500.0, 2.0, 2.0))  # z≈3.2
        self.assertGreater(cv.improvement_z(1520.0, 1500.0, 2.0, 2.0),
                           cv.Z_IMPROVEMENT)
        self.assertLessEqual(cv.improvement_z(1506.0, 1500.0, 2.0, 2.0),
                             cv.Z_IMPROVEMENT)

    def test_improvement_z_zero_se(self):
        self.assertEqual(cv.improvement_z(1510.0, 1500.0, 0.0, 0.0), math.inf)
        self.assertEqual(cv.improvement_z(1490.0, 1500.0, 0.0, 0.0), -math.inf)
        self.assertEqual(cv.improvement_z(1500.0, 1500.0, 0.0, 0.0), 0.0)


class TestAggregation(unittest.TestCase):
    def setUp(self):
        self.pool = cv.build_holdout_pool()
        self.seeds = cv.holdout_seeds(3)
        self.champ = {"time_budget_s": cv.DEFAULT_BUDGET}

    def test_solve_seed_rating_matches_elo_solver(self):
        from eval.elo_gauntlet import solve_rating
        recs = [{"anchor": 1330.0, "wins": 8, "losses": 2, "draws": 0},
                {"anchor": 1560.0, "wins": 5, "losses": 5, "draws": 0},
                {"anchor": 1760.0, "wins": 3, "losses": 7, "draws": 0}]
        direct = solve_rating([{k: r[k] for k in ("anchor", "wins", "losses", "draws")}
                               for r in recs])
        self.assertAlmostEqual(cv.solve_seed_rating(recs), direct, places=6)

    def test_run_cv_faults_zero_gate_passes(self):
        bench = make_fake_bench(uniform_win_map(self.pool, 7, 5))
        s = cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config=self.champ)
        self.assertEqual(s["faults_total"], 0)
        self.assertTrue(s["gate"]["faults_zero"])
        self.assertTrue(s["gate"]["min_cell_n_met"])
        self.assertTrue(s["gate"]["pass"])
        self.assertIsNotNone(s["rating"]["mean"])
        # 6 cells * 3 seeds
        self.assertEqual(len(bench.calls), len(self.pool) * len(self.seeds))

    def test_run_cv_detects_faults(self):
        wm = uniform_win_map(self.pool, 7, 5)
        # inject a budget violation on one deck
        first = self.pool[3]["deck"].split("/")[-1]
        wm[first] = (7, 5, {"budget_violations_a": 2})
        bench = make_fake_bench(wm)
        s = cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config=self.champ)
        self.assertEqual(s["faults_total"], 6)  # 2 per seed * 3 seeds
        self.assertFalse(s["gate"]["faults_zero"])
        self.assertFalse(s["gate"]["pass"])

    def test_min_cell_n_gate(self):
        bench = make_fake_bench(uniform_win_map(self.pool, 4, 3))
        s = cv.run_cv(seeds=self.seeds, n_per_cell=4, bench_fn=bench,
                      pool=self.pool, champion_config=self.champ)
        # 4 seeds? no: 3 seeds * 7 decided = 21 >= 12 -> met. Use 1 seed to fail.
        s1 = cv.run_cv(seeds=self.seeds[:1], n_per_cell=4, bench_fn=bench,
                       pool=self.pool, champion_config=self.champ)
        self.assertFalse(s1["gate"]["min_cell_n_met"])
        self.assertTrue(s["gate"]["min_cell_n_met"])

    def test_rating_stable_across_seeds(self):
        # identical per-cell outcomes each seed -> identical per-seed R* -> CI≈0
        bench = make_fake_bench(uniform_win_map(self.pool, 6, 6))
        s = cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config=self.champ)
        self.assertEqual(len(set(round(x, 6) for x in s["per_seed_rstar"])), 1)
        self.assertEqual(s["rating"]["std"], 0.0)

    def test_determinism_same_inputs_same_summary(self):
        wm = uniform_win_map(self.pool, 7, 5)
        a = cv.run_cv(seeds=self.seeds, n_per_cell=12,
                      bench_fn=make_fake_bench(wm), pool=self.pool,
                      champion_config=self.champ)
        b = cv.run_cv(seeds=self.seeds, n_per_cell=12,
                      bench_fn=make_fake_bench(wm), pool=self.pool,
                      champion_config=self.champ)
        self.assertEqual(a["rating"], b["rating"])
        self.assertEqual(a["per_seed_rstar"], b["per_seed_rstar"])
        self.assertEqual(a["pooled_winrate"], b["pooled_winrate"])

    def test_champion_config_not_mutated(self):
        champ = {"time_budget_s": 0.12, "deviate_margin": 0.1}
        champ_snapshot = copy.deepcopy(champ)
        pool_snapshot = copy.deepcopy(self.pool)
        bench = make_fake_bench(uniform_win_map(self.pool, 7, 5))
        cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                  pool=self.pool, champion_config=champ)
        self.assertEqual(champ, champ_snapshot, "champion config was mutated")
        self.assertEqual(self.pool, pool_snapshot, "pool was mutated")

    def test_run_cv_raises_on_leak_before_compute(self):
        bench = make_fake_bench(uniform_win_map(self.pool, 7, 5))
        with self.assertRaises(ValueError):
            cv.run_cv(seeds=[2402], n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config=self.champ)
        self.assertEqual(bench.calls, [], "no matches should run on a leak")


class TestCvPublicHook(unittest.TestCase):
    def test_record_format_and_contract(self):
        summary = {"rating": {"mean": 1512.3, "ci95": [1500.0, 1524.6]}}
        rec = cv.cv_public_record(summary, public_rank=468, public_score=0.62,
                                  recorded_at="2026-08-09T00:00:00Z")
        self.assertEqual(rec["cv_rstar_mean"], 1512.3)
        self.assertEqual(rec["cv_rstar_ci95"], [1500.0, 1524.6])
        self.assertEqual(rec["public_rank"], 468)
        self.assertIsNone(rec["order_consistent"])  # gap supplied next cycle
        self.assertIn("trust CV", rec["contract"])


class TestBuildSummaryShape(unittest.TestCase):
    def test_summary_has_disjointness_and_gate(self):
        pool = cv.build_holdout_pool()
        seeds = cv.holdout_seeds(2)
        bench = make_fake_bench(uniform_win_map(pool, 8, 4))
        s = cv.run_cv(seeds=seeds, n_per_cell=12, bench_fn=bench, pool=pool,
                      champion_config={"time_budget_s": 0.12})
        self.assertTrue(s["disjointness"]["leak_free"])
        self.assertEqual(s["champion_entry"], "main.py")
        self.assertEqual(s["champion_deck"], "deck.csv")
        self.assertEqual(len(s["cells"]), len(pool))
        # cells sorted by anchor ascending
        anchors = [c["anchor"] for c in s["cells"]]
        self.assertEqual(anchors, sorted(anchors))


def make_deckaware_bench(win_by_champ_deck):
    """Fake run_bench whose champion (agent A) win count depends on the
    champion-under-test deck (``deck_path``), so a JOINT leaf+deck A/B can be
    exercised offline. ``win_by_champ_deck`` maps a champion deck basename to
    ``(wins, losses)``. Records each call's ``deck_path`` (agent A deck)."""
    def _bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
               config_b=None, deck_b_path=None):
        wins, losses = win_by_champ_deck[deck_path.split("/")[-1]]
        draws = n - wins - losses
        rep = {
            "agent_a": agent_a, "agent_b": agent_b, "n_matches": n,
            "seed": seed, "wins_a": wins, "wins_b": losses, "draws": draws,
            "unfinished": 0, "exceptions": 0, "rejects": 0,
            "budget_violations_a": 0, "budget_violations_b": 0,
            "planner_fallbacks_a": 0, "planner_fallbacks_b": 0,
        }
        _bench.calls.append((deck_path, deck_b_path, config_a))
        return rep
    _bench.calls = []
    return _bench


class TestChampionDeckThreading(unittest.TestCase):
    """SOT-2542: the champion-under-test deck can be swapped for a JOINT
    leaf+deck candidate without touching the held-out opponent pool."""

    def setUp(self):
        self.pool = cv.build_holdout_pool()
        self.seeds = cv.holdout_seeds(2)

    def test_run_cv_default_deck_is_shipped_deck(self):
        bench = make_deckaware_bench({"deck.csv": (7, 5)})
        s = cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config={"time_budget_s": 0.12})
        self.assertEqual(s["champion_deck"], "deck.csv")
        # every match was played with the shipped deck as agent A's deck
        self.assertTrue(all(c[0] == "deck.csv" for c in bench.calls))

    def test_run_cv_threads_candidate_deck(self):
        cand = "decks/candidates/14_mega_lucario_ex.csv"
        bench = make_deckaware_bench({"14_mega_lucario_ex.csv": (8, 4)})
        s = cv.run_cv(seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      pool=self.pool, champion_config={"time_budget_s": 0.12},
                      champion_deck=cand)
        self.assertEqual(s["champion_deck"], cand)
        self.assertTrue(all(c[0] == cand for c in bench.calls))
        # opponent decks (held-out foreign) are untouched by the champion swap
        opp = {c[1].split("/")[-1] for c in bench.calls}
        self.assertNotIn("14_mega_lucario_ex.csv", opp)


class TestJointLeafDeckAB(unittest.TestCase):
    """SOT-2542: run_ab wires a JOINT leaf+deck candidate arm."""

    def setUp(self):
        self.seeds = cv.holdout_seeds(2)

    def test_joint_flag_and_decks_recorded(self):
        cand_deck = "decks/candidates/14_mega_lucario_ex.csv"
        # cand arm (new deck) wins more than base arm (shipped deck)
        bench = make_deckaware_bench({
            "deck.csv": (6, 6),
            "14_mega_lucario_ex.csv": (9, 3),
        })
        s = cv.run_ab({"time_budget_s": 0.12},
                      {"time_budget_s": 0.12, "leaf_scorer": "searchscorer"},
                      seeds=self.seeds, n_per_cell=12, bench_fn=bench,
                      cand_deck=cand_deck)
        self.assertTrue(s["joint_leaf_deck"])
        self.assertEqual(s["issue"], "SOT-2542")
        self.assertEqual(s["base_deck"], "deck.csv")
        self.assertEqual(s["cand_deck"], cand_deck)
        self.assertEqual(s["base"]["champion_deck"], "deck.csv")
        self.assertEqual(s["cand"]["champion_deck"], cand_deck)
        # the cand arm played the swapped deck; the base arm the shipped one
        self.assertGreater(s["mean_gain"], 0.0)

    def test_leaf_only_ab_is_not_joint(self):
        # No deck swap => backward-compatible SOT-2559 leaf-only A/B tag.
        bench = make_deckaware_bench({"deck.csv": (6, 6)})
        s = cv.run_ab({"time_budget_s": 0.12},
                      {"time_budget_s": 0.12, "leaf_scorer": "searchscorer"},
                      seeds=self.seeds, n_per_cell=12, bench_fn=bench)
        self.assertFalse(s["joint_leaf_deck"])
        self.assertEqual(s["issue"], "SOT-2559")
        self.assertEqual(s["base_deck"], "deck.csv")
        self.assertEqual(s["cand_deck"], "deck.csv")


class TestReanchoredPool(unittest.TestCase):
    """SOT-2575: the held-out pool is re-anchored to real-ladder strength
    (stronger searching opponents + anti-ex/single-prize meta) while remaining
    provably leak-free."""

    def setUp(self):
        self.pool = cv.build_holdout_pool()

    def test_reanchored_pool_still_leak_free(self):
        # the whole re-anchored pool (incl. the new anti-ex cell) is disjoint
        rep = cv.assert_disjoint(self.pool, cv.holdout_seeds(3))
        self.assertTrue(rep["leak_free"])
        self.assertEqual(rep["deck_overlap"], [])

    def test_antiex_single_prize_cell_present(self):
        antiex = [c for c in self.pool if c["tier"] == "anti_ex"]
        self.assertEqual(len(antiex), 1, "exactly one anti-ex meta cell expected")
        cell = antiex[0]
        self.assertEqual(cell["deck"].split("/")[-1],
                         "16_crustle_mysterious_rock_inn.csv")
        self.assertEqual(cell["agent"], "mcts", "anti-ex meta must be a searcher")

    def test_antiex_deck_disjoint_from_tuning_surface(self):
        # the newly-added anti-ex deck must not leak into the tuning surface
        prov = cv.train_provenance()
        self.assertNotIn("16_crustle_mysterious_rock_inn.csv", prov["decks"])

    def test_searching_opponents_reanchored_to_real_ladder(self):
        # at the recorded CV budget (0.08s) the searching opponents are on the
        # real-ladder ramp; the elite cell reaches the champion's full budget.
        budget = 0.08
        pool = cv.build_holdout_pool(budget=budget,
                                     champion_config={"time_budget_s": budget})
        by_id = {c["id"]: c for c in pool}
        elite = by_id["hold_zoroark_naic_mcts_elite"]["opp_config"]
        self.assertAlmostEqual(elite["time_budget_s"], cv.REAL_LADDER_BUDGET,
                               places=6)
        # multipliers strictly increase weak->elite and every searching cell is
        # stronger than the old SOT-2557 ramp (0.5/1.0/2.5/6.0x).
        near = by_id["hold_typhlosion_mcts_low"]["opp_config"]["time_budget_s"]
        peer = by_id["hold_mewtwo_mcts_peer"]["opp_config"]["time_budget_s"]
        strong = by_id["hold_slowking_naic_mcts_high"]["opp_config"]["time_budget_s"]
        self.assertLess(near, peer)
        self.assertLess(peer, strong)
        self.assertLess(strong, elite["time_budget_s"])
        self.assertGreater(near, 0.5 * budget)   # stronger than old 0.5x
        self.assertGreater(elite["time_budget_s"], 6.0 * budget)  # > old 6.0x

    def test_reanchored_pool_brackets_champion(self):
        # keep a non-searching low bracket so solve_rating stays conditioned
        tiers = {c["tier"] for c in self.pool}
        self.assertIn("weak", tiers)
        self.assertIn("mid", tiers)
        self.assertIn("elite", tiers)
        # anchors span a weak->elite bracket
        anchors = sorted(c["anchor"] for c in self.pool)
        self.assertLess(anchors[0], 1400.0)
        self.assertGreater(anchors[-1], 1700.0)


if __name__ == "__main__":
    unittest.main()
