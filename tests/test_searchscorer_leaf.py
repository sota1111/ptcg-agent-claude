"""Unit tests for the opt-in SearchScorer-style leaf + CV A/B (SOT-2559).

All tests run OFFLINE (no engine matches): the leaf is exercised on
attribute-shaped observation doubles, the MctsAgent wiring is checked by the
resolved evaluator type, and the CV A/B aggregation/verdict is exercised with a
deterministic fake ``bench_fn``. The live R* A/B is verified separately by a
real ``eval/cv_holdout.py ab`` invocation.
"""
import os
import sys
import unittest
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from agents.evaluator import (DEFAULT_WEIGHTS, HeuristicEvaluator,
                              SearchScorerEvaluator, SS_DEFAULT_WEIGHTS,
                              make_evaluator)
from agents.mcts_agent import MctsAgent
from eval import cv_holdout as cv


def eval_obs(me, opp, result=-1, your_index=0):
    players = [me, opp] if your_index == 0 else [opp, me]
    return SimpleNamespace(current=SimpleNamespace(
        result=result, yourIndex=your_index, players=players))


def side(prize=6, active=(), bench=(), hand_count=5, deck_count=40):
    return SimpleNamespace(prize=[None] * prize, active=list(active),
                           bench=list(bench), handCount=hand_count,
                           deckCount=deck_count)


def mon(hp=100, energies=1):
    return SimpleNamespace(hp=hp, energies=[0] * energies)


# All-zero ss_* weights: the scorer must collapse to the champion heuristic.
_ZERO_SS = {"ss_active_energy": 0.0, "ss_bench_presence": 0.0,
            "ss_bench_cap": 0, "ss_prize_pressure": 0.0}


class TestSearchScorerLeaf(unittest.TestCase):
    def test_terminal_results_are_exact(self):
        ev = SearchScorerEvaluator()
        self.assertEqual(ev.evaluate(eval_obs(side(), side(), result=0), 0), 1.0)
        self.assertEqual(ev.evaluate(eval_obs(side(), side(), result=0), 1), 0.0)
        self.assertEqual(ev.evaluate(eval_obs(side(), side(), result=2), 0), 0.5)

    def test_zero_ss_weights_is_byte_identical_to_champion(self):
        # With every ss_* term disabled, the SearchScorer leaf must return the
        # exact same value as the champion HeuristicEvaluator on the same board.
        base = HeuristicEvaluator()
        ss = SearchScorerEvaluator(weights=_ZERO_SS)
        boards = [
            eval_obs(side(active=(mon(hp=90, energies=2),), bench=(mon(),)),
                     side(active=(mon(hp=60, energies=1),))),
            eval_obs(side(prize=2, active=(mon(),), bench=(mon(), mon())),
                     side(prize=4, active=(mon(hp=30),))),
            eval_obs(side(deck_count=5), side(deck_count=40)),
        ]
        for obs in boards:
            for rp in (0, 1):
                self.assertAlmostEqual(ss.evaluate(obs, rp),
                                       base.evaluate(obs, rp), places=12)

    def test_ss_defaults_inherit_champion_base_weights(self):
        # The scorer's base weights are the champion defaults (so terminal +
        # deck-preservation behaviour is inherited verbatim).
        for k, v in DEFAULT_WEIGHTS.items():
            self.assertEqual(SS_DEFAULT_WEIGHTS[k], v)

    def test_active_energy_term_rewards_attacker_readiness(self):
        # Same board except our Active has more energy => higher value for us.
        ready = eval_obs(side(active=(mon(energies=3),)),
                         side(active=(mon(energies=0),)))
        passive = eval_obs(side(active=(mon(energies=0),)),
                           side(active=(mon(energies=0),)))
        ss = SearchScorerEvaluator()
        self.assertGreater(ss.evaluate(ready, 0), ss.evaluate(passive, 0))

    def test_bench_presence_is_saturating(self):
        # Tested on the additive side-score contribution (the logistic squash in
        # evaluate() confounds a saturation claim, and the uncapped base
        # `pokemon` term keeps growing past the cap): the ss delta vs the
        # champion base isolates the bench term.
        base, ss = HeuristicEvaluator(), SearchScorerEvaluator()

        def ss_delta(bench_n):
            p = side(active=(mon(),), bench=tuple(mon() for _ in range(bench_n)))
            return ss._side_score(p) - base._side_score(p)
        # 0->1->2 bench each adds value below the cap...
        self.assertGreater(ss_delta(1), ss_delta(0))
        self.assertGreater(ss_delta(2), ss_delta(1))
        # ...but the term saturates at cap=2 (3rd/4th bench add nothing).
        self.assertAlmostEqual(ss_delta(2), ss_delta(4), places=12)

    def test_prize_pressure_is_convex(self):
        # The convex term must widen the side-score separation between a
        # near-lethal lead (took 5) and an early lead (took 1) beyond the linear
        # prize_taken term alone. Measured on _side_score to avoid the logistic
        # saturation that confounds a post-squash comparison.
        ss = SearchScorerEvaluator()
        lin = SearchScorerEvaluator(weights={"ss_prize_pressure": 0.0})

        def gap(ev):  # prize=1 => took 5 (near lethal); prize=5 => took 1
            return ev._side_score(side(prize=1)) - ev._side_score(side(prize=5))
        self.assertGreater(gap(ss), gap(lin))

    def test_value_in_unit_interval(self):
        ss = SearchScorerEvaluator()
        for obs in (eval_obs(side(prize=1, active=(mon(energies=3),),
                                  bench=(mon(), mon())), side(prize=6)),
                    eval_obs(side(prize=6), side(prize=1, active=(mon(energies=3),)))):
            v = ss.evaluate(obs, 0)
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)


class TestMakeEvaluator(unittest.TestCase):
    def test_string_spec(self):
        self.assertIsInstance(make_evaluator("searchscorer"), SearchScorerEvaluator)

    def test_dict_spec_with_weights(self):
        ev = make_evaluator({"searchscorer": {"ss_active_energy": 1.0}})
        self.assertIsInstance(ev, SearchScorerEvaluator)
        self.assertEqual(ev.weights["ss_active_energy"], 1.0)

    def test_heuristic_default_unchanged(self):
        ev = make_evaluator("heuristic")
        self.assertIsInstance(ev, HeuristicEvaluator)
        self.assertNotIsInstance(ev, SearchScorerEvaluator)

    def test_unknown_spec_raises(self):
        with self.assertRaises(ValueError):
            make_evaluator("nope")


class TestMctsAgentWiring(unittest.TestCase):
    def _resolved(self, **overrides):
        agent = MctsAgent(seed=1, deck=[1] * 60,
                          card_index={}, **overrides)
        return agent._evaluator

    def test_champion_config_has_no_searchscorer(self):
        # FABLE_CONFIG (no leaf_scorer) must NOT resolve a SearchScorer leaf =>
        # champion path byte-identical (evaluator stays None -> HeuristicEvaluator
        # built lazily in the planner).
        from main import FABLE_CONFIG
        cfg = {k: v for k, v in FABLE_CONFIG.items()}
        ev = self._resolved(**cfg)
        self.assertNotIsInstance(ev, SearchScorerEvaluator)

    def test_leaf_scorer_flag_builds_searchscorer(self):
        ev = self._resolved(leaf_scorer="searchscorer")
        self.assertIsInstance(ev, SearchScorerEvaluator)

    def test_eval_weights_feed_scorer_base(self):
        # The champion deck-preservation gradient must ride into the scorer base.
        ev = self._resolved(leaf_scorer="searchscorer",
                            eval_weights={"deck_low": -0.2, "deck_low_at": 14})
        self.assertIsInstance(ev, SearchScorerEvaluator)
        self.assertEqual(ev.weights["deck_low"], -0.2)
        self.assertEqual(ev.weights["deck_low_at"], 14)

    def test_leaf_scorer_default_off_is_none(self):
        ev = self._resolved()
        self.assertIsNone(ev)


# --- CV A/B aggregation (offline, deterministic fake bench) ------------------
def make_ab_bench(base_map, cand_map):
    """Fake run_bench keyed on config_a identity: the candidate arm sets
    ``leaf_scorer`` so we can route to a different win map to simulate a leaf
    that wins more (or the same). ``*_map`` maps deck basename -> (wins, losses).
    """
    def _bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
               config_b=None, deck_b_path=None):
        is_cand = bool((config_a or {}).get("leaf_scorer"))
        wins, losses = (cand_map if is_cand else base_map)[deck_b_path.split("/")[-1]]
        return {
            "agent_a": agent_a, "agent_b": agent_b, "n_matches": n, "seed": seed,
            "wins_a": wins, "wins_b": losses, "draws": n - wins - losses,
            "unfinished": 0, "exceptions": 0, "rejects": 0,
            "budget_violations_a": 0, "budget_violations_b": 0,
            "planner_fallbacks_a": 0, "planner_fallbacks_b": 0,
        }
    return _bench


class TestCvAB(unittest.TestCase):
    def setUp(self):
        self.pool = cv.build_holdout_pool()
        self.seeds = cv.holdout_seeds(3)
        self.base_cfg = {"time_budget_s": cv.DEFAULT_BUDGET}
        self.cand_cfg = {"time_budget_s": cv.DEFAULT_BUDGET,
                         "leaf_scorer": "searchscorer"}

    def _uniform(self, wins, losses):
        return {c["deck"].split("/")[-1]: (wins, losses) for c in self.pool}

    def test_equal_arms_non_promote(self):
        bench = make_ab_bench(self._uniform(7, 5), self._uniform(7, 5))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertEqual(s["verdict"], "NON-PROMOTE")
        self.assertEqual(s["per_seed_gain"], [0.0, 0.0, 0.0])
        self.assertFalse(s["gate"]["all_seeds_up"])

    def test_strong_candidate_promotes(self):
        # Candidate wins clearly more on every deck => higher R* every seed,
        # zero variance (identical per seed) => infinite z => PROMOTE.
        bench = make_ab_bench(self._uniform(5, 7), self._uniform(11, 1))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertTrue(all(g > 0 for g in s["per_seed_gain"]))
        self.assertTrue(s["gate"]["all_seeds_up"])
        self.assertTrue(s["gate"]["non_degraded"])
        self.assertEqual(s["verdict"], "PROMOTE")

    def test_single_seed_never_promotes(self):
        # One seed => no SEM => improvement_z undefined => screen never promotes.
        bench = make_ab_bench(self._uniform(5, 7), self._uniform(11, 1))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds[:1],
                      n_per_cell=12, bench_fn=bench)
        self.assertIsNone(s["improvement_z"])
        self.assertEqual(s["verdict"], "NON-PROMOTE")

    def test_degraded_candidate_non_promote(self):
        bench = make_ab_bench(self._uniform(9, 3), self._uniform(3, 9))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertFalse(s["gate"]["non_degraded"])
        self.assertEqual(s["verdict"], "NON-PROMOTE")

    def test_faults_block_promotion(self):
        base = make_ab_bench(self._uniform(5, 7), self._uniform(11, 1))

        def faulty(*a, **k):
            rep = base(*a, **k)
            rep["budget_violations_a"] = 1
            return rep
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=faulty)
        self.assertGreater(s["cand_faults"], 0)
        self.assertFalse(s["gate"]["both_arms_clean"])
        self.assertEqual(s["verdict"], "NON-PROMOTE")

    def test_opponent_pool_shared_from_base(self):
        # Both arms must face the SAME opponents (pool built once from base).
        seen = []

        def rec_bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
                      config_b=None, deck_b_path=None):
            seen.append((bool((config_a or {}).get("leaf_scorer")),
                         deck_b_path, config_b))
            return {"agent_a": agent_a, "agent_b": agent_b, "n_matches": n,
                    "seed": seed, "wins_a": 6, "wins_b": 6, "draws": 0,
                    "unfinished": 0, "exceptions": 0, "rejects": 0,
                    "budget_violations_a": 0, "budget_violations_b": 0,
                    "planner_fallbacks_a": 0, "planner_fallbacks_b": 0}
        cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds[:1],
                  n_per_cell=12, bench_fn=rec_bench)
        base_decks = {d for is_c, d, _ in seen if not is_c}
        cand_decks = {d for is_c, d, _ in seen if is_c}
        self.assertEqual(base_decks, cand_decks)


if __name__ == "__main__":
    unittest.main()
