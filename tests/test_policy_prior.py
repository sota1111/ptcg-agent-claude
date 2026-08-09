"""Unit tests for the opt-in hand-crafted PUCT policy prior (SOT-2576).

All tests run OFFLINE (no engine matches): the feature scorer is exercised on
attribute-shaped observation/card doubles, the planner blend + config wiring are
checked directly, and the CV A/B aggregation/verdict is exercised with a
deterministic fake ``bench_fn`` keyed on the ``policy_prior`` flag. The live R*
A/B is verified separately by a real ``eval/cv_holdout.py ab`` invocation.
"""
import os
import sys
import unittest
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from agents import policy_prior as pp
from agents.mcts_agent import MctsAgent
from agents.planner import MctsPlanner, PlannerConfig, _softmax
from eval import cv_holdout as cv

# OptionType ints (cg/api.py)
OT_ENERGY, OT_PLAY, OT_ATTACH, OT_ABILITY, OT_ATTACK = 6, 7, 8, 10, 13
AREA_ACTIVE, AREA_BENCH = 4, 5
CT_POKEMON, CT_ITEM, CT_SUPPORTER = 0, 1, 3


def opt(type_, **raw):
    # OptionView.index is the option's position; the hand/target index a rule
    # reads lives in raw (e.g. PLAY -> raw["index"]), so keep raw intact.
    return SimpleNamespace(index=raw.get("index", 0), type=type_, raw=dict(raw))


def _engine_available() -> bool:
    try:
        import cg  # noqa: F401
        return True
    except Exception:
        return False


def mon(hp, max_hp=None):
    return SimpleNamespace(hp=hp, max_hp=max_hp if max_hp is not None else hp)


def view(options, my_active=None, opp_active=None, hand_ids=None):
    me = SimpleNamespace(active=([my_active] if my_active is not None else []),
                         hand_card_ids=list(hand_ids or []))
    opp = SimpleNamespace(active=([opp_active] if opp_active is not None else []))
    sel = SimpleNamespace(options=list(options))
    return SimpleNamespace(select=sel, me=me, opp=opp)


class FakeCards:
    """Minimal card_index double: id -> card/attack feature namespaces."""

    def __init__(self, cards=None, attacks=None):
        self._cards = cards or {}
        self._attacks = attacks or {}

    def card(self, cid):
        return self._cards.get(cid, SimpleNamespace(pure_draw=False,
                                                    card_type=CT_POKEMON))

    def attack(self, aid):
        return self._attacks.get(aid, SimpleNamespace(damage=0))


class TestFeatureScores(unittest.TestCase):
    def test_ko_attack_rewarded_non_ko_neutral(self):
        cards = FakeCards(attacks={1: SimpleNamespace(damage=120),
                                   2: SimpleNamespace(damage=30)})
        v = view([opt(OT_ATTACK, attackId=1), opt(OT_ATTACK, attackId=2)],
                 opp_active=mon(hp=100))
        scores = pp.policy_prior_feature_scores(v, cards, 0.35)
        self.assertEqual(scores[0], pp.W_LETHAL)   # 120 >= 100 => KO
        self.assertEqual(scores[1], 0.0)           # 30 < 100 => neutral

    def test_ko_attack_needs_opposing_active(self):
        cards = FakeCards(attacks={1: SimpleNamespace(damage=999)})
        v = view([opt(OT_ATTACK, attackId=1)], opp_active=None)
        self.assertEqual(pp.policy_prior_feature_scores(v, cards, 0.35)[0], 0.0)

    def test_attach_to_healthy_active_builds_attacker(self):
        v = view([opt(OT_ATTACH, inPlayArea=AREA_ACTIVE)],
                 my_active=mon(hp=100, max_hp=100))
        s = pp.policy_prior_feature_scores(v, FakeCards(), 0.35)
        self.assertEqual(s[0], pp.W_ATTACH_ATTACKER)

    def test_attach_to_near_ko_active_is_overcommit(self):
        v = view([opt(OT_ATTACH, inPlayArea=AREA_ACTIVE)],
                 my_active=mon(hp=20, max_hp=100))  # 0.2 <= 0.35 => near-KO
        s = pp.policy_prior_feature_scores(v, FakeCards(), 0.35)
        self.assertEqual(s[0], -pp.W_OVERCOMMIT)

    def test_attach_to_bench_never_overcommit(self):
        # Even with a near-KO Active, attaching to the BENCH builds the
        # replacement attacker (rule 3), never the over-commit penalty (rule 4).
        v = view([opt(OT_ATTACH, inPlayArea=AREA_BENCH)],
                 my_active=mon(hp=10, max_hp=100))
        s = pp.policy_prior_feature_scores(v, FakeCards(), 0.35)
        self.assertEqual(s[0], pp.W_ATTACH_ATTACKER)

    def test_energy_option_uses_same_rules_as_attach(self):
        v = view([opt(OT_ENERGY, inPlayArea=AREA_ACTIVE)],
                 my_active=mon(hp=15, max_hp=100))
        s = pp.policy_prior_feature_scores(v, FakeCards(), 0.35)
        self.assertEqual(s[0], -pp.W_OVERCOMMIT)

    def test_develop_plays_rewarded(self):
        cards = FakeCards(cards={
            10: SimpleNamespace(pure_draw=True, card_type=CT_ITEM),   # draw
            11: SimpleNamespace(pure_draw=False, card_type=CT_SUPPORTER),
            12: SimpleNamespace(pure_draw=False, card_type=CT_ITEM),
            13: SimpleNamespace(pure_draw=False, card_type=CT_POKEMON),  # not
        })
        v = view([opt(OT_PLAY, index=0), opt(OT_PLAY, index=1),
                  opt(OT_PLAY, index=2), opt(OT_PLAY, index=3)],
                 hand_ids=[10, 11, 12, 13])
        s = pp.policy_prior_feature_scores(v, cards, 0.35)
        self.assertEqual(s[:3], [pp.W_DEVELOP, pp.W_DEVELOP, pp.W_DEVELOP])
        self.assertEqual(s[3], 0.0)  # a basic Pokémon play is not a develop card

    def test_unknown_options_are_neutral(self):
        v = view([opt(OT_ABILITY), opt(99)])
        self.assertEqual(pp.policy_prior_feature_scores(v, FakeCards(), 0.35),
                         [0.0, 0.0])

    def test_near_ko_frac_boundary(self):
        # hp/max == frac counts as near-KO (<=), just above does not.
        at = view([opt(OT_ATTACH, inPlayArea=AREA_ACTIVE)],
                  my_active=mon(hp=35, max_hp=100))
        above = view([opt(OT_ATTACH, inPlayArea=AREA_ACTIVE)],
                     my_active=mon(hp=36, max_hp=100))
        self.assertEqual(
            pp.policy_prior_feature_scores(at, FakeCards(), 0.35)[0],
            -pp.W_OVERCOMMIT)
        self.assertEqual(
            pp.policy_prior_feature_scores(above, FakeCards(), 0.35)[0],
            pp.W_ATTACH_ATTACKER)


class TestPlannerBlend(unittest.TestCase):
    def _planner(self, **cfg):
        return MctsPlanner(own_deck=[1] * 60,
                           config=PlannerConfig(**cfg), card_index=FakeCards())

    def test_blend_returns_distribution_and_shifts_mass(self):
        # Two attacks, equal greedy prior; only the KO attack gets the hand
        # bonus, so the blend must move probability mass toward it.
        pl = self._planner(policy_prior=True, policy_prior_weight=0.5,
                           policy_prior_temperature=1.0)
        pl._card_index = FakeCards(attacks={1: SimpleNamespace(damage=200),
                                            2: SimpleNamespace(damage=10)})
        v = view([opt(OT_ATTACK, attackId=1), opt(OT_ATTACK, attackId=2)],
                 opp_active=mon(hp=100))
        base = [0.5, 0.5]
        blended = pl._blend_policy_prior(v, [0, 1], base)
        self.assertAlmostEqual(sum(blended), 1.0, places=12)
        self.assertGreater(blended[0], blended[1])   # KO attack favoured
        self.assertGreater(blended[0], base[0])

    def test_weight_zero_is_base_prior(self):
        pl = self._planner(policy_prior=True, policy_prior_weight=0.0)
        pl._card_index = FakeCards(attacks={1: SimpleNamespace(damage=200)})
        v = view([opt(OT_ATTACK, attackId=1), opt(OT_ATTACK, attackId=2)],
                 opp_active=mon(hp=100))
        base = [0.7, 0.3]
        self.assertEqual(pl._blend_policy_prior(v, [0, 1], base), base)

    def test_weight_one_is_hand_prior(self):
        pl = self._planner(policy_prior=True, policy_prior_weight=1.0,
                           policy_prior_temperature=1.0)
        pl._card_index = FakeCards(attacks={1: SimpleNamespace(damage=200),
                                            2: SimpleNamespace(damage=10)})
        v = view([opt(OT_ATTACK, attackId=1), opt(OT_ATTACK, attackId=2)],
                 opp_active=mon(hp=100))
        hand = _softmax([pp.W_LETHAL, 0.0], 1.0)
        blended = pl._blend_policy_prior(v, [0, 1], [0.5, 0.5])
        for got, want in zip(blended, hand):
            self.assertAlmostEqual(got, want, places=12)


class TestConfigDefaultsAndWiring(unittest.TestCase):
    def test_defaults_are_off(self):
        c = PlannerConfig()
        self.assertFalse(c.policy_prior)
        self.assertIsNone(c.c_puct)

    def test_fable_config_does_not_set_policy_prior(self):
        from main import FABLE_CONFIG
        self.assertNotIn("policy_prior", FABLE_CONFIG)
        self.assertNotIn("c_puct", FABLE_CONFIG)

    def test_mcts_agent_wires_flags_into_planner_config(self):
        agent = MctsAgent(seed=1, deck=[1] * 60, card_index={},
                          policy_prior=True, c_puct=1.7,
                          policy_prior_weight=0.4)
        self.assertTrue(agent.config.policy_prior)
        self.assertEqual(agent.config.c_puct, 1.7)
        self.assertEqual(agent.config.policy_prior_weight, 0.4)

    def test_c_puct_none_keeps_uct_c_in_select(self):
        # A node double: one edge, no visits. best_key with c_puct None uses
        # uct_c; overriding c_puct changes the exploration term.
        node = SimpleNamespace(edges=[[[0], None, 0, 0.0]],
                               priors=[1.0], actor=0)
        base = MctsPlanner(own_deck=[1] * 60,
                           config=PlannerConfig(uct_c=1.4), card_index=FakeCards())
        over = MctsPlanner(own_deck=[1] * 60,
                           config=PlannerConfig(uct_c=1.4, c_puct=5.0),
                           card_index=FakeCards())
        # Same single edge selected either way (only one), but the branch is
        # exercised; assert no exception and correct edge returned.
        self.assertIs(base._select_edge(node, 0), node.edges[0])
        self.assertIs(over._select_edge(node, 0), node.edges[0])


# --- CV A/B aggregation (offline, deterministic fake bench) ------------------
def make_ab_bench(base_map, cand_map):
    """Fake run_bench keyed on the candidate's ``policy_prior`` flag so we can
    route the two arms to different win maps. ``*_map`` maps deck basename ->
    (wins, losses)."""
    def _bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
               config_b=None, deck_b_path=None):
        is_cand = bool((config_a or {}).get("policy_prior"))
        wins, losses = (cand_map if is_cand else base_map)[
            deck_b_path.split("/")[-1]]
        return {
            "agent_a": agent_a, "agent_b": agent_b, "n_matches": n, "seed": seed,
            "wins_a": wins, "wins_b": losses, "draws": n - wins - losses,
            "unfinished": 0, "exceptions": 0, "rejects": 0,
            "budget_violations_a": 0, "budget_violations_b": 0,
            "planner_fallbacks_a": 0, "planner_fallbacks_b": 0,
        }
    return _bench


@unittest.skipUnless(_engine_available(),
                     "cg engine absent: live A/B validates the CV path")
class TestCvAB(unittest.TestCase):
    def setUp(self):
        self.pool = cv.build_holdout_pool()
        self.seeds = cv.holdout_seeds(3)
        self.base_cfg = {"time_budget_s": cv.DEFAULT_BUDGET}
        self.cand_cfg = {"time_budget_s": cv.DEFAULT_BUDGET, "policy_prior": True}

    def _uniform(self, wins, losses):
        return {c["deck"].split("/")[-1]: (wins, losses) for c in self.pool}

    def test_equal_arms_non_promote(self):
        bench = make_ab_bench(self._uniform(7, 5), self._uniform(7, 5))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertEqual(s["verdict"], "NON-PROMOTE")
        self.assertFalse(s["gate"]["all_seeds_up"])

    def test_strong_candidate_promotes(self):
        bench = make_ab_bench(self._uniform(5, 7), self._uniform(11, 1))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertTrue(all(g > 0 for g in s["per_seed_gain"]))
        self.assertTrue(s["gate"]["all_seeds_up"])
        self.assertTrue(s["gate"]["non_degraded"])
        self.assertEqual(s["verdict"], "PROMOTE")

    def test_degraded_candidate_non_promote(self):
        bench = make_ab_bench(self._uniform(9, 3), self._uniform(3, 9))
        s = cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds,
                      n_per_cell=12, bench_fn=bench)
        self.assertFalse(s["gate"]["non_degraded"])
        self.assertEqual(s["verdict"], "NON-PROMOTE")

    def test_opponent_pool_shared_from_base(self):
        seen = []

        def rec_bench(agent_a, agent_b, n, seed, deck_path, config_a=None,
                      config_b=None, deck_b_path=None):
            seen.append((bool((config_a or {}).get("policy_prior")), deck_b_path))
            return {"agent_a": agent_a, "agent_b": agent_b, "n_matches": n,
                    "seed": seed, "wins_a": 6, "wins_b": 6, "draws": 0,
                    "unfinished": 0, "exceptions": 0, "rejects": 0,
                    "budget_violations_a": 0, "budget_violations_b": 0,
                    "planner_fallbacks_a": 0, "planner_fallbacks_b": 0}
        cv.run_ab(self.base_cfg, self.cand_cfg, seeds=self.seeds[:1],
                  n_per_cell=12, bench_fn=rec_bench)
        base_decks = {d for is_c, d in seen if not is_c}
        cand_decks = {d for is_c, d in seen if is_c}
        self.assertEqual(base_decks, cand_decks)


if __name__ == "__main__":
    unittest.main()
