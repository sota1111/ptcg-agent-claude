"""Determinized MCTS planner (SOT-1795, from ptcg-agent-matsu SOT-1672).

Built on the engine's determinization search API (cg/api.py:517-639). Each
decision:

1. samples `n_worlds` determinizations — assignments of the hidden zones
   (own deck order / facedown prizes, opponent hand / deck / prizes /
   facedown Active) consistent with all visible information (discards,
   boards, face-up prizes, stadium ownership are subtracted from the
   candidate pool);
2. runs PUCT-guided tree search in each world THROUGH the engine (the
   engine's search API remains the single source of truth for legality and
   state transitions — this module never simulates rules itself);
3. aggregates root-action statistics across worlds and returns the action
   with the most total visits, deviating from the greedy prior only past
   `deviate_margin` (the SOT-1672 decisive parameter, champion 0.1).

Chance events (coin flips) are made explicit with
`search_begin(manual_coin=True)` and sampled 50/50 from the injected agent
Rng, never left to the engine's internal non-injectable RNG. The engine
keeps its own RNG for shuffle effects, so the same-seed reproducibility
guarantee is scoped to AGENT-side randomness (tests pin it against a
deterministic backend double).

Anytime contract: the search consumes at most `budget * budget_fraction`
(default 80%) and can be cut off at ANY point — before the first iteration
completes the best-so-far action is the greedy prior (root candidates are
ordered by GreedyAgent scores), so a legal, sensible action is always
returned.

fable deltas vs the matsu champion planner (SOT-1795):
- In-tree/rollout selection counts come from the 竹式 per-context table
  (`agents.rule_policy.preferred_count`, all 49 contexts explicit) instead
  of matsu's crude "any known context -> max"; the table also applies the
  actor's deck-reserve draw guard inside the tree.
- The mctsS TurnSolver (SOT-1677) and value-net Early Cutoff (SOT-1679) are
  NOT ported — neither beat the matsu champion in its confirm gates.
- The root deck guard (`deck_guard_threshold`, SOT-1704/1729) is ported but
  defaults OFF: matsu's screens rejected it (0.44/0.40 vs champion). The
  standing self-deck-out steer is the evaluator's `deck_low` gradient plus
  the rule-policy draw guard.

All randomness flows through the per-decision `Rng` stream passed to
`plan()`; this module never touches global `random`.
"""
import math
import time
from dataclasses import dataclass

from . import actions
from .evaluator import HeuristicEvaluator
from .greedy_agent import GreedyAgent, _COUNT_MAX_CONTEXTS, _YES_CONTEXTS
from .observation import View, adapt_engine_obs
from .policy_prior import policy_prior_feature_scores
from .rule_policy import preferred_count
from .take_tactics import TacticalGreedyAgent

# --- OptionType tiers for the lightweight rollout policy ---------------------
# Mirrors cg/api.py:120-187 (values as plain ints, unknown values -> default).
# Ordering lesson from SOT-1671: development actions (EVOLVE/ABILITY/ATTACH/
# PLAY) must rank ABOVE attacking (attacks end the turn), and attacking above
# RETREAT/END.
_TIER = {
    9: 70.0,   # EVOLVE
    10: 60.0,  # ABILITY
    8: 45.0,   # ATTACH
    7: 40.0,   # PLAY
    13: 20.0,  # ATTACK
    15: 10.0,  # SKILL
    12: 4.0,   # RETREAT
    14: 0.0,   # END
}
_TIER_DEFAULT = 10.0  # unknown option types: between END and real actions
_OT_YES, _OT_NO, _OT_NUMBER = 1, 2, 0

_CTX_COIN = 46  # SelectContext.COIN_HEAD (cg/api.py:114) — chance node marker


@dataclass
class PlannerConfig:
    """External parameters (matsu SOT-1673 ablation points)."""
    n_worlds: int = 3            # determinizations per decision (N)
    uct_c: float = 1.4           # PUCT exploration constant
    prior_temperature: float = 40.0  # softmax temp over greedy/tier scores
    rollout: str = "greedy"      # rollout policy: "greedy" | "heuristic" | "random"
    rollout_depth: int = 60      # rollout step cap before leaf evaluation
    rollout_turns: int = 2       # rollout turn-boundary cap (evaluate at the
                                 # start of a turn, when the board is settled)
    max_tree_depth: int = 4      # tree depth before switching to rollout
    max_root_actions: int = 12   # root candidate-action cap
    max_child_actions: int = 8   # in-tree candidate-action cap
    # Progressive widening (SOT-1864). When ON, a node only *considers* its
    # top-prior `ceil(pw_c * (node_visits+1)**pw_alpha)` edges for selection;
    # the rest unlock as the node accrues visits. This is what makes a deeper
    # tree (max_tree_depth>=2) tractable inside a fixed iteration budget:
    # without it the branching factor (max_root_actions * max_child_actions)
    # spreads the saturated ~600 iterations/decision (SOT-1836) too thin to
    # read past the first ply. Default OFF => `_select_edge` is byte-identical
    # to the champion's, so FABLE_CONFIG (depth1, pw_enabled unset) is unchanged.
    pw_enabled: bool = False
    pw_c: float = 1.0            # widening coefficient
    pw_alpha: float = 0.5        # widening exponent (0<alpha<1)
    # Root-only self-deck-out guard (matsu SOT-1704). Zero disables it. At or
    # below the threshold, pure draw plays/abilities are removed before the
    # max_root_actions cap; lethal lines and an all-filtered fallback remain.
    # Default OFF for fable: matsu's screens rejected the root guard.
    deck_guard_threshold: int = 0
    # Prize-race condition on the root guard (matsu SOT-1729): when > 0, the
    # guard fires only while we still need at least this many prizes.
    deck_guard_prize_gate: int = 0
    time_budget_s: float = 0.1   # per-decision wall-clock budget
    budget_fraction: float = 0.8 # search cutoff fraction (rest is margin)
    # Iteration bound. Normally the wall clock binds first; the default cap
    # only stops degenerate endgame spins on saturated trees. A LOW value
    # (that always binds before the clock) removes the wall clock from the
    # decision path (see the repro tests, which pair it with a
    # deterministic backend).
    max_iterations: int | None = 2000
    # Deviate from the greedy prior (candidate 0) only when the challenger's
    # pooled mean value beats the prior's by this margin (SOT-1672: ~0.1 was
    # the decisive setting, 0.577 -> 0.63).
    deviate_margin: float = 0.0
    # take-tactics injection (SOT-1892), each independently opt-in. Default
    # OFF => the champion's GreedyAgent scores everywhere, byte-identical
    # behaviour. ON swaps in TacticalGreedyAgent (take_tactics.py) for the
    # root action prior / the rollout policy respectively.
    tactics_prior: bool = False
    tactics_rollout: bool = False
    # Learned action prior (SOT-1916 expert iteration). Opt-in path to a
    # policy-net JSON (agents/policy_net.py); when set, the ROOT prior scores
    # come from the learned per-option scorer (agents/learned_prior.py) instead
    # of GreedyAgent, feeding the same PUCT ranking/softmax. Default None =>
    # champion behaviour byte-identical. In-tree node priors are unchanged
    # (they use the type-tier heuristic, not the prior agent).
    learned_prior_path: str | None = None
    # Early-bench development boost (SOT-1941, opt-in — both 0 => champion
    # byte-identical). Raises the greedy prior/rollout priority of playing a
    # basic Pokémon to the bench while the bench sits below `early_bench_floor`
    # slots (board-wipe insurance at the action-order layer, distinct from the
    # SOT-1863 leaf-eval bench_dev term). Fed into the shared GreedyAgent that
    # serves the root prior and the rollout policy.
    early_bench: float = 0.0
    early_bench_floor: int = 0
    # Conditional survival-bench boost (SOT-2367, opt-in — all three off =>
    # champion byte-identical). Fed into the shared GreedyAgent that serves the
    # root prior and rollout policy. Unlike the always-on early_bench above,
    # this boost fires ONLY when a board wipe is imminent: bench below
    # `survival_bench_floor` AND the Active is near-KO (HP fraction at or below
    # `survival_hp_frac`) or absent. Targets the SOT-2365 `unpromotable`
    # board_wipe cause (Active KO'd with an empty bench). See
    # agents/greedy_agent.GreedyAgent._survival_bench_boost_value.
    survival_bench: float = 0.0
    survival_bench_floor: int = 0
    survival_hp_frac: float = 0.0
    # Wipe-risk conservative retreat / anti-overcommit search behaviour (SOT-
    # 2366, opt-in — both biases 0 => champion byte-identical). Fed into the
    # shared GreedyAgent that serves the root prior and rollout policy. When the
    # root player's Active is doomed (current HP <= `active_vulnerable_hp_frac`
    # of max AND the opponent's Active can KO it next turn), it RAISES the
    # retreat option priority by `wipe_retreat_bias` (only if a survivable bench
    # target exists) and LOWERS attach-to-active / evolve-of-active priority by
    # `wipe_overcommit_penalty`. Targets the SOT-2365 `doomed_active_overcommit`
    # board_wipe cause; a search/action lever, not an eval bonus (SOT-2335) nor
    # a bench-play bias (SOT-2367). See agents/greedy_agent.GreedyAgent.
    wipe_retreat_bias: float = 0.0
    wipe_overcommit_penalty: float = 0.0
    active_vulnerable_hp_frac: float = 0.0
    # Single-Observer ISMCTS (SOT-2403, opt-in — default OFF => champion
    # byte-identical, main.py/FABLE_CONFIG untouched). When True the planner
    # abandons the per-world determinized trees (independent tree per
    # determinization, root statistics AVERAGED across worlds in `_best_action`
    # — the classic strategy-fusion failure mode) for a SINGLE shared
    # information-set tree: statistics for a decision point aggregate into one
    # node across all determinizations, selection considers only the actions
    # LEGAL in the currently sampled world (legal-action filter), and the UCB
    # exploration term is corrected by each action's availability count
    # (Cowling et al. 2012). The determinization POOL is still the champion's
    # `n_worlds` sampling (reused for a controlled A/B: the only thing that
    # changes is the aggregation structure, not the world source), and the
    # engine search API remains the single source of truth for legality and
    # transitions (search_step forks a child state, so a world root is descended
    # many times). Root actions are chosen from the single shared statistic
    # (per-world averaging abolished). See `_plan_ismcts`.
    ismcts: bool = False
    # Self-play recording hook (train/gen_policy.py). When True the planner
    # stores the root's per-option aggregate visit counts in `last_root` after
    # each single-select decision, so the recorder can label states with the
    # MCTS visit distribution π. No effect on the returned action.
    record_root: bool = False
    # Hand-crafted PUCT policy prior (SOT-2576, opt-in — default OFF => champion
    # `_root_candidates` byte-identical, main.py/FABLE_CONFIG never set it). When
    # True, the ROOT single-select prior blends a softmax over cheap TCG-domain
    # feature scores (agents/policy_prior.py: finish-KO / develop-before-commit /
    # build-the-attacker / suppress over-commit) into the existing greedy softmax
    # prior, front-loading the depth-1 PUCT bandit onto the good moves at low
    # budget. Only the root single-select is affected; count-selects and in-tree
    # node priors are unchanged. The feature weights are frozen module constants
    # (NOT swept here) to keep the prior honest against the leak-free-CV gate.
    policy_prior: bool = False
    # Blend weight w in P = (1-w)·P_greedy + w·P_hand (0 => champion prior only,
    # 1 => hand prior only). Frozen default 0.5 (no holdout weight sweep).
    policy_prior_weight: float = 0.5
    # Softmax temperature over the hand feature scores (smaller => sharper).
    policy_prior_temperature: float = 1.0
    # Current-HP fraction at or below which the root player's Active counts as
    # near-KO for the over-commit-suppression rule (rule 4).
    policy_prior_near_ko_frac: float = 0.35
    # Optional PUCT exploration-constant override used ONLY when set (None =>
    # `_select_edge` uses `uct_c`, byte-identical to the champion). Lets a
    # policy-prior candidate pin its own c_puct without disturbing the default.
    c_puct: float | None = None


@dataclass
class Fills:
    """Predicted hidden-zone card IDs passed to search_begin."""
    my_deck: list
    my_prize: list
    opp_deck: list
    opp_prize: list
    opp_hand: list
    opp_active: list


class EngineBackend:
    """cg.api search wrapper (imported lazily; absent on CI)."""

    def __init__(self):
        from cg import api
        self._api = api

    def begin(self, raw_obs: dict, fills: Fills, manual_coin: bool = True):
        obs = self._api.to_observation_class(raw_obs)
        st = self._api.search_begin(
            obs, fills.my_deck, fills.my_prize, fills.opp_deck,
            fills.opp_prize, fills.opp_hand, fills.opp_active,
            manual_coin=manual_coin)
        return st.searchId, st.observation

    def step(self, sid: int, action: list):
        st = self._api.search_step(sid, list(action))
        return st.searchId, st.observation

    def release(self, sid: int) -> None:
        self._api.search_release(sid)

    def end(self) -> None:
        self._api.search_end()


# --- determinization ----------------------------------------------------------

def _card_ids_of(cards) -> list:
    return [c.get("id") for c in (cards or ()) if isinstance(c, dict)]


def _visible_ids(player: dict, stadium_ids: list) -> list:
    """All card IDs visibly owned by `player` (subtracted from its pool)."""
    ids = _card_ids_of(player.get("hand"))
    ids += _card_ids_of(player.get("discard"))
    for pk in list(player.get("active") or ()) + list(player.get("bench") or ()):
        if not isinstance(pk, dict):
            continue  # facedown Pokémon: identity unknown, stays in the pool
        ids.append(pk.get("id"))
        ids += _card_ids_of(pk.get("energyCards"))
        ids += _card_ids_of(pk.get("tools"))
        ids += _card_ids_of(pk.get("preEvolution"))
    ids += _card_ids_of([c for c in (player.get("prize") or ())
                         if isinstance(c, dict)])  # face-up prizes only
    ids += stadium_ids
    return [i for i in ids if i is not None]


def _pool_minus(deck: list, seen: list) -> list:
    pool = list(deck)
    for cid in seen:
        if cid in pool:
            pool.remove(cid)
    return pool


def sample_fills(raw_obs: dict, own_deck: list, rng, card_index) -> Fills:
    """One determinization consistent with the visible information.

    Opponent model: MIRROR — the opponent is assumed to play the same
    60-card list as us (exactly true in self-play benches). If the mirror
    pool does not cover the required counts (non-mirror opponent), the pool
    is padded by resampling its own items — sizes then still satisfy the
    search_begin length contract.
    """
    current = raw_obs.get("current") or {}
    players = current.get("players") or ({}, {})
    yi = current.get("yourIndex", 0)
    me, opp = players[yi], players[1 - yi]

    # Stadium cards belong to whoever played them (Card.playerIndex).
    stadium = [c for c in (current.get("stadium") or ()) if isinstance(c, dict)]
    my_stadium = [c.get("id") for c in stadium if c.get("playerIndex") == yi]
    opp_stadium = [c.get("id") for c in stadium if c.get("playerIndex") != yi]

    my_pool = _pool_minus(own_deck, _visible_ids(me, my_stadium))
    opp_pool = _pool_minus(own_deck, _visible_ids(opp, opp_stadium))
    rng.shuffle(my_pool)
    rng.shuffle(opp_pool)

    my_deck_n = me.get("deckCount", 0) or 0
    my_prize = list(me.get("prize") or ())
    opp_deck_n = opp.get("deckCount", 0) or 0
    opp_prize_n = len(opp.get("prize") or ())
    opp_hand_n = opp.get("handCount", 0) or 0

    def take(pool, n):
        while len(pool) < n:  # non-mirror opponent: pad by resampling
            pool.append(rng.choice(own_deck))
        out, rest = pool[:n], pool[n:]
        return out, rest

    my_deck_fill, my_pool = take(my_pool, my_deck_n)
    # Keep face-up prize slots at their positions; fill facedown slots.
    my_prize_fill = []
    for slot in my_prize:
        if isinstance(slot, dict) and slot.get("id") is not None:
            my_prize_fill.append(slot["id"])
        else:
            picked, my_pool = take(my_pool, 1)
            my_prize_fill.append(picked[0])

    opp_deck_fill, opp_pool = take(opp_pool, opp_deck_n)
    opp_prize_fill, opp_pool = take(opp_pool, opp_prize_n)
    opp_hand_fill, opp_pool = take(opp_pool, opp_hand_n)

    # search_begin requires >=1 Basic Pokémon in the opponent deck at setup.
    if opp_deck_fill and not any(card_index.card(c).basic for c in opp_deck_fill):
        for src in (opp_hand_fill, opp_prize_fill):
            j = next((k for k, c in enumerate(src)
                      if card_index.card(c).basic), None)
            if j is not None:
                opp_deck_fill[0], src[j] = src[j], opp_deck_fill[0]
                break

    # Facedown opponent Active must be predicted with a Pokémon card ID.
    opp_active_fill = []
    opp_active = list(opp.get("active") or ())
    if opp_active and opp_active[0] is None:
        candidates = opp_hand_fill + opp_deck_fill + list(own_deck)
        pick = next((c for c in candidates if card_index.card(c).basic), None)
        if pick is None:
            pick = next((c for c in candidates
                         if card_index.card(c).card_type == 0), own_deck[0])
        opp_active_fill = [pick]

    return Fills(my_deck_fill, my_prize_fill, opp_deck_fill,
                 opp_prize_fill, opp_hand_fill, opp_active_fill)


# --- duck-typed accessors over engine search observations ---------------------

def _obs_result(obs) -> int:
    current = getattr(obs, "current", None)
    r = getattr(current, "result", -1) if current is not None else -1
    return -1 if r is None else r


def _obs_actor(obs) -> int:
    current = getattr(obs, "current", None)
    return getattr(current, "yourIndex", 0) if current is not None else 0


def _actor_deck_count(obs):
    """Remaining deck of the side to act, for the in-tree draw guard."""
    current = getattr(obs, "current", None)
    if current is None:
        return None
    players = getattr(current, "players", None) or ()
    actor = getattr(current, "yourIndex", 0) or 0
    if len(players) <= actor:
        return None
    return getattr(players[actor], "deckCount", None)


def _sel_bounds(sel) -> tuple:
    n = len(sel.option or ())
    hi = min(max(sel.maxCount, 0), n)
    lo = min(max(sel.minCount, 0), hi)
    return n, lo, hi


def _terminal_value(obs, root_player: int):
    r = _obs_result(obs)
    if r == -1:
        return None
    if r == root_player:
        return 1.0
    if r == 1 - root_player:
        return 0.0
    return 0.5  # draw


# --- tree ---------------------------------------------------------------------

class _Node:
    __slots__ = ("sid", "obs", "actor", "terminal", "edges", "priors")

    def __init__(self, sid, obs, root_player):
        self.sid = sid
        self.obs = obs
        self.actor = _obs_actor(obs)
        self.terminal = _terminal_value(obs, root_player)
        self.edges = []   # [action(list), child(_Node|None), visits, value_sum]
        self.priors = []


class _World:
    __slots__ = ("root", "iterations")

    def __init__(self, root):
        self.root = root
        self.iterations = 0


class _ISNode:
    """Shared information-set node (SO-ISMCTS, SOT-2403).

    Unlike `_Node` there is no `sid`/`obs`: a shared node stands for a decision
    point across MANY determinizations, so it stores only statistics keyed by a
    determinization-stable action key (the ROOT uses its fill-independent
    candidate position; deeper nodes use the canonical option key from
    `_opt_key`). `stats[key] = [visits, value_sum, availability]` where
    availability counts how many descents reached this node with `key` legal —
    the ISMCTS correction that keeps rarely-available actions from looking
    under-explored.
    """
    __slots__ = ("stats", "children", "priors")

    def __init__(self):
        self.stats = {}     # key -> [visits, value_sum, availability]
        self.children = {}  # key -> _ISNode
        self.priors = {}    # key -> prior probability (PUCT)


def _softmax(scores, temperature) -> list:
    if not scores:
        return []
    t = max(temperature, 1e-6)
    m = max(scores)
    exps = [math.exp((s - m) / t) for s in scores]
    z = sum(exps)
    return [e / z for e in exps]


class MctsPlanner:
    """Determinized, anytime, PUCT-guided MCTS over the engine search API."""

    def __init__(self, own_deck, config=None, evaluator=None, backend=None,
                 card_index=None, clock=time.perf_counter, fills_fn=None):
        if not own_deck:
            raise ValueError("MctsPlanner requires the agent's 60-card deck")
        # Determinization source: `fills_fn(raw_obs, own_deck, rng, card_index)
        # -> Fills` replaces sample_fills per world. Constructor-injection
        # only; MctsAgent never sets it, so a battle agent always samples its
        # worlds from the information set.
        self._fills_fn = fills_fn or sample_fills
        self.config = config or PlannerConfig()
        self.evaluator = evaluator or HeuristicEvaluator()
        self._own_deck = list(own_deck)
        self._backend = backend
        self._card_index = card_index
        self._clock = clock
        self._greedy = GreedyAgent(
            seed=0, card_index=card_index,
            bench_boost=self.config.early_bench,
            bench_floor=self.config.early_bench_floor,
            survival_bench_boost=self.config.survival_bench,
            survival_bench_floor=self.config.survival_bench_floor,
            survival_hp_frac=self.config.survival_hp_frac,
            wipe_retreat_bias=self.config.wipe_retreat_bias,
            wipe_overcommit_penalty=self.config.wipe_overcommit_penalty,
            active_vulnerable_hp_frac=self.config.active_vulnerable_hp_frac)
        # take-tactics injection points (SOT-1892): one shared tactical
        # scorer serves whichever of prior/rollout is switched on; with both
        # OFF (champion default) these are aliases of the plain greedy.
        self._prior_agent = self._greedy
        self._rollout_agent = self._greedy
        if self.config.tactics_prior or self.config.tactics_rollout:
            tactical = TacticalGreedyAgent(seed=0, card_index=card_index)
            if self.config.tactics_prior:
                self._prior_agent = tactical
            if self.config.tactics_rollout:
                self._rollout_agent = tactical
        # Learned action prior (SOT-1916): opt-in, replaces the root prior
        # scores only. Loaded once here so the JSON read never lands inside a
        # timed decision (budget criterion), mirroring the value-net eager load.
        self._learned_prior = None
        if self.config.learned_prior_path:
            from .learned_prior import LearnedPrior
            self._learned_prior = LearnedPrior.from_path(
                self.config.learned_prior_path, card_index=self.cards)
        self.degraded_count = 0   # decisions answered by the greedy prior
        self.last_stats = {}
        self.last_root = None     # per-option visit record (record_root)

    @property
    def backend(self):
        if self._backend is None:
            self._backend = EngineBackend()
        return self._backend

    @property
    def cards(self):
        if self._card_index is None:
            self._card_index = self._greedy.cards
        return self._card_index

    # ---- public API -----------------------------------------------------

    def plan(self, view: View, rng, budget_s: float | None = None) -> list:
        cfg = self.config
        budget = cfg.time_budget_s if budget_s is None else budget_s
        t0 = self._clock()
        deadline = t0 + budget * cfg.budget_fraction
        if cfg.record_root:
            self.last_root = None

        candidates, priors = self._root_candidates(view, rng)
        if len(candidates) == 1:
            self.last_stats = {"iterations": 0, "worlds": 0, "forced": True}
            return list(candidates[0])

        root_player = view.your_index
        if cfg.ismcts:
            return self._plan_ismcts(view, candidates, priors, root_player,
                                     rng, deadline, t0)
        worlds = []
        iterations = 0
        try:
            for _ in range(max(1, cfg.n_worlds)):
                if worlds and self._clock() >= deadline:
                    break
                try:
                    worlds.append(self._make_world(
                        view.raw, candidates, priors, root_player, rng))
                except Exception:
                    continue  # inconsistent fills etc.: skip this world
            if not worlds:
                self.degraded_count += 1
                self.last_stats = {"iterations": 0, "worlds": 0,
                                   "degraded": True}
                return list(candidates[0])  # greedy prior (anytime default)

            while self._clock() < deadline:
                if cfg.max_iterations is not None \
                        and iterations >= cfg.max_iterations:
                    break
                self._iterate(worlds[iterations % len(worlds)],
                              root_player, rng, deadline)
                iterations += 1
        finally:
            try:
                self.backend.end()
            except Exception:
                pass

        best = self._best_action(candidates, worlds, cfg.deviate_margin)
        self.last_stats = {"iterations": iterations, "worlds": len(worlds),
                           "elapsed_s": self._clock() - t0}
        if cfg.record_root:
            self.last_root = self._record_root(candidates, worlds)
        return list(best)

    @staticmethod
    def _record_root(candidates, worlds):
        """Per-option aggregate root visits for single-select decisions, as the
        policy-net training target (train/gen_policy.py). Returns None unless
        every candidate is one option (multi-/count-select is out of the policy
        net's distribution) and some visits were accrued."""
        if not worlds or not candidates:
            return None
        if not all(len(a) == 1 for a in candidates):
            return None
        totals = [0] * len(candidates)
        for world in worlds:
            for i, edge in enumerate(world.root.edges):
                if i < len(totals):
                    totals[i] += edge[2]
        if sum(totals) <= 0 or len(candidates) < 2:
            return None
        return {"opt_visits": {candidates[i][0]: totals[i]
                               for i in range(len(candidates))}}

    # ---- root candidates --------------------------------------------------

    def _root_candidates(self, view: View, rng) -> tuple:
        """Candidate root actions ordered by greedy prior (index 0 = prior
        best), with softmax priors. Forced selections return one candidate."""
        cfg = self.config
        sel = view.select
        lo, hi = actions.count_bounds(sel)
        n = len(sel.options)
        if lo == hi and lo in (0, n):  # forced: empty or take-everything
            return [sorted(range(lo))] if lo == 0 else [list(range(n))], [1.0]
        scores = self._prior_agent.score_options(view)
        # Learned action prior (SOT-1916): only the single-select case is in the
        # policy net's training distribution (train/gen_policy.py records those),
        # so the learned correction is applied there and count-selections keep
        # the greedy prior. The greedy scores are the net's own input feature.
        if self._learned_prior is not None and lo == hi == 1:
            scores = self._learned_prior.prior_scores(view, scores)
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        if lo == hi == 1:
            order = self._guarded_root_order(view, order)
            picked = order[:cfg.max_root_actions]
            prior = _softmax([scores[i] for i in picked], cfg.prior_temperature)
            if cfg.policy_prior:
                prior = self._blend_policy_prior(view, picked, prior)
            return ([[i] for i in picked], prior)
        # Count selection: greedy's own pick first, then extreme-count
        # top-score sets, then random legal samples for diversity.
        cands = [tuple(sorted(self._prior_agent.choose(view)))]
        for k in (lo, hi):
            cands.append(tuple(sorted(order[:k])))
        attempts = 0
        while len(set(cands)) < cfg.max_root_actions and attempts < 40:
            attempts += 1
            k = rng.randint(lo, hi)
            cands.append(tuple(sorted(rng.sample(range(n), k))))
        uniq = list(dict.fromkeys(cands))[:cfg.max_root_actions]
        prior_scores = [sum(scores[i] for i in a) for a in uniq]
        return ([list(a) for a in uniq],
                _softmax(prior_scores, cfg.prior_temperature))

    def _blend_policy_prior(self, view: View, picked: list,
                            base_prior: list) -> list:
        """Blend the hand-crafted policy prior (SOT-2576) into the root prior.

        ``P(a) = (1-w)·P_greedy(a) + w·P_hand(a)`` over the picked root options,
        where ``P_hand`` is a softmax of the frozen TCG feature scores. Only
        reached when ``config.policy_prior`` is on, so the champion path is
        unaffected. The result stays a probability distribution (both inputs sum
        to 1 and w in [0,1]), so the PUCT selection formula is unchanged."""
        cfg = self.config
        feats = policy_prior_feature_scores(
            view, self.cards, cfg.policy_prior_near_ko_frac)
        hand = _softmax([feats[i] for i in picked],
                        cfg.policy_prior_temperature)
        w = cfg.policy_prior_weight
        return [(1.0 - w) * b + w * h for b, h in zip(base_prior, hand)]

    def _guarded_root_order(self, view: View, order: list) -> list:
        """Suppress non-progress draw actions when deck-out is imminent.

        Filtering happens only at the root candidate enumeration point, so it
        cannot alter determinization, tree search, or ``deviate_margin``.
        """
        threshold = self.config.deck_guard_threshold
        if threshold <= 0 or view.me.deck_count > threshold:
            return order
        gate = self.config.deck_guard_prize_gate
        if gate > 0 and view.me.prize_count < gate:
            return order
        kept = [i for i in order
                if (self._is_lethal_option(view, i)
                    or not self._is_pure_draw_option(view, i))]
        return kept or order

    def _is_pure_draw_option(self, view: View, option_index: int) -> bool:
        opt = view.select.options[option_index]
        raw = opt.raw
        card_id = None
        if opt.type == 7:  # PLAY: index within own hand
            hand = view.me.hand_card_ids or []
            index = raw.get("index")
            if index is not None and 0 <= index < len(hand):
                card_id = hand[index]
        elif opt.type == 10:  # ABILITY: area/index identifies the Pokemon
            pokemon = view.find_pokemon(
                view.your_index, raw.get("area"), raw.get("index"))
            card_id = pokemon.card_id if pokemon is not None else None
        return card_id is not None and self.cards.card(card_id).pure_draw

    def _is_lethal_option(self, view: View, option_index: int) -> bool:
        opt = view.select.options[option_index]
        if opt.type != 13 or not view.opp.active:
            return False
        defender = view.opp.active[0]
        if defender is None:
            return False
        attack = self.cards.attack(opt.raw.get("attackId"))
        prize_value = self.cards.card(defender.card_id).prize_value
        return (attack.damage >= defender.hp
                and prize_value >= view.opp.prize_count)

    # ---- worlds -----------------------------------------------------------

    def _make_world(self, raw_obs, candidates, priors, root_player, rng):
        fills = self._fills_fn(raw_obs, self._own_deck, rng, self.cards)
        sid, obs = self.backend.begin(raw_obs, fills, manual_coin=True)
        root = _Node(sid, obs, root_player)
        if root.terminal is None:
            n_opts = len(root.obs.select.option or ())
            for a in candidates:
                if any(i >= n_opts for i in a):
                    raise ValueError("world root select mismatch")
        root.edges = [[list(a), None, 0, 0.0] for a in candidates]
        root.priors = list(priors)
        return _World(root)

    # ---- one PUCT iteration -------------------------------------------------

    def _iterate(self, world, root_player, rng, deadline):
        node = world.root
        path = []
        depth = 0
        value = None
        while True:
            if node.terminal is not None:
                value = node.terminal
                break
            if depth >= self.config.max_tree_depth or not node.edges:
                value = self._rollout(node, root_player, rng, deadline)
                break
            edge = self._select_edge(node, root_player)
            path.append(edge)
            if edge[1] is None:
                child = self._expand(node, edge[0], root_player, rng)
                edge[1] = child
                value = (child.terminal if child.terminal is not None
                         else self._rollout(child, root_player, rng, deadline))
                break
            node = edge[1]
            depth += 1
        for edge in path:
            edge[2] += 1
            edge[3] += value
        world.iterations += 1

    def _select_edge(self, node, root_player):
        cfg = self.config
        c = cfg.uct_c if cfg.c_puct is None else cfg.c_puct
        edges = node.edges
        total = sum(e[2] for e in edges) + 1
        # Progressive widening: restrict the selectable set to the top-prior
        # `k` edges until the node earns more visits (SOT-1864). Disabled by
        # default -> `considered` is every edge index, identical to before.
        considered = range(len(edges))
        if cfg.pw_enabled and len(edges) > 1:
            visits = total - 1
            k = max(1, math.ceil(cfg.pw_c * (visits + 1) ** cfg.pw_alpha))
            if k < len(edges):
                considered = sorted(
                    range(len(edges)),
                    key=lambda i: (node.priors[i] if i < len(node.priors)
                                   else 0.0),
                    reverse=True)[:k]
        sqrt_total = math.sqrt(total)
        best, best_key = None, None
        for i in considered:
            e = edges[i]
            q = (e[3] / e[2]) if e[2] else 0.5
            if node.actor != root_player:
                q = 1.0 - q
            prior = node.priors[i] if i < len(node.priors) else 0.0
            key = q + c * prior * sqrt_total / (1 + e[2])
            if best_key is None or key > best_key:
                best, best_key = e, key
        return best

    def _expand(self, node, action, root_player, rng):
        sid, obs = self.backend.step(node.sid, action)
        sid, obs = self._resolve_chance(sid, obs, rng)
        child = _Node(sid, obs, root_player)
        if child.terminal is None:
            cands, priors = self._node_candidates(child.obs, rng)
            child.edges = [[list(a), None, 0, 0.0] for a in cands]
            child.priors = priors
        return child

    def _resolve_chance(self, sid, obs, rng):
        """Coin selects are chance nodes: sample uniformly from the agent
        Rng and step past them (one sampled outcome per tree edge; rollouts
        resample on every traversal)."""
        while _obs_result(obs) == -1 and obs.select is not None \
                and getattr(obs.select, "context", None) == _CTX_COIN:
            n, lo, hi = _sel_bounds(obs.select)
            k = max(lo, min(1, hi))
            action = sorted(rng.sample(range(n), k)) if n else []
            prev = sid
            sid, obs = self.backend.step(sid, action)
            self.backend.release(prev)
        return sid, obs

    def _node_candidates(self, obs, rng) -> tuple:
        cfg = self.config
        sel = obs.select
        n, lo, hi = _sel_bounds(sel)
        if lo == hi and lo in (0, n):
            return ([list(range(n)) if lo else []], [1.0])
        scores = [self._tier_score(sel, opt, rng) for opt in sel.option]
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        if lo == hi == 1:
            picked = order[:cfg.max_child_actions]
            return ([[i] for i in picked],
                    _softmax([scores[i] for i in picked],
                             cfg.prior_temperature))
        k_pref = self._preferred_count(sel, lo, hi, obs)
        cands = [tuple(sorted(order[:k_pref]))]
        for k in (lo, hi):
            cands.append(tuple(sorted(order[:k])))
        attempts = 0
        while len(set(cands)) < cfg.max_child_actions and attempts < 20:
            attempts += 1
            k = rng.randint(lo, hi)
            cands.append(tuple(sorted(rng.sample(range(n), k))))
        uniq = list(dict.fromkeys(cands))[:cfg.max_child_actions]
        prior_scores = [sum(scores[i] for i in a) for a in uniq]
        return ([list(a) for a in uniq],
                _softmax(prior_scores, cfg.prior_temperature))

    # ---- rollout ------------------------------------------------------------

    def _rollout(self, node, root_player, rng, deadline) -> float:
        return self._rollout_sid(node.sid, node.obs, root_player, rng, deadline)

    def _rollout_sid(self, sid, obs, root_player, rng, deadline) -> float:
        """Rollout from a bare (sid, obs). Forks the engine state via
        search_step and releases only the forked transients — the passed `sid`
        is owned by the caller (a tree node's sid, or a shared-tree world root)
        and is never released here."""
        start_turn = getattr(getattr(obs, "current", None), "turn", 0) or 0
        turn_cap = start_turn + self.config.rollout_turns
        transients = []
        try:
            for _ in range(self.config.rollout_depth):
                if _obs_result(obs) != -1 or obs.select is None:
                    break
                turn_now = getattr(obs.current, "turn", 0) or 0
                if turn_now >= turn_cap:
                    break
                if self._clock() >= deadline:
                    break
                action = self._rollout_action(obs, rng)
                sid, obs = self.backend.step(sid, action)
                transients.append(sid)
            terminal = _terminal_value(obs, root_player)
            if terminal is not None:
                return terminal
            return self.evaluator.evaluate(obs, root_player)
        finally:
            for t in transients:
                try:
                    self.backend.release(t)
                except Exception:
                    pass

    def _rollout_action(self, obs, rng) -> list:
        sel = obs.select
        n, lo, hi = _sel_bounds(sel)
        if n == 0:
            return []
        context = getattr(sel, "context", -1)
        if context == _CTX_COIN:  # chance: uniform, resampled every rollout
            return sorted(rng.sample(range(n), max(lo, min(1, hi))))
        if self.config.rollout == "random":
            return sorted(rng.sample(range(n), rng.randint(lo, hi)))
        if self.config.rollout == "greedy":
            # Full-strength GreedyAgent for BOTH sides (deterministic; only
            # coin outcomes above keep rollouts stochastic). adapt_engine_obs
            # builds the View straight from the engine's dataclass
            # observation (SOT-1697 fast path). tactics_rollout swaps in the
            # take-tactics-adjusted scorer (SOT-1892) for both sides.
            try:
                return self._rollout_agent.choose(adapt_engine_obs(obs))
            except Exception:
                pass  # non-dataclass double etc.: use the tier policy below
        scores = [self._tier_score(sel, opt, rng, obs) for opt in sel.option]
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        k = self._preferred_count(sel, lo, hi, obs)
        return sorted(order[:k])

    def _tier_score(self, sel, opt, rng, obs=None) -> float:
        """Type-tier heuristic score + small random tiebreak jitter.

        ATTACK options additionally get a card-attribute damage estimate
        (weakness x2 / resistance -30 / KO + prize bonus, as in
        GreedyAgent._attack_score) so rollouts take lethal instead of
        picking attacks blindly.
        """
        t = getattr(opt, "type", -1)
        context = getattr(sel, "context", -1)
        if t == _OT_YES:
            base = 30.0 if context in _YES_CONTEXTS else -30.0
        elif t == _OT_NO:
            base = -30.0 if context in _YES_CONTEXTS else 30.0
        elif t == _OT_NUMBER:
            number = getattr(opt, "number", 0) or 0
            base = float(number if context in _COUNT_MAX_CONTEXTS else -number)
        elif t == 13 and obs is not None:  # ATTACK
            base = 20.0 + 0.01 * self._attack_estimate(obs, opt)
        elif t == 8:  # ATTACH: prefer the Active Pokémon (AreaType.ACTIVE=4)
            base = _TIER[8] + (10.0 if getattr(opt, "inPlayArea", None) == 4
                               else 0.0)
        else:
            base = _TIER.get(t, _TIER_DEFAULT)
        return base + rng.random()

    def _attack_estimate(self, obs, opt) -> float:
        cards = self.cards
        damage = float(cards.attack(getattr(opt, "attackId", None)).damage)
        current = obs.current
        actor = getattr(current, "yourIndex", 0)
        players = getattr(current, "players", None) or ()
        if len(players) < 2:
            return damage
        me, opp = players[actor], players[1 - actor]
        my_active = list(getattr(me, "active", None) or ())
        attacker_type = -1
        if my_active and my_active[0] is not None:
            attacker_type = cards.card(
                getattr(my_active[0], "id", None)).energy_type
        opp_active = list(getattr(opp, "active", None) or ())
        defender = opp_active[0] if opp_active else None
        if defender is not None:
            d = cards.card(getattr(defender, "id", None))
            if d.weakness is not None and d.weakness == attacker_type:
                damage *= 2
            elif d.resistance is not None and d.resistance == attacker_type:
                damage = max(0.0, damage - 30.0)
            hp = getattr(defender, "hp", 0) or 0
            if 0 < hp <= damage:
                damage += 300.0 + 150.0 * d.prize_value  # KO bonus
        return damage

    @staticmethod
    def _preferred_count(sel, lo, hi, obs=None) -> int:
        """竹式 per-context count (rule_policy table), with the acting
        side's deck feeding the draw guard — the SOT-1795 integration of
        take's explicit context discipline into rollouts/事前分岐."""
        context = getattr(sel, "context", -1)
        return preferred_count(context, lo, hi,
                               deck_count=_actor_deck_count(obs))

    # ---- aggregation ----------------------------------------------------------

    @staticmethod
    def _best_action(candidates, worlds, deviate_margin: float = 0.0) -> list:
        totals = [[0, 0.0] for _ in candidates]
        for world in worlds:
            for i, edge in enumerate(world.root.edges):
                totals[i][0] += edge[2]
                totals[i][1] += edge[3]
        best_i = 0
        best_key = None
        for i, (visits, value) in enumerate(totals):
            key = (visits, value, -i)  # ties: prefer the greedy-prior order
            if best_key is None or key > best_key:
                best_i, best_key = i, key
        if deviate_margin > 0.0 and best_i != 0 and totals[0][0]:
            challenger = totals[best_i][1] / totals[best_i][0]
            incumbent = totals[0][1] / totals[0][0]
            if challenger < incumbent + deviate_margin:
                best_i = 0  # not enough evidence to leave the greedy prior
        return candidates[best_i]

    # ---- SO-ISMCTS (single shared information-set tree, SOT-2403) ------------

    @staticmethod
    def _opt_key(opt) -> tuple:
        """Determinization-STABLE canonical identity of one engine option.

        Uses the option's semantic fields (type, the card involved, the board
        area/position it targets, the attack, etc.) and deliberately EXCLUDES
        `serial` (a per-instance id the engine assigns per determinization, so
        it differs for hidden cards between worlds). This is what lets the same
        real action map to the same shared-tree edge across determinizations.
        """
        g = lambda name: getattr(opt, name, None)
        return (g("type"), g("cardId"), g("area"), g("index"),
                g("inPlayArea"), g("inPlayIndex"), g("attackId"),
                g("number"), g("specialConditionType"), g("count"),
                g("toolIndex"), g("energyIndex"), g("playerIndex"))

    def _action_key(self, obs, action) -> tuple:
        """Canonical key for a candidate action (list of option indices) at a
        non-root node. Sorted by repr so a multi-select's key is order- and
        None/int-comparison-safe while staying hashable for the stats dict."""
        opts = obs.select.option
        return tuple(sorted((self._opt_key(opts[i]) for i in action), key=repr))

    def _plan_ismcts(self, view, candidates, priors, root_player, rng,
                     deadline, t0) -> list:
        """SO-ISMCTS decision: one shared information-set tree fed by the
        champion's `n_worlds` determinization pool. Anytime/degrade contract is
        identical to the determinized path (greedy prior on empty search)."""
        cfg = self.config
        root = _ISNode()
        root.priors = {i: (priors[i] if i < len(priors) else 0.0)
                       for i in range(len(candidates))}
        roots = []       # persistent determinized roots: [(sid, obs), ...]
        live_sids = []   # world-root sids, released once at decision end
        iterations = 0
        try:
            for _ in range(max(1, cfg.n_worlds)):
                if roots and self._clock() >= deadline:
                    break
                try:
                    fills = self._fills_fn(view.raw, self._own_deck, rng,
                                           self.cards)
                    sid, obs = self.backend.begin(view.raw, fills,
                                                  manual_coin=True)
                except Exception:
                    continue  # inconsistent fills etc.: skip this world
                live_sids.append(sid)
                if _terminal_value(obs, root_player) is None:
                    n_opts = len(getattr(obs.select, "option", None) or ())
                    if any(i >= n_opts for a in candidates for i in a):
                        continue  # determinized root select mismatch: skip
                roots.append((sid, obs))
            if not roots:
                self.degraded_count += 1
                self.last_stats = {"iterations": 0, "worlds": 0,
                                   "degraded": True, "ismcts": True}
                return list(candidates[0])
            while self._clock() < deadline:
                if cfg.max_iterations is not None \
                        and iterations >= cfg.max_iterations:
                    break
                sid, obs = roots[iterations % len(roots)]
                self._ismcts_iterate(root, candidates, sid, obs,
                                     root_player, rng, deadline)
                iterations += 1
        finally:
            for s in live_sids:
                try:
                    self.backend.release(s)
                except Exception:
                    pass
            try:
                self.backend.end()
            except Exception:
                pass
        if not root.stats:
            self.degraded_count += 1
            self.last_stats = {"iterations": iterations, "worlds": len(roots),
                               "degraded": True, "ismcts": True}
            return list(candidates[0])
        best = self._ismcts_best_action(root, candidates, cfg.deviate_margin)
        self.last_stats = {"iterations": iterations, "worlds": len(roots),
                           "elapsed_s": self._clock() - t0, "ismcts": True}
        if cfg.record_root:
            self.last_root = self._record_root_ismcts(root, candidates)
        return list(best)

    def _ismcts_iterate(self, root, root_candidates, root_sid, root_obs,
                        root_player, rng, deadline) -> None:
        """One SO-ISMCTS descent through the shared tree in a single sampled
        world. Forks the world root via search_step; releases only the forks
        (the world root sid is owned by `_plan_ismcts`)."""
        cfg = self.config
        node = root
        sid, obs = root_sid, root_obs
        depth = 0
        is_root = True
        path = []      # [(node, chosen_key, legal_keys), ...]
        forks = []     # forked sids to release at the end of this descent
        value = None
        try:
            while True:
                term = _terminal_value(obs, root_player)
                if term is not None:
                    value = term
                    break
                if getattr(obs, "select", None) is None:
                    value = self.evaluator.evaluate(obs, root_player)
                    break
                if depth >= cfg.max_tree_depth:
                    value = self._rollout_sid(sid, obs, root_player, rng,
                                              deadline)
                    break
                if is_root:
                    cand_actions = root_candidates
                    keys = list(range(len(cand_actions)))
                    node_priors = [node.priors.get(i, 0.0) for i in keys]
                else:
                    cand_actions, cand_priors = self._node_candidates(obs, rng)
                    keys = [self._action_key(obs, a) for a in cand_actions]
                    node_priors = list(cand_priors)
                    for k, p in zip(keys, node_priors):
                        if k not in node.priors:
                            node.priors[k] = p
                actor = _obs_actor(obs)
                ci = self._ismcts_select(node, keys, node_priors, actor,
                                         root_player)
                chosen_key = keys[ci]
                path.append((node, chosen_key, keys))
                sid, obs = self.backend.step(sid, cand_actions[ci])
                sid, obs = self._resolve_chance(sid, obs, rng)
                forks.append(sid)
                child = node.children.get(chosen_key)
                newly = child is None
                if newly:
                    child = _ISNode()
                    node.children[chosen_key] = child
                node = child
                is_root = False
                depth += 1
                if newly:
                    term = _terminal_value(obs, root_player)
                    value = (term if term is not None
                             else self._rollout_sid(sid, obs, root_player,
                                                    rng, deadline))
                    break
            # Backpropagation: bump availability for EVERY legal key on the
            # path (the ISMCTS correction), visits/value only for the chosen.
            for nd, chosen_key, legal_keys in path:
                for k in legal_keys:
                    st = nd.stats.get(k)
                    if st is None:
                        st = [0, 0.0, 0]
                        nd.stats[k] = st
                    st[2] += 1
                st = nd.stats[chosen_key]
                st[0] += 1
                st[1] += value
        finally:
            for s in forks:
                try:
                    self.backend.release(s)
                except Exception:
                    pass

    def _ismcts_select(self, node, keys, priors, actor, root_player) -> int:
        """Pick a legal action at a shared node. Unexpanded legal actions
        (visits==0) are expanded first (highest prior); otherwise an
        availability-corrected PUCT over the legal set — the exploration term
        scales with sqrt(availability) instead of the champion's sqrt(total
        sibling visits), so an action explored less BECAUSE it is rarely legal
        is not mistaken for one that is genuinely under-visited."""
        c = self.config.uct_c if self.config.c_puct is None \
            else self.config.c_puct
        untried = [i for i, k in enumerate(keys)
                   if node.stats.get(k, (0,))[0] == 0]
        if untried:
            best_i = untried[0]
            best_p = priors[best_i] if best_i < len(priors) else 0.0
            for i in untried[1:]:
                p = priors[i] if i < len(priors) else 0.0
                if p > best_p:
                    best_i, best_p = i, p
            return best_i
        best_i, best_key = 0, None
        for i, k in enumerate(keys):
            visits, value_sum, avail = node.stats[k]
            q = value_sum / visits
            if actor != root_player:
                q = 1.0 - q
            prior = priors[i] if i < len(priors) else 0.0
            score = q + c * prior * math.sqrt(max(avail, 1)) / (1 + visits)
            if best_key is None or score > best_key:
                best_i, best_key = i, score
        return best_i

    @staticmethod
    def _ismcts_best_action(root, candidates, deviate_margin: float = 0.0):
        """Root action from the SINGLE shared statistic (most visits), with the
        same greedy-prior deviate_margin guard as the determinized path."""
        totals = []
        for i in range(len(candidates)):
            st = root.stats.get(i, [0, 0.0, 0])
            totals.append((st[0], st[1]))
        best_i, best_key = 0, None
        for i, (visits, value) in enumerate(totals):
            key = (visits, value, -i)
            if best_key is None or key > best_key:
                best_i, best_key = i, key
        if deviate_margin > 0.0 and best_i != 0 and totals[0][0]:
            challenger = totals[best_i][1] / totals[best_i][0] \
                if totals[best_i][0] else 0.0
            incumbent = totals[0][1] / totals[0][0]
            if challenger < incumbent + deviate_margin:
                best_i = 0
        return candidates[best_i]

    @staticmethod
    def _record_root_ismcts(root, candidates):
        """Per-option aggregate root visits (policy-net training target), from
        the shared root's single statistic. Same contract as `_record_root`."""
        if not candidates or not all(len(a) == 1 for a in candidates):
            return None
        totals = [root.stats.get(i, [0, 0.0, 0])[0]
                  for i in range(len(candidates))]
        if sum(totals) <= 0 or len(candidates) < 2:
            return None
        return {"opt_visits": {candidates[i][0]: totals[i]
                               for i in range(len(candidates))}}
