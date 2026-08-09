"""Leaf evaluator (SOT-1795, from ptcg-agent-matsu SOT-1672) — layer [4].

`Evaluator.evaluate(obs, root_player)` maps a battle observation to an
estimated win probability in [0, 1] for `root_player`. The planner
(agents/planner.py) calls it on non-terminal rollout leaves.

Observations are duck-typed: any object shaped like `cg.api.Observation`
(the engine's search states) works, as do test doubles built from
SimpleNamespace. Every feature derives from state/card ATTRIBUTES visible in
the observation (prizes, HP, energy counts, hand/deck sizes) — per-card
weight tables keyed by card ID/name are forbidden.

Learned value functions (matsu's SOT-1674/1679 LearnedEvaluator) are
deliberately NOT ported: SOT-1795 ships no learned components (the matsu
value-net candidate never beat the heuristic champion; screen-gated followers
can add one later). The `deck_low` gradient below is fable's standing
self-deck-out guard (SOT-1697 loss analysis: deck-out dominated matsu's
losses — 53% vs 竹, 91% vs 梅).
"""
import math

# Feature weights (externally overridable via eval_weights). Scores are
# per-side; the value is a logistic squash of (score_me - score_opp).
DEFAULT_WEIGHTS = {
    "prize_taken": 2.0,   # per prize card this side has taken (dominant term)
    "pokemon": 0.3,       # per Pokémon this side has in play
    "energy": 0.2,        # per Energy attached on this side
    "hp": 0.004,          # per HP point this side has in play
    "hand": 0.06,         # per card in hand
    "deck_empty": -3.0,   # this side loses at its next turn start (deck-out)
    # Deck-preservation gradient (SOT-1697): `deck_low` (<=0) applies a smooth
    # penalty for each card the own deck sits below `deck_low_at`, steering
    # the search away from self-deck-out lines *before* the terminal cliff.
    # 0.0/0 disables. fable's submission config turns it ON from v1
    # (main.py FABLE_CONFIG) with matsu's shipped preservation values.
    "deck_low": 0.0,      # penalty per deck card below the threshold (<=0)
    "deck_low_at": 0,     # threshold deck size; 0 disables the gradient
    # Apply preservation only while this many prizes remain. Near a win,
    # drawing for the finisher remains correctly valued.
    "deck_low_prize_gate": 0,
    # Board-wipe countermeasure (SOT-1863). fable's biggest local loss cluster
    # is board wipe (盤面全滅: no Pokémon left in the Active Spot — 93.8% of
    # tagged losses, SOT-1835). Board wipe happens when the Active is KO'd and
    # there is NO bench Pokémon to promote, so the direct lever is to value a
    # populated bench as insurance. Both terms are opt-in (0 disables) and
    # SATURATING — they front-load value on the first bench Pokémon (0->1
    # bench prevents a wipe; 4->5 barely matters), unlike the uncapped
    # `pokemon` term. The champion (main.py FABLE_CONFIG) leaves them 0.
    "bench_dev": 0.0,     # bonus (>=0) per bench Pokémon, capped at bench_dev_cap
    "bench_dev_cap": 0,   # bench Pokémon counted for bench_dev; 0 disables
    # Evolution-readiness: reward evolved Pokémon in play (a non-empty
    # preEvolution stack). An evolved line is a tougher, higher-HP body that
    # resists the KO chain that ends in a wipe. Attribute-only (no card master).
    "evo_ready": 0.0,     # bonus (>=0) per evolved Pokémon in play
    "scale": 0.6,         # logistic scale on the score difference
}

PRIZE_START = 6  # PRIZE_SIZE (ptcgProgram 22/Core.h:14)


class Evaluator:
    """Value interface: estimated win probability for `root_player`."""

    def evaluate(self, obs, root_player: int) -> float:
        raise NotImplementedError


class HeuristicEvaluator(Evaluator):
    """Card-attribute heuristic value; terminal results are exact."""

    def __init__(self, weights: dict | None = None):
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def evaluate(self, obs, root_player: int) -> float:
        current = getattr(obs, "current", None)
        if current is None:
            return 0.5
        result = getattr(current, "result", -1)
        if result is not None and result != -1:
            if result == root_player:
                return 1.0
            if result == 1 - root_player:
                return 0.0
            return 0.5  # draw (result == 2) or unknown future value
        players = getattr(current, "players", None) or ()
        if len(players) < 2:
            return 0.5
        diff = (self._side_score(players[root_player])
                - self._side_score(players[1 - root_player]))
        return 1.0 / (1.0 + math.exp(-self.weights["scale"] * diff))

    def _side_score(self, p) -> float:
        w = self.weights
        prize = getattr(p, "prize", None) or ()
        score = w["prize_taken"] * max(0, PRIZE_START - len(prize))
        hp_total = 0
        pokemon = 0
        energy = 0
        evolved = 0
        bench = list(getattr(p, "bench", None) or ())
        in_play = list(getattr(p, "active", None) or ())
        in_play += bench
        for pk in in_play:
            if pk is None:  # facedown Pokémon: presence known, stats hidden
                pokemon += 1
                continue
            pokemon += 1
            hp_total += getattr(pk, "hp", 0) or 0
            energy += len(getattr(pk, "energies", None) or ())
            if getattr(pk, "preEvolution", None):  # non-empty stack => evolved
                evolved += 1
        score += w["pokemon"] * pokemon
        score += w["energy"] * energy
        score += w["hp"] * hp_total
        score += w["hand"] * (getattr(p, "handCount", 0) or 0)
        # Board-wipe insurance (SOT-1863): saturating bench-development and
        # evolution-readiness bonuses (both default 0 => champion unchanged).
        cap = w.get("bench_dev_cap", 0) or 0
        if cap:
            score += w.get("bench_dev", 0.0) * min(len(bench), cap)
        if w.get("evo_ready", 0.0):
            score += w.get("evo_ready", 0.0) * evolved
        deck = getattr(p, "deckCount", 0) or 0
        if deck == 0:
            score += w["deck_empty"]
        else:
            thr = w.get("deck_low_at", 0) or 0
            if thr and deck < thr:
                gate = w.get("deck_low_prize_gate", 0) or 0
                if not gate or len(prize) >= gate:
                    score += w.get("deck_low", 0.0) * (thr - deck)
        return score


# SearchScorer-style leaf (SOT-2559, external-knowledge escalation rung 6).
#
# PORTABILITY DETERMINATION (recorded, acceptance criterion #1): the
# competition's home-grown top solution is the live-leaderboard agent
# "SearchScorer" (rating 660.5μ; the ladder is TrueSkill-style, baseline 600 —
# confirmed on the PTCG AI Battle competition overview). "SearchScorer" is a
# submission NAME, not a documented algorithm: the competition ships no public
# write-up of its internals. Its name plus the only public sample agents (a
# rule-based sample and a hand-heuristic notebook) indicate a SEARCH + static
# state-SCORER bot, NOT a learned/GPU model. Therefore the advantage is
# **portable as logic** (an attribute-only state scorer inside a search) with
# **no non-portable GPU weights** to import — but the verbatim scorer is NOT
# available, so we port the STYLE (a richer attribute-only positional leaf)
# under this repo's offline/deterministic exec constraints, and judge it on the
# SOT-2557 leak-free CV. If the ported leaf beats the public reference, suspect
# over-fit (SOT-2402 net-lesson: the 660.5μ edge is SearchScorer + deck jointly,
# not the deck alone — so we move the LEAF, not the deck).
#
# The scorer keeps the champion's exact base side-score (so terminal handling
# and the SOT-1697 deck-preservation gradient are inherited verbatim) and ADDS a
# small set of attribute-only positional terms, all opt-in (each weight 0 =>
# that term contributes nothing, so with every ss_* weight 0 the value is
# byte-identical to HeuristicEvaluator). No per-card weight tables (forbidden).
SS_DEFAULT_WEIGHTS = {
    **DEFAULT_WEIGHTS,
    # Attacker readiness: energy attached to the ACTIVE Pokémon is offensive
    # pressure (a threat that can KO), distinct from the flat `energy` term that
    # counts bench energy equally. A passive 0-energy Active is not a threat.
    "ss_active_energy": 0.25,   # bonus per Energy on the Active (>=0)
    # Board resilience (wipe insurance): a saturating bonus for having a bench
    # at all — 0->1 bench prevents a board wipe, 3->4 barely matters (front
    # loaded, unlike the uncapped `pokemon` term). Attribute-only.
    "ss_bench_presence": 0.4,   # bonus per bench Pokémon up to the cap (>=0)
    "ss_bench_cap": 2,          # bench Pokémon counted; 0 disables
    # Prize-race urgency: prizes are the win condition, so leaf value should
    # sharpen near lethal. `prize_taken` is linear; this adds a convex term in
    # taken=(6-remaining) so being 1 prize from the win is valued more sharply
    # than being 1 prize in. Applied per-side => (taken_me^2 - taken_opp^2)
    # correctly rewards LEADING the prize race, not just taking prizes.
    "ss_prize_pressure": 0.15,  # convex prize-race bonus (>=0); 0 disables
}


class SearchScorerEvaluator(HeuristicEvaluator):
    """SearchScorer-style static leaf (SOT-2559): the champion heuristic plus
    attribute-only positional terms (attacker readiness, board resilience,
    prize-race urgency). Opt-in; every ss_* weight 0 => byte-identical to the
    champion ``HeuristicEvaluator``. Overridable via ``eval_weights``."""

    def __init__(self, weights: dict | None = None):
        self.weights = dict(SS_DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def _side_score(self, p) -> float:
        score = super()._side_score(p)   # champion base (terminal + deck-guard)
        w = self.weights
        active = list(getattr(p, "active", None) or ())
        bench = list(getattr(p, "bench", None) or ())
        ae = w.get("ss_active_energy", 0.0)
        if ae:
            for pk in active:
                if pk is not None:
                    score += ae * len(getattr(pk, "energies", None) or ())
        cap = w.get("ss_bench_cap", 0) or 0
        if cap:
            score += w.get("ss_bench_presence", 0.0) * min(len(bench), cap)
        pp = w.get("ss_prize_pressure", 0.0)
        if pp:
            prize = getattr(p, "prize", None) or ()
            taken = max(0, PRIZE_START - len(prize))
            score += pp * (taken * taken)
        return score


def make_evaluator(spec, card_index=None) -> Evaluator:
    """Resolve an evaluator spec: an Evaluator instance passes through;
    "heuristic"/None builds the default heuristic.

    Learned value nets (SOT-1837) are opt-in and load lazily so the champion
    path (main.py) never imports the value-net modules:
      - ``{"learned": "<weights.json>"}`` (or ``{"type": "learned",
        "weights": "<path>"}``) loads a ``LearnedEvaluator`` from exported JSON.
    SearchScorer-style leaf (SOT-2559) is opt-in via a string or dict spec:
      - ``"searchscorer"`` builds the default SearchScorer leaf;
      - ``{"searchscorer": {<eval_weights>}}`` overrides its feature weights.
    Unknown specs raise."""
    if isinstance(spec, Evaluator):
        return spec
    if spec in (None, "heuristic"):
        return HeuristicEvaluator()
    if spec == "searchscorer":
        return SearchScorerEvaluator()
    if isinstance(spec, dict):
        path = spec.get("learned") or (
            spec.get("weights") if spec.get("type") == "learned" else None)
        if path:
            from .learned_value import LearnedEvaluator
            return LearnedEvaluator.from_path(path)
        if "searchscorer" in spec:
            sw = spec.get("searchscorer")
            return SearchScorerEvaluator(weights=sw if isinstance(sw, dict) else None)
    raise ValueError(f"unknown evaluator spec: {spec!r}")
