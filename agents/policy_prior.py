"""Hand-crafted PUCT policy prior for the determinized-MCTS root (SOT-2576).

Cycle-3 forward (win-rate) lever. Both public reference repos (``wmh/ptcg-abc``,
``TomBombadyl/kaggle_pokemon``) and the ISMCTS/PIMC literature agree that in this
budget band (0.1-0.8 s/move) **evaluation quality + a hand prior** move rating
more than deeper search. The champion's FABLE_CONFIG runs ``max_tree_depth=1``,
so search is effectively a root-level PUCT bandit that allocates its rollouts
across the root candidates by their prior ``P(a)`` — the single point where a
policy prior can front-load the tree onto the good moves at low budget.

This module encodes *cheap*, learning-free TCG domain rules as a per-option
feature score. The planner turns those into a softmax ``P_hand(a)`` and BLENDS
it into the existing greedy softmax prior, then feeds the blend to the unchanged
PUCT selection ``argmax Q + c_puct·P·sqrt(N)/(1+n)`` (agents/planner.py
``_select_edge``). It is applied ONLY at the root single-select decision (where
the budget is allocated); count-selects and in-tree node priors are unchanged.

Champion default OFF (``PlannerConfig.policy_prior=False`` => ``_root_candidates``
byte-identical), so ``main.py``/``FABLE_CONFIG`` never set it.

The four encoded rules (issue SOT-2576):
  1. finish a Knock-Out — prefer a KO-taking attack;
  2. board development first — prefer draw/search/development before committing;
  3. build the intended attacker — prefer energy onto a non-doomed Pokémon;
  4. suppress over-commit — penalise energy onto a near-KO Active.

The feature weights are FROZEN module constants, deliberately NOT config-tunable:
the pre-registered leak-free-CV gate forbids weight-sweeping against the holdout
(the exact over-fit the CV exists to prevent), so there is no code path to tune
them.
"""

# --- OptionType ints (cg/api.py; mirror agents/greedy_agent.py) ---
_OT_ENERGY = 6
_OT_PLAY = 7
_OT_ATTACH = 8
_OT_ATTACK = 13

# --- AreaType ints (cg/api.py) ---
_AREA_ACTIVE = 4

# --- CardType ints (cg/api.py) ---
_CT_ITEM = 1
_CT_SUPPORTER = 3

# --- Pre-registered feature weights (SOT-2576), FROZEN (see module docstring).
W_LETHAL = 6.0            # rule 1: a KO-taking attack (finish the knock-out)
W_DEVELOP = 3.0           # rule 2: draw / search / development before committing
W_ATTACH_ATTACKER = 2.0  # rule 3: energy onto the intended (non-doomed) attacker
W_OVERCOMMIT = 4.0        # rule 4: penalty for energy onto a near-KO Active
_NEUTRAL = 0.0


def policy_prior_feature_scores(view, cards, near_ko_frac: float) -> list:
    """Per-option hand-prior feature scores aligned to ``view.select.options``.

    A higher score => the rule set prefers that option. Scores are combined by a
    softmax in the planner; the absolute scale only matters relative to the other
    options in the same selection. Unknown/neutral options score ``0.0``.
    """
    active_near_ko = _active_near_ko(view, near_ko_frac)
    return [_option_feature(view, cards, opt, active_near_ko)
            for opt in view.select.options]


def _option_feature(view, cards, opt, active_near_ko: bool) -> float:
    t = opt.type
    raw = opt.raw
    if t == _OT_ATTACK:
        # Rule 1: reward finishing a KO; other attacks stay neutral (attacking
        # ends the turn, so it should not out-rank development on the prior).
        return W_LETHAL if _is_ko_attack(view, cards, raw) else _NEUTRAL
    if t in (_OT_ATTACH, _OT_ENERGY):
        # Rule 4 vs rule 3: energy onto a near-KO Active is over-commit (penalise);
        # onto anything else it is building the intended attacker (reward).
        if raw.get("inPlayArea") == _AREA_ACTIVE and active_near_ko:
            return -W_OVERCOMMIT
        return W_ATTACH_ATTACKER
    if t == _OT_PLAY:
        # Rule 2: draw / search / development (supporter/item) before committing.
        return W_DEVELOP if _is_develop_play(view, cards, raw) else _NEUTRAL
    return _NEUTRAL


def _is_ko_attack(view, cards, raw) -> bool:
    """True when the attack's base damage is enough to KO the opponent's Active.

    Base damage only (no weakness/resistance): cheap and directionally correct
    for a prior. No opposing Active / missing attack => not a KO."""
    active = view.opp.active or ()
    defender = active[0] if active else None
    if defender is None:
        return False
    attack = cards.attack(raw.get("attackId"))
    hp = getattr(defender, "hp", 0) or 0
    return hp > 0 and attack.damage >= hp


def _active_near_ko(view, frac: float) -> bool:
    """True when the root player's Active is near-KO (current HP fraction at or
    below ``frac``). No Active or missing/zero max HP => not near-KO (no data =>
    no over-commit signal), never raising."""
    active = view.me.active or ()
    pokemon = active[0] if active else None
    if pokemon is None:
        return False
    max_hp = getattr(pokemon, "max_hp", 0) or 0
    if max_hp <= 0:
        return False
    hp = getattr(pokemon, "hp", 0) or 0
    return (hp / max_hp) <= frac


def _is_develop_play(view, cards, raw) -> bool:
    """True when a PLAY option draws/searches or develops the board (a supporter
    or item). Resolved from the played hand card; unresolvable => False."""
    hand = view.me.hand_card_ids or []
    index = raw.get("index")
    if index is None or not (0 <= index < len(hand)):
        return False
    card = cards.card(hand[index])
    return bool(card.pure_draw) or card.card_type in (_CT_ITEM, _CT_SUPPORTER)
