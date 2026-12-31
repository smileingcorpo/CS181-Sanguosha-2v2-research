"""Posterior determinization plus full-width, depth-limited team minimax.

The root accepts only an observation. Inside each sampled world all players are
modelled as knowing that world. This is a determinization approximation, not an
information-set equilibrium solver or MCTS. Depth counts engine decision edges,
including responses/discards; automatic engine transitions consume no depth.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random
import time
from typing import Any

from sgs2v2.inference.belief_sampling import map_hidden_hands, sample_hidden_hands
from sgs2v2.engine import CARD_COUNTS, DODGE, DYING_ALLY, DYING_SELF, Game, card_kind, card_kind_counts
from sgs2v2.agents.probability.agent import HeuristicAgent, visible_unseen_counts
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat

HAND_WEIGHTS = {"kill": .6, "dodge": .8, "peach": 1., "draw2": 1.2,
                "dismantle": .7, "steal": .9, "weapon": .4,
                "offensive_horse": .4, "defensive_horse": .4,
                "duel": .8, "savage_assault": 1., "archery_attack": 1.,
                "god_salvation": .8, "amazing_grace": .7,
                "indulgence": .9, "supply_shortage": .9, "lightning": .35}
GEAR_WEIGHTS = {"weapon": .8, "offensive_horse": .6, "defensive_horse": .6}
DEFAULT_EVALUATORS = ("hp_only", "material", "tactical")
DEFAULT_EVALUATORS = ("hp_only", "material", "tactical", "tactical_judgment", "material_judgment")
COUNT_EVALUATORS = {f"{name}_count": name for name in DEFAULT_EVALUATORS if name != "hp_only"}
TYPE_EVALUATORS = {f"{name}_type": name for name in DEFAULT_EVALUATORS if name != "hp_only"}
EVALUATORS = (*DEFAULT_EVALUATORS, *COUNT_EVALUATORS, *TYPE_EVALUATORS)
JUDGMENT_WEIGHTS = {"indulgence": 2.0, "supply_shortage": 1.65,
                    "lightning_hit": 4.5, "lightning_transfer_discount": .5}
JUDGMENT_PENALTIES = {"indulgence": 1.6, "supply_shortage": 1.4, "lightning": 0.45}
LEAF_CONFIG = {"alive": 6., "hp": 1.5, "hand": HAND_WEIGHTS,
               "equipment": GEAR_WEIGHTS, "scale": 8., "nonterminal_bound": .95,
               "tactical": {"low_hp_dodge": .8, "critical_peach": 1.2, "reachable_kill_target": .3},
               "tactical_judgment": JUDGMENT_WEIGHTS,
               "hand_resource": {"legacy": "weighted distinct kinds", "_count": "weighted card counts"}}


def _judgment_utility(game: Game, team: int) -> float:
    """One-pass approximation from the sampled pile's composition, not its order."""
    players = [p for p in game.players if p["alive"]]
    if not any(p.get("judgment_area") for p in players):
        return 0.
    pool = game.deck or game.discard_pile
    if not pool:  # The engine postpones judgment if there is nothing to reveal.
        return 0.
    size = len(pool)
    fail_indulgence = sum(c.suit != "heart" for c in pool) / size
    fail_supply = sum(c.suit != "club" for c in pool) / size
    lightning_hit = sum(c.suit == "spade" and 2 <= c.rank <= 9 for c in pool) / size
    weight = JUDGMENT_WEIGHTS
    utility = 0.
    for i, holder in enumerate(players):
        sign = -1. if holder["team"] == team else 1.
        for card in holder.get("judgment_area", ()):
            kind = card_kind(card)
            if kind == "indulgence":
                utility += sign * fail_indulgence * weight[kind]
            elif kind == "supply_shortage":
                utility += sign * fail_supply * weight[kind]
            elif kind == "lightning":
                reach = 1.
                for target in players[i:] + players[:i]:
                    side = -1. if target["team"] == team else 1.
                    utility += side * reach * lightning_hit * weight["lightning_hit"]
                    reach *= (1. - lightning_hit) * weight["lightning_transfer_discount"]
    return utility


def evaluate_state(game: Game, team: int, evaluator: str = "material") -> float:
    """Fixed positional utility in (-.95,.95); terminal wins/losses are +/-1."""
    if evaluator not in EVALUATORS:
        raise ValueError("Unknown evaluator")
    if game.terminal:
        return 0. if game.winner is None else 1. if game.winner == team else -1.
    by_count = evaluator not in TYPE_EVALUATORS or evaluator == "hp_only"
    evaluator = COUNT_EVALUATORS.get(evaluator, TYPE_EVALUATORS.get(evaluator, evaluator))
    total = 0.
    for p in game.players:
        if not p["alive"]:
            continue
        material = 6. + 1.5 * p["hp"]
        if evaluator != "hp_only":
            hand = card_kind_counts(p["hand"])
            if by_count:
                material += sum(HAND_WEIGHTS[c] * n for c, n in hand.items())
            else:
                material += sum(HAND_WEIGHTS[c] for c in hand)
            material += sum(GEAR_WEIGHTS[slot] for slot, card in p["equipment"].items() if card)
        if evaluator == "material_judgment":
            for jcard in p.get("judgment_area", ()):
                jkind = card_kind(jcard)
                penalty = JUDGMENT_PENALTIES.get(jkind, 0.0)
                if jkind == "lightning" and p["hp"] <= 3:
                    penalty += 0.35
                material -= penalty
        if evaluator in ("tactical", "tactical_judgment"):
            material += .8 * (p["hp"] <= 2 and hand["dodge"] > 0)
            material += 1.2 * (p["hp"] <= 1 and hand["peach"] > 0)
            if hand["kill"]:
                material += .3 * sum(enemy["alive"] and enemy["team"] != p["team"]
                    and game.distance(p["seat"], enemy["seat"]) <= game.attack_range(p["seat"])
                    for enemy in game.players)
        total += material if p["team"] == team else -material
    if evaluator == "tactical_judgment":
        total += _judgment_utility(game, team)
    return .95 * math.tanh(total / 8.)


def complete_observation(obs: dict, sampled_hands: dict[int, dict[str, int]], seed: int) -> Game:
    """Reconstruct a simulator from legal information, never clone the real game."""
    physical_world = None
    if obs.get("ruleset") == "v0.3":
        from sgs2v2.physical import sample_physical_world
        physical_world = sample_physical_world(obs, sampled_hands, seed)
    sim = Game.__new__(Game, ruleset=obs.get("ruleset", "v0.1"))
    sim.ruleset = obs.get("ruleset", "v0.1")
    sim.card_counts = dict(obs.get("card_counts", CARD_COUNTS))
    sim.seed = seed
    sim.rng = random.Random(seed ^ 0xA17E)
    sim.policy_rng = random.Random(seed ^ 0x5A17)
    viewer = obs["viewer"]
    sim.players = []
    remaining = Counter(visible_unseen_counts(obs))
    for public in obs["players"]:
        p = {k: deepcopy(public[k]) for k in ("seat", "team", "hp", "alive", "equipment")}
        if physical_world is not None:
            p["hand"] = physical_world["hands"][p["seat"]]
            p["equipment"] = physical_world["equipment"][p["seat"]]
            p["judgment_area"] = physical_world["judgment_areas"].get(p["seat"], [])
        elif p["seat"] == viewer:
            p["hand"] = list(public["hand"])
        else:
            allocation = sampled_hands.get(p["seat"], {})
            p["hand"] = [c for c, count in allocation.items() for _ in range(count)]
            remaining.subtract(allocation)
        if len(p["hand"]) != public["hand_count"]:
            raise ValueError("Sampled hand size mismatch")
        sim.players.append(p)
    if physical_world is not None:
        sim.deck = physical_world["deck"]
        sim.discard_pile = physical_world["discard_pile"]
        sim.resolving = physical_world["resolving"]
        sim.public_pool = physical_world["public_pool"]
        sim.physical_inventory = physical_world["inventory"]
        sim._turn_context = deepcopy(obs.get("turn_context"))
        sim.skip_draw = bool(obs.get("skip_draw", False))
        sim.skip_play = bool(obs.get("skip_play", False))
    else:
        if any(n < 0 for n in remaining.values()):
            raise ValueError("Sampled hands exceed unseen pool")
        sim.deck = [c for c, count in remaining.items() for _ in range(count)]
        random.Random(seed ^ 0x51A7).shuffle(sim.deck)
    if len(sim.deck) != obs["deck_count"]:
        raise ValueError("Sampled deck size mismatch")
    if physical_world is None:
        sim.discard_pile = list(obs["discard_pile"])
        sim.resolving = list(obs.get("resolving", ["kill"] if obs["phase"] in (DODGE, DYING_SELF, DYING_ALLY) else []))
    if sim.ruleset in ("v0.2", "v0.3") and physical_world is None:
        sim.effect = deepcopy(obs.get("effect"))
        sim.public_pool = list(obs.get("public_pool", ()))
    elif sim.ruleset == "v0.3":
        sim.effect = deepcopy(obs.get("effect"))
    sim.log = []  # History has already conditioned the samples; no leaf/order function uses it.
    sim.record_log = True
    sim.turn_count = obs["turn_count"]
    sim.current = obs["current_player"]
    sim.phase = obs["phase"]
    sim.active_uses = obs["active_uses"]
    sim.kills_used = obs["kills_used"]
    sim.pending = deepcopy(obs["pending"])
    if sim.pending is not None:
        sim._kill_attacker = sim.pending["attacker"]
    sim.terminal = obs["terminal"]
    sim.winner = obs["winner"]
    if sim.card_conservation() != Counter(sim.card_counts):
        raise ValueError("Sampled world violates card conservation")
    if sim.legal_actions() != obs["legal_actions"]:
        raise ValueError("Sampled world changes the root's legal actions")
    return sim


@dataclass
class SearchStats:
    nodes: int = 0
    edges: int = 0
    leaves: int = 0
    terminals: int = 0
    cutoffs: int = 0
    max_depth_reached: int = 0
    root_actions: int = 0
    worlds: int = 0
    elapsed_seconds: float = 0.
    cpu_seconds: float = 0.


MOVE_ORDER = {
    "play_rescue_peach": 0, "play_dodge": 1, "play_response_kill": 2,
    "use_draw2": 3, "use_peach": 4, "use_steal": 5, "use_dismantle": 6,
    "use_savage_assault": 7, "use_archery_attack": 8, "use_kill": 9,
    "use_duel": 10, "use_indulgence": 11, "use_supply_shortage": 12,
    "equip": 13, "use_god_salvation": 14, "use_amazing_grace": 15,
    "use_lightning": 16, "choose_grace": 17, "discard": 18,
    "end_play": 19, "pass": 20,
}


def _order_actions(actions: list[Any]) -> list[Any]:
    if len(actions) <= 2 or not isinstance(actions[0], dict):
        return actions
    return sorted(actions, key=lambda a: MOVE_ORDER.get(a.get("type"), 18))


class BeliefSearchAgent:
    def __init__(self, depth: int = 2, samples: int = 8, seed: int = 1,
                 evaluator: str = "material"):
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("samples must be a positive integer")
        if evaluator not in EVALUATORS:
            raise ValueError("Unknown evaluator")
        self.evaluator = evaluator
        self.depth, self.samples, self.seed = depth, samples, seed
        self.decisions = 0
        self.last_stats = SearchStats()
        self.last_scores: list[dict[str, Any]] = []

    def _minimax(self, sim: Game, remaining: int, team: int,
                 alpha: float, beta: float, stats: SearchStats) -> float:
        stats.nodes += 1
        stats.max_depth_reached = max(stats.max_depth_reached, self.depth - remaining)
        if sim.terminal or remaining == 0:
            stats.leaves += 1
            stats.terminals += int(sim.terminal)
            return evaluate_state(sim, team, self.evaluator)
        maximizing = sim.players[sim.current]["team"] == team
        value = -math.inf if maximizing else math.inf
        actions = _order_actions(sim.legal_actions())
        if not actions:
            raise RuntimeError("Nonterminal search state has no legal action")
        is_game = isinstance(sim, Game)
        # Full width. Alpha-beta only skips branches unable to affect this value.
        for action in actions:
            child = sim.clone(include_log=False) if is_game else sim.clone()
            if is_game:
                child.step(action, return_obs=False)
            else:
                child.step(action)
            child.log.clear()
            stats.edges += 1
            score = self._minimax(child, remaining - 1, team, alpha, beta, stats)
            if maximizing:
                value = max(value, score)
                alpha = max(alpha, value)
            else:
                value = min(value, score)
                beta = min(beta, value)
            if alpha >= beta:
                stats.cutoffs += 1
                break
        return value

    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["current_player"] != obs["viewer"] or obs["terminal"]:
            raise ValueError("Need the current player's nonterminal observation")
        actions = obs["legal_actions"]
        if not actions:
            raise ValueError("No legal actions")
        tick, cpu_tick = time.perf_counter(), time.process_time()
        stats = SearchStats(root_actions=len(actions))
        self.last_stats = stats
        self.last_scores = []
        world_seed = self.seed + self.decisions * 104729
        self.decisions += 1
        if len(actions) == 1:
            # There is no choice to compare; this optimization changes no action.
            stats.elapsed_seconds = time.perf_counter() - tick
            stats.cpu_seconds = time.process_time() - cpu_tick
            return actions[0]
        sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
                 if p["alive"] and p["seat"] != obs["viewer"]}
        sampled = sample_hidden_hands(visible_unseen_counts(obs), sizes,
                    known_cards_by_seat(obs.get("log", []), obs["viewer"]),
                    samples=self.samples, seed=world_seed)
        totals = [0.] * len(actions)
        for index, hands in enumerate(sampled):
            world = complete_observation(obs, hands, world_seed + index * 1000003)
            stats.worlds += 1
            for i, action in enumerate(actions):
                child = world.clone(include_log=False)
                child.step(action, return_obs=False)
                child.log.clear()
                stats.edges += 1
                # A full window per root action gives exact per-world values even
                # when another root action is better. No cross-world pruning.
                totals[i] += self._minimax(child, self.depth - 1, obs["team"],
                                          -math.inf, math.inf, stats)
        self.last_scores = [{"action": deepcopy(a), "value": v / self.samples}
                            for a, v in zip(actions, totals)]
        stats.elapsed_seconds = time.perf_counter() - tick
        stats.cpu_seconds = time.process_time() - cpu_tick
        return actions[max(range(len(actions)), key=lambda i: (totals[i], -i))]

    def diagnostics(self) -> dict:
        return {"stats": asdict(self.last_stats), "scores": self.last_scores}


def map_world_from_observation(obs: dict[str, Any]) -> Game:
    """Complete one observation with the exact joint MAP hidden-hand counts."""
    sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
             if p["alive"] and p["seat"] != obs["viewer"]}
    hands = map_hidden_hands(
        visible_unseen_counts(obs), sizes,
        known_cards_by_seat(obs.get("log", []), obs["viewer"]),
    )
    return complete_observation(obs, hands, seed=0x4D4150)


class MAPHeuristicAgent:
    """Score each root action with the heuristic under one joint MAP world.

    The completed world is inferred from the observation; the real engine state
    is never read. Point-mass beliefs are supplied to the existing heuristic
    scorer, so this is an omniscient-within-MAP approximation, not a legal
    player's true-information policy.
    """
    def __init__(self):
        self.policy = HeuristicAgent(inference_mode="state_only")
        self.last_scores: list[dict[str, Any]] = []

    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["terminal"] or obs["current_player"] != obs["viewer"]:
            raise ValueError("Need the current player's nonterminal observation")
        actions = obs["legal_actions"]
        if not actions:
            raise ValueError("No legal actions")
        world = map_world_from_observation(obs)
        beliefs = {}
        for player in world.players:
            seat = player["seat"]
            if seat == obs["viewer"] or not player["alive"]:
                continue
            counts = card_kind_counts(player["hand"])
            beliefs[seat] = {kind: float(counts[kind] > 0) for kind in CARD_COUNTS}
        scored = [(self.policy.score_action(obs, action, beliefs), index, action)
                  for index, action in enumerate(actions)]
        self.last_scores = [{"action": deepcopy(action), "value": score}
                            for score, _, action in scored]
        return max(scored, key=lambda row: (row[0], -row[1]))[2]


# Backward-compatible name used by the initial MAP decision pilot. It is not
# the FixedRuleAgent rollout method below.
MAPRuleAgent = MAPHeuristicAgent


class MAPFixedRuleAgent:
    """Evaluate every root action by a FixedRuleAgent rollout in one MAP world.

    The root action is selected using the completed MAP simulator, but every
    continuation decision is made from that seat's ordinary observation by the
    unmodified FixedRuleAgent. The rollout stops at terminal or ``horizon``
    decisions and then uses ``material_judgment`` as a cutoff value. This is a
    MAP-determinization rollout, not a belief-aware rollout or equilibrium
    solver; one reconstructed world can be wrong.
    """
    def __init__(self, horizon: int = 64, evaluator: str = "material_judgment"):
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if evaluator not in EVALUATORS:
            raise ValueError("Unknown evaluator")
        self.horizon = horizon
        self.evaluator = evaluator
        self.policy = FixedRuleAgent()
        self.last_scores: list[dict[str, Any]] = []
        self.last_rollout_decisions: list[int] = []

    def _rollout(self, sim: Game, team: int) -> tuple[float, int]:
        decisions = 0
        while not sim.terminal and decisions < self.horizon:
            seat = sim.current
            obs = sim.observe(seat)
            action = self.policy.choose_action(obs)
            if action not in obs["legal_actions"]:
                raise RuntimeError("FixedRuleAgent returned an illegal rollout action")
            sim.step(action, return_obs=False)
            decisions += 1
        return evaluate_state(sim, team, self.evaluator), decisions

    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["terminal"] or obs["current_player"] != obs["viewer"]:
            raise ValueError("Need the current player's nonterminal observation")
        actions = obs["legal_actions"]
        if not actions:
            raise ValueError("No legal actions")
        self.last_scores = []
        self.last_rollout_decisions = []
        if len(actions) == 1:
            return actions[0]

        world = map_world_from_observation(obs)
        scores = []
        for index, action in enumerate(actions):
            branch = world.clone(include_log=False)
            branch.step(action, return_obs=False)
            score, decisions = self._rollout(branch, obs["team"])
            scores.append(score)
            self.last_rollout_decisions.append(decisions)
        self.last_scores = [
            {"action": deepcopy(action), "value": score,
             "rollout_decisions": decisions}
            for action, score, decisions in zip(actions, scores, self.last_rollout_decisions)
        ]
        return actions[max(range(len(actions)), key=lambda i: (scores[i], -i))]


class MAPMinimaxAgent(BeliefSearchAgent):
    """Depth-limited team minimax in one exact joint-MAP determinization."""
    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["current_player"] != obs["viewer"] or obs["terminal"]:
            raise ValueError("Need the current player's nonterminal observation")
        actions = obs["legal_actions"]
        if not actions:
            raise ValueError("No legal actions")
        tick, cpu_tick = time.perf_counter(), time.process_time()
        stats = SearchStats(root_actions=len(actions), worlds=1)
        self.last_stats, self.last_scores = stats, []
        if len(actions) == 1:
            stats.elapsed_seconds = time.perf_counter() - tick
            stats.cpu_seconds = time.process_time() - cpu_tick
            return actions[0]
        world = map_world_from_observation(obs)
        totals = []
        for action in actions:
            child = world.clone(include_log=False)
            child.step(action, return_obs=False)
            child.log.clear()
            stats.edges += 1
            value = self._minimax(child, self.depth - 1, obs["team"],
                                  -math.inf, math.inf, stats)
            totals.append(value)
        self.last_scores = [{"action": deepcopy(action), "value": value}
                            for action, value in zip(actions, totals)]
        stats.elapsed_seconds = time.perf_counter() - tick
        stats.cpu_seconds = time.process_time() - cpu_tick
        return actions[max(range(len(actions)), key=lambda i: (totals[i], -i))]
