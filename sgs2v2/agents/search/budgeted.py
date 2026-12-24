"""Soft-wall-time iterative deepening; retain only fully compared root iterations.

A clone/engine step is indivisible, so the limit is cooperative, not hard real-time.
If even depth 1 cannot finish, use the explicitly reported fixed-rule fallback.
"""
from copy import deepcopy
import math
import time
from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from sgs2v2.agents.probability.agent import HeuristicAgent, visible_unseen_counts
from .agent import BeliefSearchAgent, SearchStats, complete_observation


class SearchBudgetExceeded(Exception):
    pass


class BudgetedBeliefSearchAgent(BeliefSearchAgent):
    def __init__(self, seconds=.1, max_depth=5, samples=4, seed=1, evaluator='material'):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        super().__init__(max_depth, samples, seed, evaluator)
        self.seconds, self.max_depth = seconds, max_depth
        self.fallback = HeuristicAgent()
        self.completed_depth = 0
        self.used_fallback = False
        self.budget_exceeded = False

    def _check_deadline(self):
        if time.perf_counter() >= self._deadline:
            raise SearchBudgetExceeded()

    def _minimax(self, sim, remaining, team, alpha, beta, stats):
        self._check_deadline()
        return super()._minimax(sim, remaining, team, alpha, beta, stats)

    def choose_action(self, obs):
        if obs['current_player'] != obs['viewer'] or obs['terminal'] or not obs['legal_actions']:
            raise ValueError('Need a live current-player observation')
        tick, cpu_tick = time.perf_counter(), time.process_time()
        self._deadline = tick + self.seconds
        actions = obs['legal_actions']
        self.completed_depth, self.used_fallback, self.budget_exceeded = 0, False, False
        self.last_stats = stats = SearchStats(root_actions=len(actions))
        self.last_scores = []
        world_seed = self.seed + self.decisions * 104729
        self.decisions += 1
        chosen = None
        try:
            if len(actions) == 1:
                return actions[0]
            self._check_deadline()
            sizes = {p['seat']:p['hand_count'] for p in obs['players'] if p['alive'] and p['seat'] != obs['viewer']}
            hands = sample_hidden_hands(visible_unseen_counts(obs), sizes,
                    known_cards_by_seat(obs.get('log',[]),obs['viewer']),samples=self.samples,seed=world_seed)
            worlds = []
            for i, hand in enumerate(hands):
                self._check_deadline()
                worlds.append(complete_observation(obs,hand,world_seed+i*1000003))
                stats.worlds += 1
            for depth in range(1,self.max_depth+1):
                self.depth = depth
                totals = [0.] * len(actions)
                for world in worlds:
                    for i,action in enumerate(actions):
                        self._check_deadline()
                        child = world.clone();child.step(action);child.log.clear()
                        stats.edges += 1
                        totals[i] += self._minimax(child,depth-1,obs['team'],-math.inf,math.inf,stats)
                # Never select from a partially evaluated set of root actions/worlds.
                self.completed_depth = depth
                self.last_scores = [{'action':deepcopy(a),'value':v/self.samples} for a,v in zip(actions,totals)]
                chosen = actions[max(range(len(actions)),key=lambda i:(totals[i],-i))]
        except SearchBudgetExceeded:
            self.budget_exceeded = True
        finally:
            self.depth = self.max_depth
            if chosen is None and len(actions)>1:
                self.used_fallback = True
                chosen = self.fallback.choose_action(obs)
            stats.elapsed_seconds = time.perf_counter()-tick
            stats.cpu_seconds = time.process_time()-cpu_tick
        return chosen

    def diagnostics(self):
        return {**super().diagnostics(),'completed_depth':self.completed_depth,
                'used_fallback':self.used_fallback,'budget_exceeded':self.budget_exceeded,
                'soft_budget_seconds':self.seconds}
