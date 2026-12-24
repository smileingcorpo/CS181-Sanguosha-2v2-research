"""Flat Monte Carlo control with the SAME engine-step budget/horizon/leaf as MCTS.

The historical BeliefRolloutAgent remains the full-game random rollout
baseline when there is a choice to evaluate. This explicitly labelled budgeted variant adds truncation and
positional leaf values for a computation-matched tree-versus-flat experiment.
"""
from copy import deepcopy
import random
from sgs2v2.agents.mcts.common import SimulationAgentBase, PosteriorWorlds


class BudgetedFlatRolloutAgent(SimulationAgentBase):
    def choose_action(self, obs):
        seed = self.begin(obs)
        actions = obs['legal_actions']
        if len(actions) == 1:
            self.finish()
            return actions[0]
        worlds = PosteriorWorlds(obs, seed)
        rng = random.Random(seed ^ 0x13C75)
        order = list(range(len(actions)))
        rng.shuffle(order)
        visits = [0] * len(actions)
        totals = [0.] * len(actions)
        while self.last_stats.engine_steps < self.budget:
            index = order[self.last_stats.simulations % len(actions)]
            game = worlds.sample(self.last_stats.simulations)
            self.step(game, actions[index])
            game.log.clear()
            depth = self.random_tail(game, 1, rng)
            value = self.finish_simulation(game, depth, obs['team'])
            visits[index] += 1
            totals[index] += value
        self.last_stats.visited_root_actions = sum(count > 0 for count in visits)
        self.last_scores = [{'action':deepcopy(action), 'visits':count,
                             'value':total/count if count else None}
                            for action,count,total in zip(actions,visits,totals)]
        index = max(range(len(actions)),key=lambda i:(totals[i]/visits[i] if visits[i] else -1.,-i))
        self.finish()
        return actions[index]
