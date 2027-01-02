"""Exploratory paired games for the setup/patience extensions."""
import argparse
from pathlib import Path

from experiments.evaluation import v03_strategy_fixed_study as strategy
from experiments.evaluation.matched_runner import run_matched
from sgs2v2.agents.probability.strategy_setup import SetupStrategyAgent
from sgs2v2.agents.probability.strategy_fixed import StrategyFixedAgent
from sgs2v2.agents.search.agent import MAPFixedRuleAgent

GROUPS = (
    ("setup.public", "all.public"), ("setup.marginal", "all.marginal"),
    ("setup.map", "all.map"), ("setup.marginal", "setup.public"),
    ("setup.marginal", "fixed"), ("patient.marginal", "all.marginal"),
    ("combined.marginal", "setup.marginal"),
)
ROLLOUT = (("map_guide_h64", "fixed"), ("map_old_h64", "fixed"),
           ("map_guide_h64", "map_old_h64"))
PATIENT_CHECK = (("patient.marginal", "all.marginal"), ("patient.public", "all.public"),
                 ("patient.marginal", "patient.public"), ("patient.marginal", "fixed"),
                 ("all.marginal", "fixed"))


def make_agent(name, seed):
    if name in ("map_guide_h64", "map_old_h64"):
        policy = MAPFixedRuleAgent(horizon=64, evaluator="material_judgment")
        if name == "map_guide_h64":
            policy.policy = StrategyFixedAgent("all", "public")
        return policy
    variant, _, information = name.partition(".")
    return (SetupStrategyAgent(variant, information) if variant in ("setup", "patient", "combined")
            else strategy.agent(name, seed))


def play(job):
    return strategy.play(job, factory=make_agent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pairs", type=int, default=150)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stage", choices=("setup", "rollout", "patient-check"), default="setup")
    a = p.parse_args()
    if min(a.pairs, a.workers) < 1 or a.seed < 0:
        p.error("Positive pairs/workers and nonnegative seed required")
    groups = {"setup": GROUPS, "rollout": ROLLOUT, "patient-check": PATIENT_CHECK}[a.stage]
    config = {"seed": a.seed, "pairs": a.pairs, "ruleset": "v0.3", "groups": list(map(list, groups))}
    jobs = [{"candidate": c, "opponent": o, "group": f"{c}_vs_{o}", "seed": seed, "candidate_team": team}
            for c,o in groups for seed in range(a.seed, a.seed+a.pairs) for team in (0,1)]
    run_matched(a.out, config, jobs, play, workers=a.workers, resume=a.resume)


if __name__ == "__main__":
    main()
