"""Pairing, equal-work enforcement and real match MC budget smoke checks."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from experiments.evaluation.monte_carlo_budget import make_jobs, paired_difference, play


class MonteCarloBudgetTests(unittest.TestCase):
    def test_default_design_has_9720_unique_games_and_balanced_models(self):
        jobs=make_jobs(270,105700000,[1024,4096,16384],['rule','minimax','mappo'],Path('models'))
        self.assertEqual(len(jobs),9720)
        keys={(j['method'],j['budget'],j['opponent'],j['seed'],j['candidate_team']) for j in jobs}
        self.assertEqual(len(keys),len(jobs))
        for method in ('flat','ismcts'):
            for budget in (1024,4096,16384):
                part=[j for j in jobs if j['method']==method and j['budget']==budget and j['opponent']=='mappo']
                self.assertEqual(Counter(j['opponent_training_seed'] for j in part),{11:180,22:180,33:180})

    def test_paired_difference_requires_complete_seat_swaps_and_excludes_missing_pairs(self):
        def row(seed,team,result):return {'seed':seed,'candidate_team':team,'result':result}
        tree=[row(1,0,'win'),row(1,1,'win'),row(2,0,'loss')]
        flat=[row(1,0,'loss'),row(1,1,'draw'),row(2,0,'win'),row(2,1,'win')]
        result=paired_difference(tree,flat,100)
        self.assertEqual(result['complete_seed_pairs'],1)
        self.assertEqual(result['win_rate_difference'],1.)
        self.assertEqual(result['paired_ci95'],[1.,1.])
        with self.assertRaisesRegex(ValueError,'Duplicate'):paired_difference(tree+tree[:1],flat)
        self.assertIsNone(paired_difference([],flat))

    def test_phase_audit_rejects_missing_games_and_work_budget_mismatch(self):
        from experiments.evaluation.run_monte_carlo_study import audit_phase
        from experiments.evaluation.matched_runner import job_id
        with TemporaryDirectory(prefix='sgs_mc_audit_') as temp:
            root=Path(temp);folder=root/'pilot/games';folder.mkdir(parents=True)
            jobs=make_jobs(3,101,[64],['rule','minimax','mappo'],root/'models',8)
            for job in jobs:
                key=job_id(job)
                row={'job_id':key,'job':job,'group':f'{job["method"]}/64 vs {job["opponent"]}',
                     'seed':job['seed'],'candidate_team':job['candidate_team'],'result':'win','score':1.,
                     'opponent_training_seed':job['opponent_training_seed'],'elapsed_seconds':1.,
                     'simulation_counts':{'engine_steps':64,'choice_decisions':1,'simulations':8,
                                          'terminal_simulations':0,'truncated_simulations':8}}
                (folder/f'{key}.json').write_text(json.dumps(row))
            result=audit_phase(root,'pilot',3,101,[64],8)
            self.assertEqual(result['status'],'passed');self.assertEqual(result['games'],36)
            path=next(folder.glob('*.json'));original=path.read_text();bad=json.loads(original)
            bad['simulation_counts']['engine_steps']=65
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'Work budget mismatch'):
                audit_phase(root,'pilot',3,101,[64],8)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'missing games'):
                audit_phase(root,'pilot',3,101,[64],8)

    def test_real_match_has_exact_budget_and_simulation_termination_accounting(self):
        base={'budget':64,'opponent':'rule','seed':105500001,'candidate_team':0,
              'horizon':8,'models':'unused','opponent_training_seed':None}
        for method in ('flat','ismcts'):
            result=play({**base,'method':method})
            counts=result['simulation_counts']
            self.assertEqual(counts['engine_steps'],counts['choice_decisions']*64)
            self.assertEqual(counts['simulations'],counts['terminal_simulations']+counts['truncated_simulations'])
            self.assertEqual(result['candidate_decisions']+result['opponent_decisions'],result['decisions'])
            self.assertEqual(result['score'],{'win':1.,'draw':.5,'loss':0.}[result['result']])
            self.assertGreater(counts['engine_steps'],0)


if __name__=='__main__':unittest.main()
