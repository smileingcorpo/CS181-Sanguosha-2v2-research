"""Verify sweep selection, rollout budgets, and validation/test separation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.training import run_v03_mappo_fixed_wide as wide


class WideSweepTests(unittest.TestCase):
    def test_predeclared_budget_and_seeds(self):
        wide.verify_protocol()
        self.assertEqual(len(wide.VARIANTS),12)
        self.assertGreater(wide.STAGES['sweep']['steps'],2_000_000)
        self.assertGreater(wide.STAGES['confirm']['steps'],wide.STAGES['sweep']['steps'])
        for stage, st in wide.STAGES.items():
            for variant, changes in wide.VARIANTS.items():
                settings = wide.settings(stage,variant,st['seeds'][0])
                original = wide.settings(stage,'baseline',st['seeds'][0])
                self.assertEqual({k:v for k,v in settings.items() if original.get(k)!=v},changes)
                self.assertEqual(settings['opponent'],'fixed')
                self.assertEqual(settings['validation_opponents'],['fixed'])
                self.assertEqual(settings['final_opponents'],['fixed'])

    def test_selection_ignores_terminal_and_baseline(self):
        rows = {v:{'validation_selected':{'wins':300}, 'terminal':{'wins':200}}
                for v in wide.VARIANTS}
        rows['baseline']['validation_selected']['wins']=500
        rows['lr_decay']['terminal']['wins']=800
        self.assertEqual(wide.select_challenger(rows),'lower_lr')
        rows['joint_decay']['validation_selected']['wins']=301
        self.assertEqual(wide.select_challenger(rows),'joint_decay')

    def test_inspect_run_binds_tests_to_validation_choice(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            cfg=wide.settings('preflight','joint_decay',79)
            wide.write(folder/'config.json',{'config':{**cfg,'schedule_total_steps':cfg['steps']}})
            wide.write(folder/'status.json',dict(status='complete',seed=79,steps=cfg['steps'],elapsed_seconds=2.))
            validation=dict(opponent='fixed',ruleset='v0.3',games=4,wins=2,win_rate=.5)
            wide.write(folder/'initial_validation.json',{'results':[validation]})
            (folder/'evaluations.jsonl').write_text('\n'.join(json.dumps({**validation,'steps':s})
                for s in (2048,3072)),encoding='utf-8')
            m={k:0 for k in wide.METRICS}
            (folder/'metrics.jsonl').write_text(json.dumps({**m,'steps':3072}),encoding='utf-8')
            rows=[dict(seed=s,candidate_team=t,result='loss',score=0)
                  for s in range(cfg['test_seed'],cfg['test_seed']+3) for t in (0,1)]
            result=dict(opponent='fixed',ruleset='v0.3',deterministic=True,games=6,wins=0,draws=0,losses=6,rows=rows)
            for name,_ in wide.POLICIES.values():
                (folder/name).write_bytes(b'fake-weight-file')
            selected=dict(split='test',steps=0,selection_split='validation_only',results=[result])
            wide.write(folder/'best_validation_evaluation.json',selected)
            wide.write(folder/'final_evaluation.json',dict(split='test',steps=3072,results=[result]))
            arrays,record=wide.inspect_run(folder,'preflight','joint_decay',79)
            self.assertEqual(arrays['terminal'].shape,(3,2))
            self.assertEqual(record['models']['validation_selected']['steps'],0)
            wide.write(folder/'best_validation_evaluation.json',{**selected,'steps':3072})
            with self.assertRaisesRegex(ValueError,'chosen by validation'):
                wide.inspect_run(folder,'preflight','joint_decay',79)


if __name__=='__main__':
    unittest.main()
