import copy,json,tempfile,unittest
from pathlib import Path
from experiments.evaluation.portable_paper_matches import assigned,validate_result,outcomes,identity,atomic,merge,digest

class PortableMatchTests(unittest.TestCase):
    def fixture(self):
        job=dict(id='a_balanced',model='a',opponent='balanced',rival=None,pairs=2,seed=100,folder='evaluation',filename='a_balanced.json')
        m=dict(models=[dict(id='a',sha256='abc')],jobs=[job]);m['bundle_id']=identity(m)
        rows=[dict(seed=100+i,candidate_team=t,win=int(t==0),draw=0,turns=10,decisions=20,candidate_decisions=10,candidate_seconds=.1) for i in range(2) for t in (0,1)]
        value=dict(model_sha256='abc',rival_sha256=None,opponent='balanced',games=4,wins=2,draws=0,win_rate=.5,rows=rows)
        return m,job,dict(bundle_id=m['bundle_id'],job_id=job['id'],result=value)
    def test_partition_is_disjoint_and_complete(self):
        jobs=[dict(id=i) for i in range(132)];parts=[assigned(jobs,i,3) for i in range(3)]
        self.assertEqual([len(p) for p in parts],[44]*3)
        self.assertEqual(sorted(j['id'] for part in parts for j in part),list(range(132)))
        with self.assertRaises(ValueError):assigned(jobs,3,3)
    def test_missing_or_duplicate_swapped_game_rejected(self):
        m,j,e=self.fixture();validate_result(m,j,e)
        e['result']['rows'][-1]=copy.deepcopy(e['result']['rows'][0])
        with self.assertRaises(ValueError):validate_result(m,j,e)
    def test_wrong_model_or_experiment_rejected(self):
        m,j,e=self.fixture();e['result']['model_sha256']='wrong'
        with self.assertRaises(ValueError):validate_result(m,j,e)
        m,j,e=self.fixture();e['bundle_id']='wrong'
        with self.assertRaises(ValueError):validate_result(m,j,e)
    def test_duplicate_comparison_ignores_hardware_timing_but_not_outcome(self):
        _,_,e=self.fixture();other=copy.deepcopy(e['result']);other['rows'][0]['candidate_seconds']=20
        self.assertEqual(outcomes(other),outcomes(e['result']))
        other['rows'][0]['win']=0;self.assertNotEqual(outcomes(other),outcomes(e['result']))
    def test_merge_deduplicates_and_rejects_conflicts_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle=root/'bundle';study=root/'study';first=root/'one';second=root/'two'
            for folder in (bundle,study,first,second):folder.mkdir()
            atomic(study/'freeze_manifest.json',dict(source_sha256={}))
            atomic(study/'study_config.json',dict(test_pairs=2,test_seed=100))
            m,j,e=self.fixture();model=bundle/'model.pt';model.write_bytes(b'model');sha=digest(model)
            m['models'][0].update(path='model.pt',sha256=sha);m.update(source_sha256={},study_freeze_sha256=digest(study/'freeze_manifest.json'),test_pairs=2,test_seed=100)
            m['bundle_id']=identity(m);e['bundle_id']=m['bundle_id'];e['result']['model_sha256']=sha
            atomic(bundle/'manifest.json',m);atomic(first/'one.json',e);atomic(second/'two.json',e)
            result=merge(bundle,[first,second],study)
            self.assertEqual(result['imported_cells'],1);self.assertEqual(result['duplicate_returns'],1);self.assertTrue(result['complete'])
            again=merge(bundle,[first],study);self.assertEqual(again['imported_cells'],0)
            broken=copy.deepcopy(e);broken['result']['rows'][0]['win']=0;broken['result']['rows'][1]['win']=1
            atomic(second/'two.json',broken)
            with self.assertRaises(ValueError):merge(bundle,[first,second],study)
            original=json.loads((study/'evaluation/a_balanced.json').read_text())
            self.assertEqual(original['rows'][0]['win'],1)

if __name__=='__main__':unittest.main()
