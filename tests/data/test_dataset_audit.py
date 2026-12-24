import json
import tempfile
import unittest
from pathlib import Path
from experiments.data.audit_probability_dataset import audit_pair


class DatasetAuditTests(unittest.TestCase):
    def test_good_pair_and_hard_fact(self):
        with tempfile.TemporaryDirectory() as td:
            p, a = Path(td)/"p.jsonl", Path(td)/"a.jsonl"
            p.write_text(json.dumps({"sample_id":"x", "known_cards_by_seat":{"2":{"dodge":1}},
                "opponent_beliefs":[{"seat":2,"belief_known_cards":{"dodge":1.0,"peach":.2}}]})+"\n")
            a.write_text(json.dumps({"sample_id":"x", "hidden_opponent_hands":[{"seat":2,"has_dodge":True,"has_peach":False}]})+"\n")
            self.assertEqual(audit_pair(p,a)["status"], "PASS")

    def test_leakage_and_bad_known_fact_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p, a = Path(td)/"p.jsonl", Path(td)/"a.jsonl"
            a.write_text(json.dumps({"sample_id":"x", "hidden_opponent_hands":[{"seat":2,"has_dodge":False}]})+"\n")
            p.write_text(json.dumps({"sample_id":"x", "hidden_opponent_hands":[]})+"\n")
            with self.assertRaises(ValueError): audit_pair(p,a)
            p.write_text(json.dumps({"sample_id":"x", "known_cards_by_seat":{"2":{"dodge":1}},
                "opponent_beliefs":[{"seat":2,"belief_known_cards":{"dodge":1,"peach":0}}]})+"\n")
            with self.assertRaises(ValueError): audit_pair(p,a)

if __name__ == "__main__": unittest.main()
