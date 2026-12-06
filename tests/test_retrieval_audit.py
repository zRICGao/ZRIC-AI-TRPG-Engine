"""Validate evidence scoring, so a source-name hit cannot inflate fact recall."""
import json
from pathlib import Path
import unittest

from retrieval_audit import measurements, ratio, prompt_metrics


class RetrievalScoringTests(unittest.TestCase):
    def setUp(self):
        self.case={'gold':[{'sources':['document/2'],'spans':['最底层实验室']}], 'forbidden':['秘密口令']}

    def test_source_without_evidence_is_not_a_hit(self):
        result=measurements(self.case,[{'source':'document/2','text':'缆车外禁止观看'}])
        self.assertFalse(result['hit'])

    def test_matching_text_from_wrong_source_is_not_evidence(self):
        result=measurements(self.case,[{'source':'document/5','text':'最底层实验室'}])
        self.assertFalse(result['hit'])

    def test_no_answer_case_is_not_reported_as_zero_recall(self):
        result=measurements({'gold':[],'forbidden':[]},[])
        self.assertIsNone(result['hit'])
        self.assertIsNone(result['evidence_recall']['rate'])

    def test_forbidden_text_reported_independently_of_recall(self):
        result=measurements(self.case,[{'source':'document/2','text':'最底层实验室，秘密口令'}])
        self.assertTrue(result['hit'])
        self.assertEqual(result['forbidden'],['秘密口令'])

    def test_prompt_coverage_does_not_inherit_retrieval_hit(self):
        self.assertEqual(prompt_metrics(self.case,'扩写提示词没有该事实')['facts'],[False])

    def test_fixture_has_exact_counts_and_explicit_expected_evidence(self):
        fixture_path = Path(__file__).parent / 'fixtures' / 'retrieval_cases.json'
        if not fixture_path.is_file():
            self.skipTest('The campaign-specific retrieval fixture is required.')
        fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
        cases=fixture['cases']
        self.assertEqual(len({c['id'] for c in cases}),48)
        self.assertEqual(sum(c['synthetic'] for c in cases),18)
        self.assertEqual(sum(c['live'] for c in cases),12)
        self.assertEqual(sum(len(c['gold']) for c in cases if not c['synthetic']),36)
        for c in cases:
            self.assertIn('forbidden',c)
            for fact in c['gold']:
                self.assertTrue(fact['sources']); self.assertTrue(fact['spans'])


if __name__=='__main__': unittest.main()
