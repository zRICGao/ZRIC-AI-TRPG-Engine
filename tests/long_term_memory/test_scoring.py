import json
from pathlib import Path
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import grade, metrics


class ScoringTests(unittest.TestCase):
    def test_exact_answer(self):
        self.assertTrue(grade('{"answer":"青石塔三层"}', {'answers':['青石塔三层']})['correct'])

    def test_source_name_is_not_an_answer(self):
        self.assertFalse(grade('{"answer":"document/1"}', {'answers':['青石塔三层']})['correct'])

    def test_answer_substring_and_negation_do_not_pass(self):
        for answer in ('不是青石塔三层', '青石塔三层或者东门', '不知道，可能青石塔三层'):
            self.assertFalse(grade(json.dumps({'answer':answer}), {'answers':['青石塔三层']})['correct'])

    def test_malformed_or_non_string_is_wrong(self):
        for raw in ('broken', '[]', '{"answer":null}', '{"answer":3}', '{"answer":"甲","reason":"乙"}'):
            self.assertFalse(grade(raw, {'answers':['甲']})['valid'])

    def test_unknown_requires_explicit_abstention(self):
        self.assertTrue(grade('{"answer":"UNKNOWN"}', {'answers':[]})['correct'])
        self.assertFalse(grade('{"answer":"苏榛"}', {'answers':[]})['correct'])

    def test_errors_do_not_disappear_from_denominator(self):
        rows = [dict(answerable=True, grade=grade('{"answer":"甲"}', {'answers':['甲']})),
                dict(answerable=True, grade=None)]
        result = metrics(rows)
        self.assertEqual(result['historical_accuracy'], 1)
        self.assertEqual(result['all_planned_historical_accuracy'], .5)
        self.assertEqual(result['errors'], 1)

    def test_fixture_balance_and_no_answer_in_question(self):
        cases = json.loads((Path(__file__).parent/'cases.json').read_text(encoding='utf-8'))['cases']
        self.assertEqual(len({c['id'] for c in cases}), 30)
        self.assertEqual(sum(bool(c['answers']) for c in cases), 24)
        self.assertEqual(sum(len(c['history']) == 2 for c in cases), 6)
        for case in cases:
            for answer in case['answers']:
                self.assertNotIn(answer, case['question'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
