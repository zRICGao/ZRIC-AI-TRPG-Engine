"""Bounded fallback contracts; no network or game database access."""
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import providers as p

CHOICE = {'type': 'choice', 'criteria': {'a': '继续', 'unknown': '未知'}}
NOUL = {'type': 'noul', 'instructions': '条件成立吗'}


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.old = p.generation.settings
        p.generation.configure(replace(self.old, decision_provider='jev'))
        self.addCleanup(p.generation.configure, self.old)

    def ok(self, value='a', **kwargs):
        return p.DecisionResult(value=value, status='ok', **kwargs)

    def test_jev_success_never_calls_apertus(self):
        with patch.object(p.JevDecisionProvider, 'evaluate', return_value={'q': self.ok()}), \
                patch.object(p.ApertusDecisionProvider, 'evaluate') as fallback:
            result = p.evaluate({}, {'q': CHOICE})['q']
        fallback.assert_not_called()
        self.assertEqual((result.provider, result.fallback), ('jev', False))

    def test_jev_failure_uses_8b_and_stops(self):
        models = []
        def answer(provider, state, questions):
            models.append(provider.model)
            return {'q': self.ok()}
        with patch.object(p.JevDecisionProvider, 'evaluate', side_effect=TimeoutError), \
                patch.object(p.ApertusDecisionProvider, 'evaluate', answer):
            result = p.evaluate({}, {'q': CHOICE})['q']
        self.assertEqual(models, ['apertus-8b'])
        self.assertEqual((result.provider, result.fallback), ('apertus-8b', True))

    def test_only_pending_questions_reach_next_stage(self):
        seen = []
        def answer(provider, state, questions):
            seen.append((provider.model, list(questions)))
            return ({'b': self.ok('a'), 'c': self.ok(.5)} if provider.model else {'c': self.ok(1)})
        initial = {'a': self.ok(), 'b': self.ok(confidence=.54), 'c': self.ok(.5)}
        with patch.object(p.JevDecisionProvider, 'evaluate', return_value=initial), \
                patch.object(p.ApertusDecisionProvider, 'evaluate', answer):
            result = p.evaluate({}, {'a': CHOICE, 'b': CHOICE, 'c': NOUL})
        self.assertEqual(seen, [('apertus-8b', ['b', 'c']), (None, ['c'])])
        self.assertEqual([result[k].provider for k in 'abc'], ['jev', 'apertus-8b', 'apertus'])
        self.assertFalse(result['a'].fallback)

    def test_invalid_or_missing_answers_preserve_valid_siblings(self):
        raw = {'a': {'choice': 'a', 'evidence': '已知事实'}, 'b': {'noul': 9}}
        with patch.object(p.generation, 'generate', return_value=json.dumps({'answers': raw})):
            result = p.ApertusDecisionProvider('apertus-8b').evaluate({}, {'a': CHOICE, 'b': NOUL, 'c': CHOICE})
        self.assertEqual(result['a'].value, 'a')
        self.assertEqual([result[k].status for k in 'bc'], ['unknown', 'unknown'])

    def test_invalid_json_8b_reaches_70b_once(self):
        with patch.object(p.JevDecisionProvider, 'evaluate', side_effect=TimeoutError), \
                patch.object(p.generation, 'generate', side_effect=['broken', '{"answers":{"q":{"choice":"a","evidence":"已知事实"}}}']) as call:
            result = p.evaluate({}, {'q': CHOICE})['q']
        self.assertEqual([c.kwargs['model'] for c in call.call_args_list], ['apertus-8b', None])
        self.assertEqual(result.provider, 'apertus')

    def test_exhaustion_is_unknown_and_route_keeps_sources(self):
        with patch.object(p.JevDecisionProvider, 'evaluate', side_effect=TimeoutError), \
                patch.object(p.ApertusDecisionProvider, 'evaluate', side_effect=TimeoutError) as call:
            result = p.route_action({})
        self.assertEqual(call.call_count, 2)
        self.assertEqual(result['action_type'], 'mixed')
        self.assertEqual(result['sources'], ['lore', 'history', 'entities', 'map'])
        self.assertEqual((result['provider'], result['fallback']), ('apertus', True))

    def test_final_uncertainty_cannot_be_treated_as_success(self):
        p.generation.configure(replace(self.old, decision_provider='apertus-8b'))
        with patch.object(p.ApertusDecisionProvider, 'evaluate', side_effect=[
                {'q': self.ok(.5)}, {'q': self.ok(.5)}]) as call:
            result = p.evaluate({}, {'q': NOUL})['q']
        self.assertEqual(call.call_count, 2)
        self.assertEqual((result.status, result.value), ('unknown', None))

    def test_main_provider_remains_single_attempt(self):
        p.generation.configure(replace(self.old, decision_provider='apertus'))
        with patch.object(p.ApertusDecisionProvider, 'evaluate', return_value={'q': self.ok('unknown')}) as call:
            result = p.evaluate({}, {'q': CHOICE})['q']
        call.assert_called_once()
        self.assertEqual((result.status, result.fallback), ('unknown', False))

    def test_empty_questions_do_not_call_models(self):
        with patch.object(p.JevDecisionProvider, 'evaluate') as call:
            self.assertEqual(p.evaluate({}, {}), {})
        call.assert_not_called()

    def test_small_endpoint_model_key_and_timeout(self):
        p.generation.configure(replace(self.old, small_base_url='https://small.example/v1',
            small_api_key='small-test', small_model='test-8b', decision_timeout=7))
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(content='{"answers":{"q":{"choice":"a","evidence":"已知事实"}}}'))])
        client = Mock()
        client.chat.completions.create.return_value = response
        with patch.object(p, 'OpenAI', return_value=client) as factory:
            p.ApertusDecisionProvider('apertus-8b').evaluate({}, {'q': CHOICE})
        self.assertEqual(factory.call_args.kwargs['base_url'], 'https://small.example/v1')
        self.assertEqual(factory.call_args.kwargs['api_key'], 'small-test')
        self.assertEqual(client.chat.completions.create.call_args.kwargs['model'], 'test-8b')
        self.assertEqual(client.chat.completions.create.call_args.kwargs['timeout'], 7)

    def test_small_endpoint_inherits_main_address_when_empty(self):
        p.generation.configure(replace(self.old, base_url='https://main.example/v1', api_key='main-test',
                                      small_base_url='', small_api_key=''))
        with patch.object(p, 'OpenAI') as factory:
            p.generation.create(model='apertus-8b', stream=True, messages=[])
        self.assertEqual(factory.call_args.kwargs['base_url'], 'https://main.example/v1')
        self.assertEqual(factory.call_args.kwargs['api_key'], 'main-test')

    def test_concrete_contract_preserves_real_question_keys_and_types(self):
        from decision_contracts import contract
        schema, example = contract({'intent': CHOICE, 'map:0': NOUL})
        self.assertEqual(set(example['answers']), {'intent', 'map:0'})
        props = schema['properties']['answers']['properties']
        self.assertEqual(props['intent']['properties']['choice']['enum'], ['a', 'unknown'])
        self.assertEqual(props['map:0']['properties']['noul']['enum'], [0, .5, 1])
        with patch.object(p.generation, 'generate', return_value=json.dumps({'answers': {'intent': {'choice': 'a', 'evidence': '已知事实'}}})) as call:
            p.ApertusDecisionProvider('apertus-8b').evaluate({}, {'intent': CHOICE})
        self.assertIn('"intent"', call.call_args.args[0])
        self.assertNotIn('或 "noul"', call.call_args.args[0])

    def test_decision_schema_survives_disabled_narrative_json_mode(self):
        p.generation.configure(replace(self.old, decision_provider='apertus-8b', decision_response_format='json_schema', json_mode=False))
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{"answers":{"q":{"choice":"a","evidence":"已知事实"}}}'))])
        client = Mock()
        client.chat.completions.create.return_value = response
        with patch.object(p, 'OpenAI', return_value=client):
            p.ApertusDecisionProvider('apertus-8b').evaluate({}, {'q': CHOICE})
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs['response_format']['type'], 'json_schema')
        self.assertNotIn('_decision', kwargs)

    def test_unverified_auto_uses_prompt_without_format_or_probe(self):
        import decision_contracts as contracts
        contracts._verified.clear()
        p.generation.configure(replace(self.old, decision_response_format='auto', json_mode=True))
        with patch.object(p.generation, 'generate', return_value='{"answers":{"q":{"choice":"a","evidence":"已知事实"}}}') as call:
            p.ApertusDecisionProvider('apertus-8b').evaluate({}, {'q': CHOICE})
        self.assertEqual(call.call_count, 1)
        self.assertFalse(call.call_args.kwargs['json_mode'])
        self.assertIsNone(call.call_args.kwargs['response_format'])
        self.assertTrue(contracts.status(p.generation.settings)['unverified'])

    def test_measured_bad_bracket_and_renamed_key_are_never_repaired(self):
        p.generation.configure(replace(self.old, decision_provider='apertus-8b'))
        for raw in ['{"answers":{"intent_choice":{"choice":"a","evidence":"已知事实"}}]', '{"answers":{"intent_choice":{"choice":"a","evidence":"已知事实"}}}']:
            with patch.object(p.generation, 'generate', side_effect=[raw, '{"answers":{"intent":{"choice":"a","evidence":"已知事实"}}}']) as call:
                result = p.evaluate({}, {'intent': CHOICE})['intent']
            self.assertEqual(call.call_count, 2)
            self.assertEqual(result.provider, 'apertus')
            self.assertTrue(result.fallback)

    def test_unknown_extra_key_does_not_discard_a_valid_sibling(self):
        result = p._validated_answers({'intent': CHOICE, 'q': CHOICE}, {'intent': {'choice': 'a', 'evidence': '已知事实'}, 'intent_choice': {'choice': 'a', 'evidence': '已知事实'}}, 'apertus-8b')
        self.assertEqual(result['intent'].value, 'a')
        self.assertEqual(result['q'].reason, 'missing_answer')

    def test_synthetic_probe_caches_only_valid_modes_and_is_model_scoped(self):
        import decision_contracts as contracts
        contracts._verified.clear()
        p.generation.configure(replace(self.old, decision_provider='apertus-8b', decision_response_format='auto'))
        answer = '{"answers":{"intent":{"choice":"action","evidence":"明确抬手"},"has_key":{"noul":1,"evidence":"明确有钥匙"},"level":{"score":1,"evidence":"等级高"}}}'
        with patch.object(p.generation, 'generate', side_effect=['bad', answer]) as call:
            result = contracts.probe()
        self.assertTrue(result['ready'])
        self.assertEqual(result['verified_format'], 'json_object')
        self.assertEqual(call.call_count, 2)
        mode, unverified = contracts.mode_for(p.generation.settings, 'apertus-8b')
        self.assertEqual((mode, unverified), ('json_object', False))
        self.assertEqual(contracts.mode_for(replace(p.generation.settings, small_model='different'), 'apertus-8b'), ('prompt', True))
        contracts._verified.clear()

    def test_prompt_answers_obey_numeric_and_evidence_contract(self):
        questions = {'n': NOUL, 's': {'type': 'score', 'criteria': ['低', '高']}, 'intent': CHOICE}
        result = p._validated_answers(questions, {'n': {'noul': .4, 'evidence': '不确定'},
            's': {'score': .5, 'evidence': '居中'}, 'intent': {'choice': 'a', 'evidence': 123}}, 'apertus-8b')
        self.assertTrue(all(r.status == 'unknown' and r.reason == 'invalid_answer' for r in result.values()))

    def test_route_exposes_source_fallback_without_repeating_resolved_intent(self):
        p.generation.configure(replace(self.old, decision_provider='apertus-8b'))
        seen = []
        def answer(provider, state, questions):
            seen.append(list(questions))
            return {key: self.ok('action' if key == 'intent' else (.5 if provider.model else 1)) for key in questions}
        with patch.object(p.ApertusDecisionProvider, 'evaluate', answer):
            result = p.route_action({})
        self.assertEqual(seen[1], ['lore', 'history', 'entities', 'map'])
        self.assertFalse(result['decisions']['intent']['fallback'])
        self.assertEqual(result['decisions']['lore']['attempts'][0]['reason'], 'semantic_uncertainty')
        self.assertTrue(result['decisions']['lore']['fallback'])

    def test_generation_schema_is_verified_separately_and_bounds_summaries(self):
        import decision_contracts as contracts
        from inference_contracts import summary_format
        contracts._verified.clear()
        self.addCleanup(contracts._verified.clear)
        self.assertIsNone(summary_format())
        contracts._verified[contracts.cache_key(p.generation.settings, 'apertus-8b')] = 'json_schema'
        self.assertIsNone(summary_format())
        contracts._verified[contracts.cache_key(p.generation.settings, None)] = 'json_schema'
        schema = summary_format()['json_schema']['schema']['properties']['branches']
        self.assertEqual((schema['minItems'], schema['maxItems']), (2, 4))
        self.assertEqual(schema['items']['properties']['node_content']['maxLength'], 100)
        self.assertNotIn('map_actions', summary_format({'mode': 'text'})['json_schema']['schema']['properties']['branches']['items']['properties'])


if __name__ == '__main__':
    unittest.main()
