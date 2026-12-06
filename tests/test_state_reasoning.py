"""Offline integration: semantic rules, provenance, transactions and real branch entry points."""
import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_runtime = tempfile.TemporaryDirectory(prefix='state_reasoning_tests_')
os.environ['RPG_DB_FILE'] = str(Path(_runtime.name)/'world.db')
os.environ['WIKI_AUTO_SYNTHESIS'] = 'false'
import main
import agent
import world
import state_reasoning as reasoning
from state_query import query, snapshot
from state_rules import evaluate
from state_store import TABLES, rules
from providers import DecisionResult
from database import atomic, connect_db

main._startup_wire_agent()
with main.safe_db() as _conn:
    BASE = world.snapshot(_conn)


class StateReasoningTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'STATE_REASONING_ENABLED': 'true', 'STATE_REASONING_ROUNDS': '2'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.conn = main.get_db_connection()
        with atomic(self.conn):
            world.restore(self.conn, BASE)
            self.uid = world.create_entity(self.conn, name='火把', entity_type='item')
        self.addCleanup(self.conn.close)
        self.text = '火把在雨中湿透了，已经无法点燃。'
        self.sources = [reasoning.source('text:rain', self.text)]
        self.evidence = [{'source_id': 'text:rain', 'quote': self.text}]
        self.proposal = {'definitions': [
            {'key': 'wet', 'display_name': '湿润', 'description': '是否湿润', 'value_type': 'boolean'},
            {'key': 'ignitable', 'display_name': '可点燃', 'description': '是否能点燃', 'value_type': 'boolean'}],
            'observations': [{'id': 'rain', 'kind': 'fact', 'effect': {'entity_uid': self.uid, 'state_key': 'wet', 'value': True},
                              'evidence': self.evidence}],
            'rules': [{'key': 'wet_torch', 'description': '这支湿透的火把不能点燃', 'lifetime': 'persistent',
                       'condition': {'op': 'eq', 'query': {'entity_uid': self.uid, 'state_key': 'wet'}, 'value': True},
                       'effects': [{'entity_uid': self.uid, 'state_key': 'ignitable', 'value': False}], 'evidence': self.evidence}]}

    def judge(self, state, questions):
        self.assertFalse(self.conn.in_transaction, 'Model IO held a write transaction')
        return {k: DecisionResult(value=1 if q['type'] == 'noul' else 'accept', status='ok',
                                  provider='test', evidence='原文与上下文支持') for k, q in questions.items()}

    def review(self, proposal=None, **kwargs):
        proposal = self.proposal if proposal is None else proposal
        def generate(*args, **kw):
            self.assertFalse(self.conn.in_transaction)
            return json.dumps(proposal, ensure_ascii=False)
        with patch.object(reasoning.generation, 'generate', side_effect=generate), patch.object(reasoning, 'decide', side_effect=self.judge):
            return reasoning.review(self.conn, self.sources, operation_key=kwargs.pop('operation_key', 'test'), **kwargs)

    def commit(self, report):
        with atomic(self.conn):
            event = world.record_event(self.conn, 'state_interpretation', self.text)
            result = reasoning.commit_review(self.conn, report['run_id'], event)
            world.refresh_wiki(self.conn)
        return event, result

    def current(self, key, viewer='gm'):
        return query(self.conn, {'entity_uid': self.uid, 'state_key': key}, viewer=viewer)

    def proposal_for(self, source_id):
        proposal = deepcopy(self.proposal)
        for item in [*proposal['observations'], *proposal['rules']]:
            item['evidence'][0]['source_id'] = source_id
        return proposal

    def test_model_defines_states_and_persistent_rule_then_commits_once(self):
        token = world.state_token(self.conn)
        report = self.review(current_write=True)
        self.assertEqual(report['status'], 'ready', report)
        self.assertEqual(world.state_token(self.conn), token)
        self.assertFalse(self.current('wet')['current']['known'])
        event, _ = self.commit(report)
        self.assertTrue(self.current('wet')['current']['value'])
        self.assertFalse(self.current('ignitable')['current']['value'])
        self.assertEqual(rules(self.conn)['wet_torch']['revision'], 1)
        with atomic(self.conn):
            self.assertEqual(reasoning.commit_review(self.conn, report['run_id'], event)['status'], 'already_applied')
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM state_observations').fetchone()[0], 2)
        self.assertTrue(self.conn.execute("SELECT page_key FROM wiki_pages WHERE page_key='state_rule/wet_torch'").fetchone())
        self.assertTrue(evaluate({'op': 'rule', 'key': 'wet_torch'}, snapshot(self.conn))['value'])

    def test_historical_interpretation_does_not_rewrite_current_state(self):
        report = self.review(current_write=False)
        self.commit(report)
        result = self.current('wet')
        self.assertFalse(result['current']['known'])
        self.assertTrue(result['history'])
        self.assertEqual(result['history'][0]['sources'][0]['quote'], self.text)
        self.assertFalse(rules(self.conn))

    def test_belief_is_not_world_fact_and_not_public(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'] = []; proposal['observations'][0]['kind'] = 'belief'
        report = self.review(proposal, current_write=True)
        self.commit(report)
        self.assertFalse(self.current('wet')['current']['known'])
        self.assertEqual(self.current('wet')['history'][0]['kind'], 'belief')
        self.assertEqual(self.current('wet', 'public')['history'], [])

    def test_not_unknown_is_unknown(self):
        expression = {'op': 'not', 'args': [{'op': 'eq', 'query': {'entity_uid': self.uid, 'state_key': 'missing'}, 'value': True}]}
        result = evaluate(expression, snapshot(self.conn))
        self.assertIsNone(result['value'])
        self.assertFalse(result['dependencies'][0]['known'])

    def test_semantic_condition_combines_with_model_discovered_state(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'][0]['condition'] = {'op': 'and', 'args': [proposal['rules'][0]['condition'],
            {'op': 'semantic', 'id': 'rain_effect', 'question': '原文的雨水是否足以影响这支火把？'}]}
        report = self.review(proposal, current_write=True)
        self.assertEqual(report['status'], 'ready', report)
        self.assertIn('semantic:rain_effect', report['decisions'])
        self.commit(report)
        self.assertFalse(self.current('ignitable')['current']['value'])

    def test_judgement_does_not_override_false_logical_condition(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'][0]['condition']['value'] = False
        report = self.review(proposal, current_write=True)
        self.commit(report)
        self.assertFalse(self.current('ignitable')['current']['known'])
        self.assertEqual(report['trace'][-1]['value'], False)

    def test_rule_cycles_produce_feedback_and_no_world_writes(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'][0]['condition'] = {'op': 'rule', 'key': 'wet_torch'}
        report = self.review(proposal, current_write=True)
        self.assertEqual(report['status'], 'needs_review')
        self.assertIn('Cyclic', report['feedback'])
        self.assertFalse(self.current('wet')['current']['known'])

    def test_fabricated_evidence_rejected_before_judgement(self):
        proposal = deepcopy(self.proposal)
        proposal['observations'][0]['evidence'][0]['quote'] = '原文没有这句话'
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), patch.object(reasoning, 'decide') as judge:
            report = reasoning.review(self.conn, self.sources, operation_key='fake')
        self.assertEqual(report['status'], 'needs_review')
        judge.assert_not_called()

    def test_unknown_judgement_stays_unresolved(self):
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(self.proposal)), patch.object(reasoning, 'decide', return_value={}):
            report = reasoning.review(self.conn, self.sources, operation_key='unknown')
        self.assertEqual(report['status'], 'needs_review')
        with self.assertRaises(ValueError): self.commit(report)
        self.assertFalse(self.current('wet')['current']['known'])

    def test_repair_round_uses_logical_feedback(self):
        broken = deepcopy(self.proposal)
        broken['rules'][0]['condition'] = {'op': 'rule', 'key': 'wet_torch'}
        with patch.object(reasoning.generation, 'generate', side_effect=[json.dumps(broken), json.dumps(self.proposal)]) as model, \
                patch.object(reasoning, 'decide', side_effect=self.judge):
            report = reasoning.review(self.conn, self.sources, operation_key='repair')
        self.assertEqual(report['status'], 'ready', report)
        self.assertIn('Cyclic', model.call_args_list[1].args[1])

    def test_successful_review_cached_without_duplicate_model_io(self):
        report = self.review(current_write=True)
        with patch.object(reasoning.generation, 'generate', side_effect=AssertionError('duplicate call')):
            repeated = reasoning.review(self.conn, self.sources, operation_key='test', current_write=True)
        self.assertEqual(report['run_id'], repeated['run_id'])

    def test_late_model_result_cannot_overwrite_new_world(self):
        def generate(*args, **kwargs):
            with main.safe_db() as other, atomic(other):
                other.execute("INSERT OR REPLACE INTO game_flags VALUES('changed','yes')")
            return json.dumps(self.proposal)
        with patch.object(reasoning.generation, 'generate', side_effect=generate), patch.object(reasoning, 'decide', side_effect=self.judge):
            with self.assertRaisesRegex(ValueError, 'World changed'):
                reasoning.review(self.conn, self.sources, operation_key='late')
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM state_reasoning_runs').fetchone()[0], 0)

    def test_model_request_for_history_gets_another_round(self):
        first = {'queries': [{'entity_uid': self.uid, 'state_key': 'wet'}]}
        with patch.object(reasoning.generation, 'generate', side_effect=[json.dumps(first), json.dumps(self.proposal)]) as model, \
                patch.object(reasoning, 'decide', side_effect=self.judge):
            report = reasoning.review(self.conn, self.sources, operation_key='query')
        self.assertEqual(report['status'], 'ready', report)
        self.assertIn('missing_expired_or_hidden', model.call_args_list[1].args[1])

    def test_snapshot_restore_and_legacy_save_clear_new_tables(self):
        report = self.review(current_write=True); self.commit(report)
        saved = world.snapshot(self.conn); self.conn.commit()
        with atomic(self.conn): world.restore(self.conn, saved)
        self.assertTrue(self.current('wet')['current']['value'])
        self.assertEqual(rules(self.conn)['wet_torch']['revision'], 1)
        legacy = {k: v for k, v in BASE.items() if k not in TABLES}
        with atomic(self.conn): world.restore(self.conn, legacy)
        for table in TABLES:
            self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM '+table).fetchone()[0], 0, table)

    def test_expansion_and_real_branch_commit_use_the_review(self):
        parent = main.create_node(main.NodeCreateRequest(name='庭院', summary='', content='开始下雨。'))['id']
        branch = {'text': '观察', 'node_name': '雨中', 'node_content': self.text}
        with atomic(self.conn):
            result = agent._post_process_dynamic_result(self.conn, {'branches': [branch]}, '庭院', '观察火把', parent)
        node = result[0][0]['next_node_id']
        proposal = deepcopy(self.proposal)
        for ob in proposal['observations']: ob['evidence'][0]['source_id'] = 'candidate:'+str(node)
        for rule in proposal['rules']: rule['evidence'][0]['source_id'] = 'candidate:'+str(node)
        with patch.object(agent, '_call_ai', return_value=self.text), \
                patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), \
                patch.object(reasoning, 'decide', side_effect=self.judge):
            response = agent.expand_branch_content(agent.ExpandBranchRequest(node_id=node))
        self.assertEqual(response['status'], 'success', response)
        self.assertFalse(self.current('wet')['current']['known'])
        from engine import apply_branch
        committed = apply_branch(self.conn, node)
        self.assertEqual(committed['state_reasoning']['status'], 'committed')
        self.assertTrue(self.current('wet')['current']['value'])
        self.assertEqual(apply_branch(self.conn, node)['status'], 'already_applied')

    def test_admin_api_query_and_event_interpretation(self):
        from state_api import analyze, commit, query_state, AnalyzeRequest, CommitRequest, QueryRequest
        with atomic(self.conn): event = world.record_event(self.conn, 'test_source', self.text)
        event_uid = self.conn.execute('SELECT event_uid FROM world_events WHERE id=?', (event,)).fetchone()[0]
        proposal = deepcopy(self.proposal)
        for ob in proposal['observations']: ob['evidence'][0]['source_id'] = 'event:'+event_uid
        for rule in proposal['rules']: rule['evidence'][0]['source_id'] = 'event:'+event_uid
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), patch.object(reasoning, 'decide', side_effect=self.judge):
            report = analyze(AnalyzeRequest(event_id=event, operation_key='api', current_write=True))
        self.assertEqual(report['status'], 'ready', report)
        response = commit(CommitRequest(run_id=report['run_id'], expected_token=report['state_token'], operation_key='api'))
        self.assertEqual(response['status'], 'committed', response)
        response = query_state(QueryRequest(query={'entity_uid': self.uid, 'state_key': 'wet'}))
        self.assertTrue(response['state']['current']['value'])

    def test_retrieved_history_can_be_cited_and_is_visible_to_judge(self):
        event, _ = self.commit(self.review(current_write=False))
        uid = self.conn.execute('SELECT event_uid FROM world_events WHERE id=?', (event,)).fetchone()[0]
        proposal = self.proposal_for('event:'+uid)
        first = {'queries': [{'entity_uid': self.uid, 'state_key': 'wet'}]}
        with patch.object(reasoning.generation, 'generate', side_effect=[json.dumps(first), json.dumps(proposal)]), \
                patch.object(reasoning, 'decide', side_effect=self.judge) as judge:
            report = reasoning.review(self.conn, [reasoning.source('text:later', '回忆那支火把。')], operation_key='recall')
        self.assertEqual(report['status'], 'ready', report)
        self.assertTrue(judge.call_args.args[0]['query_results'][0]['history'])
        self.assertIn('event:'+uid, [s['source_id'] for s in judge.call_args.args[0]['sources']])

    def test_revoked_event_invalidates_state_history_and_rule(self):
        event, _ = self.commit(self.review(current_write=True))
        with atomic(self.conn):
            self.conn.execute('UPDATE world_events SET valid=0 WHERE id=?', (event,))
            world.refresh_wiki(self.conn)
        self.assertFalse(self.current('wet')['current']['known'])
        self.assertEqual(self.current('wet')['history'], [])
        self.assertFalse(rules(self.conn))
        self.assertFalse(self.conn.execute("SELECT 1 FROM wiki_pages WHERE page_key='state_rule/wet_torch'").fetchone())

    def test_document_interpretation_and_edited_evidence_invalidation(self):
        from encyclopedia_api import SourceEdit, create_source, update_source
        from state_api import AnalyzeRequest, CommitRequest, analyze, commit
        key = create_source(SourceEdit(title='火把手记', content=self.text))['page_key']
        proposal = self.proposal_for('source:'+key)
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), patch.object(reasoning, 'decide', side_effect=self.judge):
            report = analyze(AnalyzeRequest(source_key=key, operation_key='document'))
        self.assertEqual(report['status'], 'ready', report)
        commit(CommitRequest(run_id=report['run_id'], operation_key='doc', expected_token=report['state_token']))
        self.assertTrue(self.current('wet')['history'])
        revision = self.conn.execute('SELECT revision_uid FROM knowledge_sources WHERE source_key=?', (key,)).fetchone()[0]
        update_source(key, SourceEdit(title='火把手记', content='这份旧记录已被更正。', expected_revision=revision))
        self.assertEqual(self.current('wet')['history'], [])
        self.assertFalse(self.conn.execute("SELECT 1 FROM wiki_pages WHERE page_key LIKE 'state_observation/%'").fetchone())

    def test_team_context_cannot_use_other_team_states_or_rules(self):
        report = self.review(current_write=True, timeline_id=1)
        with atomic(self.conn):
            event = world.record_event(self.conn, 'test', self.text, timeline_id=1)
            reasoning.commit_review(self.conn, report['run_id'], event)
        spec = {'entity_uid': self.uid, 'state_key': 'wet'}
        self.assertTrue(query(self.conn, spec, timeline_id=1)['current']['known'])
        self.assertFalse(query(self.conn, spec, timeline_id=2)['current']['known'])
        self.assertFalse(rules(self.conn, timeline_id=2))
        import trigger
        leaf = {'type': 'state_rule', 'value': {'key': 'wet_torch'}}
        self.assertIs(trigger._eval_tree_3val(leaf, 0, [], '', {}, conn=self.conn, timeline_id=1), True)
        self.assertIs(trigger._eval_tree_3val(leaf, 0, [], '', {}, conn=self.conn, timeline_id=2), trigger._MAYBE)
        legacy_leaf = {'type': 'entity_state', 'value': {'entity_uid': self.uid, 'state_key': 'wet', 'value': True}}
        self.assertIs(trigger._eval_tree_3val(legacy_leaf, 0, [], '', {}, conn=self.conn, timeline_id=2), trigger._MAYBE)
        unavailable = self.review(operation_key='other-team', current_write=True, timeline_id=2)
        self.assertEqual(unavailable['status'], 'needs_review')
        self.assertIn('new scoped key', unavailable['feedback'])

    def test_composable_numeric_effects_use_ordered_provisional_state(self):
        proposal = {'definitions': [{'key': 'heat', 'display_name': '热量', 'description': '累积热量', 'value_type': 'integer'}],
                    'observations': [{'id': 'start', 'kind': 'fact', 'effect': {'entity_uid': self.uid, 'state_key': 'heat', 'value': 2}, 'evidence': self.evidence}],
                    'rules': [{'key': 'heat_up', 'description': '本轮加热增加热量', 'condition': {'op': 'eq', 'query': {'entity_uid': self.uid, 'state_key': 'heat'}, 'value': 2},
                               'effects': [{'entity_uid': self.uid, 'state_key': 'heat', 'op': 'add', 'value': 3}], 'evidence': self.evidence}]}
        report = self.review(proposal, current_write=True)
        self.assertEqual(report['status'], 'ready', report)
        self.commit(report)
        self.assertEqual(self.current('heat')['current']['value'], 5)

    def test_semantic_leaves_are_requested_when_observations_change_condition(self):
        with atomic(self.conn):
            event = world.record_event(self.conn, 'before', '火把最初干燥。')
            world.apply_state_changes(self.conn, [self.proposal['definitions'][0]],
                                      [{'entity_uid': self.uid, 'state_key': 'wet', 'value': False}], event)
        proposal = deepcopy(self.proposal)
        proposal['rules'][0]['condition'] = {'op': 'and', 'args': [proposal['rules'][0]['condition'],
            {'op': 'semantic', 'id': 'damage', 'question': '本轮雨水是否影响火把？'}]}
        report = self.review(proposal, current_write=True)
        self.assertEqual(report['status'], 'ready', report)
        self.assertIn('semantic:damage', report['decisions'])
        self.commit(report)
        self.assertFalse(self.current('ignitable')['current']['value'])

    def test_persistent_rule_revision_and_revocation_do_not_resurrect_old_rule(self):
        self.commit(self.review(current_write=True))
        proposal = deepcopy(self.proposal)
        proposal['observations'] = []
        proposal['rules'][0]['expected_revision'] = 1
        proposal['rules'][0]['effects'][0]['value'] = True
        report = self.review(proposal, operation_key='revision', current_write=True)
        event, _ = self.commit(report)
        self.assertEqual(rules(self.conn)['wet_torch']['revision'], 2)
        with atomic(self.conn): self.conn.execute('UPDATE world_events SET valid=0 WHERE id=?', (event,))
        self.assertNotIn('wet_torch', rules(self.conn))

    def test_failed_provider_is_recorded_without_repeated_requests(self):
        from providers import ProviderError
        with patch.object(reasoning.generation, 'generate', side_effect=ProviderError('timeout', 'test')) as model:
            report = reasoning.review(self.conn, self.sources, operation_key='timeout')
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['provider_error'], 'timeout')
        self.assertEqual(model.call_count, 1)

    def test_input_budget_stops_model_io(self):
        with patch.dict(os.environ, {'STATE_REASONING_MAX_INPUT_CHARS': '1000'}), \
                patch.object(reasoning.generation, 'generate') as model:
            report = reasoning.review(self.conn, self.sources, operation_key='budget')
        self.assertEqual(report['status'], 'needs_review')
        self.assertIn('budget', report['feedback'])
        model.assert_not_called()

    def test_question_budget_rejects_oversized_proposal_before_judge(self):
        with patch.dict(os.environ, {'STATE_REASONING_MAX_QUESTIONS': '1'}), \
                patch.object(reasoning.generation, 'generate', return_value=json.dumps(self.proposal)), \
                patch.object(reasoning, 'decide') as judge:
            report = reasoning.review(self.conn, self.sources, operation_key='questions')
        self.assertEqual(report['status'], 'needs_review')
        self.assertIn('Too many decision questions', report['feedback'])
        judge.assert_not_called()

    def test_competing_review_returns_the_stored_run_instead_of_an_orphan_id(self):
        stored = []
        def simultaneous(*args, **kwargs):
            with patch.object(reasoning.generation, 'generate', return_value=json.dumps(self.proposal)):
                stored.append(reasoning.review(self.conn, self.sources, operation_key='concurrent'))
            return json.dumps(self.proposal)
        with patch.object(reasoning.generation, 'generate', side_effect=simultaneous), patch.object(reasoning, 'decide', side_effect=self.judge):
            report = reasoning.review(self.conn, self.sources, operation_key='concurrent')
        self.assertEqual(report['run_id'], stored[0]['run_id'])
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM state_reasoning_runs').fetchone()[0], 1)

    def test_judge_acceptance_cannot_reverse_an_explicit_selected_effect(self):
        report = self.review(selected_outcomes={'state_definitions': [self.proposal['definitions'][0]],
                                               'state_changes': [{'entity_uid': self.uid, 'state_key': 'wet', 'value': False}]})
        self.assertEqual(report['status'], 'needs_review')
        self.assertIn('contradicts', report['feedback'])

    def test_repeated_selected_fact_preserves_its_existing_visibility(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'] = []
        selected = {'state_definitions': proposal['definitions'][:1],
                    'state_changes': [{'entity_uid': self.uid, 'state_key': 'wet', 'value': True, 'visibility': 'public'}]}
        report = self.review(proposal, selected_outcomes=selected, current_write=True)
        self.assertEqual(report['status'], 'ready', report)
        self.assertEqual(report['changes'], [])
        with atomic(self.conn):
            event = world.record_event(self.conn, 'test', self.text)
            world.apply_state_changes(self.conn, selected['state_definitions'], selected['state_changes'], event)
            reasoning.commit_review(self.conn, report['run_id'], event)
        self.assertTrue(self.current('wet', 'public')['current']['value'])

    def test_historical_rule_cannot_borrow_todays_precondition(self):
        self.commit(self.review(current_write=True))
        proposal = {'use_rules': ['wet_torch']}
        report = self.review(proposal, operation_key='old-story', current_write=False)
        self.assertEqual(report['status'], 'ready', report)
        self.assertEqual(report['changes'], [])
        self.assertIsNone(report['trace'][0]['value'])

    def test_commit_failure_rolls_back_event_and_all_state_changes(self):
        report = self.review(current_write=True)
        before = world.state_token(self.conn)
        original = world.apply_state_changes
        def fail_after_write(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError('simulated persistence failure')
        with patch.object(world, 'apply_state_changes', side_effect=fail_after_write):
            with self.assertRaisesRegex(RuntimeError, 'persistence'):
                self.commit(report)
        self.assertEqual(world.state_token(self.conn), before)
        self.assertEqual(self.conn.execute('SELECT status FROM state_reasoning_runs WHERE uid=?', (report['run_id'],)).fetchone()[0], 'ready')

    def test_current_state_can_expire_without_becoming_false(self):
        proposal = deepcopy(self.proposal)
        proposal['rules'] = []
        proposal['observations'][0]['effect']['expires_at_tick'] = snapshot(self.conn)['tick'] + 1
        self.commit(self.review(proposal, current_write=True))
        with atomic(self.conn): self.conn.execute("UPDATE system_state SET value=CAST(value AS INTEGER)+1 WHERE key='game_tick'")
        self.assertFalse(self.current('wet')['current']['known'])
        self.assertTrue(self.current('wet')['history'])

    def test_state_projection_budget_omits_values_but_allows_direct_query(self):
        from state_query import model_context, read
        self.commit(self.review(current_write=True))
        state = snapshot(self.conn)
        focused = model_context(state, '远方的城堡')
        self.assertEqual(focused['states'], [])
        self.assertGreater(focused['omitted_state_count'], 0)
        self.assertTrue(read(state, {'entity_uid': self.uid, 'state_key': 'wet'})['known'])

    def test_preset_scene_commit_and_background_event_indexing(self):
        from scene_service import commit_scene, SceneCommitRequest
        node = main.create_node(main.NodeCreateRequest(name='雨中', summary='', content=self.text))['id']
        proposal = self.proposal_for('scene:'+str(node))
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), patch.object(reasoning, 'decide', side_effect=self.judge):
            result = commit_scene(self.conn, SceneCommitRequest(node_id=node, operation_key='scene'))
        self.assertEqual(result['state_reasoning']['status'], 'committed')
        with patch.object(reasoning.generation, 'generate', side_effect=AssertionError('duplicate call')):
            self.assertEqual(commit_scene(self.conn, SceneCommitRequest(node_id=node, operation_key='scene'))['status'], 'already_applied')
        with atomic(self.conn):
            event = world.record_event(self.conn, 'scene_committed', self.text)
        uid = self.conn.execute('SELECT event_uid FROM world_events WHERE id=?', (event,)).fetchone()[0]
        proposal = self.proposal_for('event:'+uid)
        proposal['rules'] = []
        with patch.object(reasoning.generation, 'generate', return_value=json.dumps(proposal)), patch.object(reasoning, 'decide', side_effect=self.judge):
            self.assertTrue(reasoning.run_one(main.DB_FILE))
        job = self.conn.execute('SELECT * FROM state_reasoning_jobs WHERE event_id=?', (event,)).fetchone()
        self.assertEqual(job['status'], 'done', dict(job))
        self.assertEqual(self.current('wet')['current']['source_event_id'], result['event_id'])

    def test_foreground_preemption_requeues_with_a_finite_attempt_limit(self):
        from background_generation import Deferred
        with atomic(self.conn): event = world.record_event(self.conn, 'scene_committed', self.text)
        with patch.dict(os.environ, {'STATE_REASONING_JOB_ATTEMPTS': '3'}), \
                patch.object(reasoning.generation, 'generate', side_effect=Deferred('foreground')):
            for expected in ('pending', 'pending', 'failed'):
                self.assertTrue(reasoning.run_one(main.DB_FILE))
                row = self.conn.execute('SELECT * FROM state_reasoning_jobs WHERE event_id=?', (event,)).fetchone()
                self.assertEqual(row['status'], expected)
            self.assertFalse(reasoning.run_one(main.DB_FILE))
        self.assertEqual(row['attempts'], 3)


if __name__ == '__main__': unittest.main()
