from inference_fixtures import summary_json, prepare_first
"""Tolerant draft identities and prose must agree across JSON, SSE and committed facts."""
import json
import hashlib
import unittest
from unittest.mock import patch

import test_world as h
from agent_operations import sse
from engine import normalize_branch_references, UndeclaredEntity
from model_output import prose_renderer, prose_stream


class ModelOutputTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    char = h.WorldTests.char
    node = h.WorldTests.node

    def generate(self, branch, *, stream=False, timeline=None, action_type='mixed'):
        raw = summary_json({'branches': [{'text': '交谈', 'node_name': '回应',
                                     'node_content': 'ETH女生向player点头。', **branch}]}, ensure_ascii=False)
        with patch.object(h.agent, '_call_ai', return_value=raw) as call, patch.object(
                h.agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=raw)])):
            response = self.client.post('/api/ai/dynamic-options' + ('/stream' if stream else ''), json={
                'current_node_id': self.node(), 'player_action': '交谈', 'timeline_id': timeline, 'action_type': action_type})
        self.assertEqual(response.status_code, 200, response.text)
        data = ([json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')][-1]['data']
                if stream else response.json())
        self.assertEqual(data['status'], 'success', data)
        self.assertEqual(call.call_count, 0 if stream else 1)
        data = prepare_first(self.client, data, timeline)
        option = data['new_options'][0]
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',
                                         (option['next_node_id'],)).fetchone()[0])
        return option, fx

    def test_player_placeholder_maps_to_single_pc_and_never_creates_a_player_npc(self):
        pc = self.char('林舟')
        for stream in (False, True):
            for action_type in ('mixed', 'dialogue'):
                with self.subTest(stream=stream, action_type=action_type):
                    effects = ({'san_delta': {'entity_uid': 'player', 'delta': -5}} if action_type == 'dialogue'
                               else {'stat_changes': [{'entity_uid': 'PLAYER', 'san_delta': -5}]})
                    option, fx = self.generate(effects, stream=stream, action_type=action_type)
                    self.assertEqual(fx['stat_changes'][0]['entity_uid'], pc['entity_uid'])
                    self.assertIn('林舟', option['node_content'])
                    self.assertNotIn('player', option['node_content'])
                    self.assertEqual(fx['new_entities'], [])

    def test_player_is_scoped_to_team_and_ambiguous_players_defer_changes(self):
        a, b = self.char('甲'), self.char('乙')
        option, fx = self.generate({'stat_changes': [{'entity_uid': 'player', 'san_delta': -10}]})
        self.assertEqual(fx['stat_changes'], [])
        self.assertEqual(len(fx['deferred_effects']), 1)
        self.assertIn('队伍', option['node_content'])
        team = self.client.post('/api/timelines', json={'label': '乙队', 'char_ids': str(b['id'])}).json()['id']
        _, fx = self.generate({'stat_changes': [{'entity_uid': 'player', 'san_delta': -10}]}, timeline=team)
        self.assertEqual(fx['stat_changes'][0]['entity_uid'], b['entity_uid'])
        _, fx = self.generate({'stat_changes': [{'entity_uid': 'player', 'san_delta': -10}]})
        self.assertEqual(fx['stat_changes'][0]['entity_uid'], a['entity_uid'])

    def test_eth_label_without_declaration_gets_reviewed_ref_and_commits_memory(self):
        option, fx = self.generate({'emotion_deltas': [{'entity_uid': 'ETH女生', 'trust': 5}],
                                   'npc_memories': [{'entity_uid': 'ETH女生', 'memory': 'player向我问路'}]},
                                  action_type='dialogue')
        declaration = fx['new_entities'][0]
        self.assertEqual(declaration['name'], 'ETH女生')
        self.assertEqual(fx['npc_memories'][0]['entity_uid'], declaration['ref'])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0], 0)
        node = option['next_node_id']
        with patch.object(h.agent, '_call_ai', return_value='ETH女生向player点头。'):
            expanded = self.client.post('/api/ai/expand-branch', json={'node_id': node})
        self.assertEqual(expanded.json()['content'], 'ETH女生向你点头。')
        response = self.client.post('/api/game/commit-scene', json={'node_id': node, 'operation_key': 'eth-scene'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.conn.execute('SELECT name FROM characters').fetchone()[0], 'ETH女生')
        self.assertEqual(self.conn.execute('SELECT content FROM entity_memories').fetchone()[0], '你向我问路')

    def test_missing_declared_ref_is_filled_and_name_resolves(self):
        _, fx = self.generate({'new_entities': [{'name': 'ETH女生', 'entity_type': 'npc'}],
                              'npc_memories': [{'npc_name': 'ETH女生', 'memory': '有人问路'}]})
        self.assertEqual(len(fx['new_entities']), 1)
        self.assertEqual(fx['npc_memories'][0]['entity_uid'], fx['new_entities'][0]['ref'])

    def test_player_declaration_is_an_existing_player_reference_not_a_new_npc(self):
        pc = self.char('林舟')
        _, fx = self.generate({'npc': {'ref': 'new_player', 'name': 'player'},
                              'stat_changes': [{'entity_uid': 'new_player', 'san_delta': -3}]})
        self.assertIsNone(fx['npc'])
        self.assertEqual(fx['stat_changes'][0]['entity_uid'], pc['entity_uid'])
        self.assertEqual(fx['stat_changes'][0]['char_name'], '林舟')
        self.assertEqual(fx['new_entities'], [])

    def test_empty_diagnostics_preserve_existing_candidate_seals(self):
        import npc_review
        fx = {'npc': None, 'skeleton': '旧候选正文'}
        old = hashlib.sha256(h.world.encode({key: fx.get(key) for key in npc_review.EFFECT_KEYS}).encode()).hexdigest()
        self.assertEqual(npc_review.fingerprint(fx), old)
        fx.update(deferred_effects=[], reference_warnings=[])
        self.assertEqual(npc_review.fingerprint(fx), old)
        fx['deferred_effects'].append({'field': 'npc_memories', 'effect': {'entity_uid': 'unknown'}})
        self.assertNotEqual(npc_review.fingerprint(fx), old)

    def test_normalization_preserves_known_effects_and_defers_entire_unknown_relationship(self):
        pc = self.char('林舟')
        option, fx = self.generate({'stat_changes': [{'entity_uid': ' 林舟 ', 'san_delta': -3}],
            'state_changes': [{'entity_uid': pc['entity_uid'], 'target_uid': 'unknown_person',
                               'state_key': 'trusts', 'value': True}]})
        self.assertEqual(fx['stat_changes'][0]['entity_uid'], pc['entity_uid'])
        self.assertEqual(fx['state_changes'], [])
        self.assertEqual(fx['deferred_effects'][0]['effect']['target_uid'], 'unknown_person')
        self.assertEqual(option['deferred_effects'], fx['deferred_effects'])
        with self.assertRaises(UndeclaredEntity):
            normalize_branch_references(self.conn, {'npc_memories': [{'entity_uid': 'unknown_person'}]})

    def test_split_stream_identifiers_are_never_emitted_and_saved_text_matches(self):
        pc = self.char('林舟')
        option, _ = self.generate({})
        raw = f"player抬头。{pc['entity_uid']}回答new_npc_001。"
        chunks = ['pla', 'yer抬头。', pc['entity_uid'][:5], pc['entity_uid'][5:] + '回答new_', 'npc_001。']
        lines = [sse('text', content=c) for c in chunks] + [sse('done', full_text=raw)]
        with patch.object(h.agent, '_stream_ai_sse', return_value=iter(lines)):
            response = self.client.post('/api/ai/expand-branch/stream', json={'node_id': option['next_node_id']})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        text = ''.join(e['content'] for e in events if e['type'] == 'text')
        self.assertEqual(text, '林舟抬头。林舟回答对方。')
        self.assertEqual(events[-1]['full_text'], text)
        stored = self.conn.execute('SELECT expanded_content FROM nodes WHERE id=?', (option['next_node_id'],)).fetchone()[0]
        self.assertEqual(stored, text)

    def test_renderer_respects_token_boundaries_and_preserves_normal_english(self):
        self.char('林舟')
        render = prose_renderer(self.conn)
        self.assertEqual(render('multiplayer playerID PLAYER player [entity_uid=missing]'),
                         'multiplayer 林舟 林舟 林舟 对方')
        events = [json.loads(line[6:]) for line in prose_stream(
            [sse('text', content='pla'), sse('text', content='yer'), sse('done', full_text='player')], render)]
        self.assertEqual(events, [{'type': 'text', 'content': '林舟'}, {'type': 'done', 'full_text': '林舟'}])


if __name__ == '__main__':
    unittest.main()
