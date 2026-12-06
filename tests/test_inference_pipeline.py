"""New summary/selection/stream/fact boundaries with real isolated handlers."""
import json
import unittest
from unittest.mock import patch
import test_world as h
import npc_review as nr
from agent_operations import sse
from database import atomic


class InferencePipelineTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    char = h.WorldTests.char
    node = h.WorldTests.node

    def generate(self, effects=None, **body):
        branch = {'text': '继续', 'node_name': '回应', 'node_content': '队伍观察环境，商量下一步行动。', **(effects or {})}
        raw = json.dumps({'branches': [branch, {'text': '等待', 'node_name': '暂候', 'node_content': '队伍留意周围的动静。'}]}, ensure_ascii=False)
        request = {'current_node_id': self.node(), 'player_action': '观察并商量', 'action_type': 'mixed', **body}
        with patch.object(h.agent, '_call_ai', return_value=raw) as call, \
                patch.object(nr, 'judge', side_effect=AssertionError('Summary must not review NPCs')), \
                patch('map_review.judge', side_effect=AssertionError('Summary must not review maps')):
            result = self.client.post('/api/ai/dynamic-options', json=request)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['status'], 'success', result.text)
        self.assertEqual(call.call_count, 1)
        return result.json(), request

    def prepare(self, node, timeline=None):
        return self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'timeline_id': timeline, 'operation_key': 'select-'+str(node)})

    def test_summary_never_generates_prose_or_reviews_unselected_npcs(self):
        result, _ = self.generate({'npc': {'ref': 'visitor', 'name': '来访者'}})
        self.assertEqual(len(result['new_options']), 2)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM npc_generation_reviews WHERE kind='branch'").fetchone()[0], 0)
        for option in result['new_options']:
            row = self.conn.execute('SELECT expanded_content,is_draft FROM nodes WHERE id=?', (option['next_node_id'],)).fetchone()
            self.assertFalse(row['expanded_content'])
            self.assertTrue(row['is_draft'])
        node = result['new_options'][0]['next_node_id']
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('No prose during preparation')):
            prepared = self.prepare(node)
            replay = self.prepare(node)
        self.assertEqual(prepared.json(), replay.json())
        self.assertEqual(prepared.json()['phase'], 'READY_TO_EXPAND')
        self.assertEqual(self.conn.execute("SELECT count(*) FROM npc_generation_reviews WHERE kind='branch'").fetchone()[0], 1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0], 0)

    def test_short_summary_contract_rejects_overlong_and_wrong_counts(self):
        node = self.node()
        for count, text in [(1, '短摘要'), (5, '短摘要'), (2, '长'*101)]:
            raw = json.dumps({'branches': [{'text': '继续', 'node_name': '结果', 'node_content': text} for _ in range(count)]})
            with patch.object(h.agent, '_call_ai', return_value=raw) as call:
                result = self.client.post('/api/ai/dynamic-options', json={'current_node_id': node, 'player_action': '继续', 'action_type': 'mixed'})
            self.assertEqual(result.json()['status'], 'error')
            self.assertEqual(call.call_count, 1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0], 0)

    def test_summary_operation_replay_does_not_regenerate(self):
        result, request = self.generate(operation_key='same-summary')
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('Replay must not generate')):
            replay = self.client.post('/api/ai/dynamic-options', json=request)
        self.assertEqual(result, replay.json())

    def test_selected_stream_is_only_fact_after_successful_commit(self):
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        self.assertEqual(self.prepare(node).json()['status'], 'success')
        before = h.world.state_token(self.conn)
        lines = [sse('text', content='队伍到达新的街区。'), sse('done', full_text='队伍到达新的街区。')]
        with patch.object(h.agent, '_stream_ai_sse', return_value=iter(lines)) as stream:
            response = self.client.post('/api/ai/expand-branch/stream', json={'node_id': node})
        self.assertIn('"expanded": true', response.text)
        self.assertEqual(stream.call_count, 1)
        self.assertEqual(h.world.state_token(self.conn), before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events').fetchone()[0], 0)
        committed = self.client.post('/api/game/commit-scene', json={'node_id': node, 'operation_key': 'commit-selected'})
        self.assertEqual(committed.status_code, 200, committed.text)
        self.assertEqual(self.conn.execute('SELECT content FROM world_events WHERE kind="branch_committed"').fetchone()[0], '队伍到达新的街区。')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM scene_locations').fetchone()[0], 0)

    def test_unprepared_or_wrong_squad_cannot_expand(self):
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        with patch.object(h.agent, '_stream_ai_sse', side_effect=AssertionError('No generation')):
            self.assertEqual(self.client.post('/api/ai/expand-branch/stream', json={'node_id': node}).status_code, 409)
        self.assertEqual(self.prepare(node, timeline=999).status_code, 409)

    def test_stream_failure_never_commits_partial_text(self):
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        self.prepare(node)
        with patch.object(h.agent, '_stream_ai_sse', return_value=iter([sse('text', content='未完成。'), sse('error', content='timeout')])):
            response = self.client.post('/api/ai/expand-branch/stream', json={'node_id': node})
        self.assertIn('error', response.text)
        self.assertFalse(self.conn.execute('SELECT expanded_content FROM nodes WHERE id=?', (node,)).fetchone()[0])
        self.assertEqual(self.client.post('/api/game/commit-scene', json={'node_id': node, 'operation_key': 'partial'}).status_code, 409)

    def test_empty_map_suppresses_phantom_movement_without_review(self):
        result, _ = self.generate({'map_actions': {'movement': {'target_room_id': 999}}})
        option = result['new_options'][0]
        self.assertTrue(option['reference_warnings'])
        with patch('map_review.judge', side_effect=AssertionError('No map review in text mode')):
            self.assertEqual(self.prepare(option['next_node_id']).json()['status'], 'success')

    def test_invalid_origin_uses_text_mode_without_binding_dangling_id(self):
        self.conn.execute("INSERT OR REPLACE INTO system_state VALUES('current_room_id','9999')")
        self.conn.commit()
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        self.assertEqual(self.prepare(node).json()['status'], 'success')
        with patch.object(h.agent, '_call_ai', return_value='队伍沿街前进。'):
            self.assertEqual(self.client.post('/api/ai/expand-branch', json={'node_id': node}).status_code, 200)
        committed = self.client.post('/api/game/commit-scene', json={'node_id': node, 'operation_key': 'unbound'})
        self.assertEqual(committed.status_code, 200, committed.text)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM scene_locations').fetchone()[0], 0)

    def test_world_change_invalidates_selected_preparation(self):
        result, _ = self.generate()
        self.char('后来的人')
        self.assertEqual(self.prepare(result['new_options'][0]['next_node_id']).status_code, 409)

    def test_existing_map_without_valid_origin_uses_text_space(self):
        from inference_contracts import spatial_context
        room = self.client.post('/api/map/rooms', json={'label': '已经登记的大厅'})
        self.assertEqual(room.status_code, 200, room.text)
        self.assertEqual(spatial_context(self.conn)['reason'], 'unbound_origin')
        self.conn.execute("INSERT OR REPLACE INTO system_state VALUES('current_room_id','9999')")
        self.conn.commit()
        self.assertEqual(spatial_context(self.conn)['reason'], 'invalid_origin')
        result, _ = self.generate({'map_actions': {'movement': {'target_room_id': room.json()['id']}}})
        node = result['new_options'][0]['next_node_id']
        with patch('map_review.judge', side_effect=AssertionError('Invalid origin is text mode')):
            self.assertEqual(self.prepare(node).json()['status'], 'success')

    def test_map_read_failure_is_retryable_not_text_space(self):
        import sqlite3
        from unittest.mock import Mock
        from fastapi import HTTPException
        from inference_contracts import spatial_context
        conn = Mock()
        conn.execute.side_effect = sqlite3.OperationalError('database is locked')
        with self.assertRaises(HTTPException) as raised:
            spatial_context(conn)
        self.assertEqual(raised.exception.status_code, 503)

    def test_same_room_and_empty_actions_skip_map_review(self):
        room = self.client.post('/api/map/rooms', json={'label': '大厅'}).json()['id']
        self.assertEqual(self.client.post(f'/api/map/move?room_id={room}' + '&expected_token=' + __import__('world').state_token(self.conn)).status_code, 200)
        result, _ = self.generate({'map_actions': {'movement': {'target_room_id': room}, 'new_room': None, 'reveal_room': {}}})
        with patch('map_review.judge', side_effect=AssertionError('No movement or substantive map action')):
            self.assertEqual(self.prepare(result['new_options'][0]['next_node_id']).json()['status'], 'success')

    def test_npc_omit_does_not_call_70b_rewrite(self):
        result, _ = self.generate({'npc': {'ref': 'visitor', 'name': '来访者'}, 'npc_memories': [{'entity_uid': 'visitor', 'memory': '记住'}]})
        from providers import DecisionResult
        with patch.object(nr, 'evaluate', side_effect=lambda state, qs: {k: DecisionResult(value='omit', status='ok', evidence='背景人物') for k in qs}), \
                patch.object(h.agent, '_call_ai', side_effect=AssertionError('No 70B repair')):
            prepared = self.prepare(result['new_options'][0]['next_node_id'])
        self.assertEqual(prepared.json()['status'], 'success', prepared.text)
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (prepared.json()['node_id'],)).fetchone()[0])
        self.assertIsNone(fx['npc'])
        self.assertEqual(fx['npc_memories'], [])
        self.assertEqual(fx['review_decisions'][0]['decision'], 'omit')

    def test_concurrent_summary_requests_generate_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        started, finish = Event(), Event()
        request = {'current_node_id': self.node(), 'player_action': '等待', 'action_type': 'mixed', 'operation_key': 'concurrent-summary'}
        raw = json.dumps({'branches': [{'text': '观察', 'node_name': '等待', 'node_content': '队伍等待。'}]*2})
        def model(*args, **kwargs):
            started.set()
            if not finish.wait(10):
                raise RuntimeError('Test synchronization failed')
            return raw
        with patch.object(h.agent, '_call_ai', side_effect=model) as call, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.client.post, '/api/ai/dynamic-options', json=request)
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.client.post('/api/ai/dynamic-options', json=request).status_code, 409)
            finally:
                finish.set()
            self.assertEqual(future.result().json()['status'], 'success')
            self.assertEqual(call.call_count, 1)

    def test_concurrent_expansion_and_replay_generate_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        started, finish = Event(), Event()
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        self.prepare(node)
        def model(*args, **kwargs):
            started.set()
            if not finish.wait(10):
                raise RuntimeError('Test synchronization failed')
            return '完整且唯一的扩写正文。'
        with patch.object(h.agent, '_call_ai', side_effect=model) as call, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.client.post, '/api/ai/expand-branch', json={'node_id': node})
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.client.post('/api/ai/expand-branch', json={'node_id': node}).status_code, 409)
            finally:
                finish.set()
            self.assertEqual(future.result().status_code, 200)
            self.assertEqual(call.call_count, 1)
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('No replay generation')):
            self.assertEqual(self.client.post('/api/ai/expand-branch', json={'node_id': node}).json()['content'], '完整且唯一的扩写正文。')

    def test_cancelled_stream_releases_lease_without_saving_or_facts(self):
        import agent_operations as ops
        from benchmark_inference import CapturedStream
        result, _ = self.generate()
        node = result['new_options'][0]['next_node_id']
        self.prepare(node)
        with patch.object(ops, 'StreamingResponse', CapturedStream), patch.object(h.agent, '_stream_ai_sse',
                return_value=iter([sse('text', content='临时文字。'), sse('done', full_text='完整正文。')])):
            response = ops.expand(h.agent.ExpandBranchRequest(node_id=node), stream=True)
            next(response.body_iterator)
            response.body_iterator.close()
        self.assertFalse(self.conn.execute('SELECT expanded_content FROM nodes WHERE id=?', (node,)).fetchone()[0])
        self.assertEqual(self.conn.execute("SELECT lease_until FROM npc_generation_reviews WHERE kind='expansion'").fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
