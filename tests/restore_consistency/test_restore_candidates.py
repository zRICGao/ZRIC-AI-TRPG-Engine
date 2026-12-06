"""Root Chinese app: restored approvals, stale work and interaction confirmation.

Run in its own process: python tests/restore_consistency/test_restore_candidates.py
All worlds/saves are temporary. Only model IO is simulated.
"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation_support import Sandbox


class RestoreCandidatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Sandbox().__enter__()
        cls.addClassCleanup(cls.s.__exit__, None, None, None)

    def setUp(self):
        self.s.reset()
        self.enterContext(patch('providers.ApertusProvider.create', side_effect=AssertionError('Unexpected model IO')))
        self.character = self.s.post('/api/game/character', name='调查员', role='PC')
        self.parent = self.s.post('/api/game/node', name='大厅', summary='', content='队伍正在核对记录。')['id']
        self.request = dict(current_node_id=self.parent, player_action='核对记录', action_type='mixed', operation_key='summary')
        self.raw = json.dumps({'branches': [dict(text='核对', node_name='核对结果', node_content='队伍完成核对。',
            stat_changes=[dict(entity_uid=self.character['entity_uid'], hp_delta=-3)]),
            dict(text='等待', node_name='等待', node_content='队伍继续等待。')]})

    def draft(self, request=None, raw=None):
        with patch.object(self.s.agent, '_call_ai', return_value=raw or self.raw):
            return self.s.post('/api/ai/dynamic-options', **(request or self.request))['new_options'][0]['next_node_id']

    def prepare(self, node):
        return self.s.post('/api/ai/prepare-branch', node_id=node, operation_key='prepare')

    def expand(self, node):
        with patch.object(self.s.agent, '_call_ai', return_value='队伍已经完成核对。'):
            return self.s.post('/api/ai/expand-branch', node_id=node)

    def commit(self, node, **extra):
        return self.s.post('/api/game/commit-scene', node_id=node, operation_key='commit', **extra)

    def fx(self, node):
        return json.loads(self.s.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])

    def cycle(self):
        from campaigns import export_save, load_save
        saved = export_save(self.s.main.DB_FILE, self.s.main.CAMPAIGNS_DIR, 'restore-regression')
        load_save(self.s.main.DB_FILE, Path(self.s.main.__file__).parent, saved['filename'],
                  campaigns_dir=self.s.main.CAMPAIGNS_DIR)

    def assert_once(self, node):
        self.assertEqual(self.commit(node)['status'], 'success')
        self.assertEqual(self.commit(node)['status'], 'already_applied')
        self.assertEqual(self.s.conn.execute('SELECT hp FROM characters WHERE id=?', (self.character['id'],)).fetchone()[0], 97)
        self.assertEqual(self.s.conn.execute("SELECT count(*) FROM world_events WHERE kind='branch_committed'").fetchone()[0], 1)
        self.assertEqual(self.s.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0], 1)

    def test_expanded_candidate_survives_repeated_loads_without_model(self):
        node = self.draft(); self.prepare(node); self.expand(node)
        ids = {self.fx(node)['npc_review']['id']}
        for _ in range(3):
            self.cycle()
            identifier = self.fx(node)['npc_review']['id']
            self.assertNotIn(identifier, ids)
            ids.add(identifier)
            self.assertEqual(self.prepare(node)['phase'], 'EXPANDED')
            # No model patch: the global network guard proves the saved prose is reused.
            self.assertEqual(self.s.post('/api/ai/expand-branch', node_id=node)['content'], '队伍已经完成核对。')
        self.assert_once(node)

    def test_prepared_candidate_can_expand_after_load(self):
        node = self.draft(); self.prepare(node)
        self.cycle()
        self.assertEqual(self.prepare(node)['phase'], 'READY_TO_EXPAND')
        self.expand(node); self.assert_once(node)

    def test_unprepared_candidate_can_continue_after_load(self):
        node = self.draft()
        self.cycle()
        self.prepare(node); self.expand(node); self.assert_once(node)

    def test_commit_rollback_reselect_does_not_double_apply(self):
        node = self.draft(); self.prepare(node); self.expand(node)
        self.s.post('/api/game/checkpoint', from_node_id=self.parent)
        self.assert_once(node)
        self.s.post('/api/game/rollback')
        self.assertEqual(self.s.conn.execute('SELECT hp FROM characters WHERE id=?', (self.character['id'],)).fetchone()[0], 100)
        self.prepare(node)
        self.assertEqual(self.s.post('/api/ai/expand-branch', node_id=node)['content'], '队伍已经完成核对。')
        self.assert_once(node)

    def test_inflight_expansion_cannot_overwrite_or_release_new_lease(self):
        import agent_operations as ops
        import expansion_operations as leases
        from fastapi import HTTPException
        node = self.draft(); self.prepare(node)
        req = self.s.agent.ExpandBranchRequest(node_id=node)
        _, _, old_token, old_identity = ops.prepare_expansion(req)
        old_lease = leases.claim(req, old_token, old_identity)
        self.cycle()
        _, _, token, identity = ops.prepare_expansion(req)
        new_lease = leases.claim(req, token, identity)
        with self.assertRaises(HTTPException):
            ops.save_expansion(req, '迟到的旧正文', old_token, old_identity, old_lease)
        leases.release(old_lease)
        ops.save_expansion(req, '当前有效正文', token, identity, new_lease)
        leases.release(new_lease)
        self.assertEqual(self.fx(node)['expanded_content'], '当前有效正文')
        self.assert_once(node)

    def test_inflight_review_cannot_finish_after_restore(self):
        import selected_branches
        real = selected_branches.canonicalize
        node = self.draft()
        def restore_during_review(payload):
            self.cycle()
            real(payload)
        with patch.object(selected_branches, 'canonicalize', side_effect=restore_during_review):
            response = self.s.client.post('/api/ai/prepare-branch', json={'node_id':node,'operation_key':'old'})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.fx(node)['phase'], 'DRAFT_SUMMARY')
        self.prepare(node); self.expand(node); self.assert_once(node)

    def test_late_summary_cannot_add_candidates_after_restore(self):
        import agent_operations as ops
        import summary_operations as leases
        from fastapi import HTTPException
        req = self.s.agent.DynamicActionRequest(**self.request)
        _, claim = leases.claim(req)
        prep = ops.prepare_dynamic(req)
        prep['_operation_id'] = claim
        self.cycle()
        before = self.s.snapshot()
        with self.assertRaisesRegex(ValueError, '世界已更新'):
            ops.finish_dynamic(req, prep, self.raw)
        self.assertEqual(self.s.snapshot(), before)
        leases.release(claim)
        node = self.draft(); self.prepare(node); self.expand(node); self.assert_once(node)

    def test_stale_candidates_are_not_revived_by_load(self):
        from database import atomic
        for stage in ('draft', 'ready', 'expanded'):
            with self.subTest(stage=stage):
                node = self.draft(dict(self.request, operation_key=stage))
                if stage != 'draft': self.prepare(node)
                if stage == 'expanded': self.expand(node)
                with atomic(self.s.conn):
                    self.s.conn.execute('UPDATE characters SET hp=hp+1 WHERE id=?', (self.character['id'],))
                for _ in range(2):
                    self.cycle()
                    self.assertNotEqual(self.fx(node)['state_token'], self.s.world.state_token(self.s.conn))
                    for url, body in (('/api/ai/prepare-branch', {'operation_key':'prepare'}),
                                      ('/api/game/commit-scene', {'operation_key':'commit'})):
                        response = self.s.client.post(url, json=dict(node_id=node, **body))
                        self.assertEqual(response.status_code, 409, response.text)

    def test_interaction_confirmation_must_match_restored_candidate(self):
        from interactions import confirmation_key
        origin = self.s.post('/api/map/rooms', label='大厅')['id']
        target = self.s.post('/api/map/rooms', label='花园')['id']
        self.s.post('/api/map/edges', from_id=origin, to_id=target)
        response = self.s.client.post('/api/map/move', params={'room_id':origin,'expected_token':self.s.world.state_token(self.s.conn)})
        self.assertEqual(response.status_code, 200, response.text)
        self.s.post('/api/player/state', current_scene_id=self.parent)
        request = dict(self.request, interaction=dict(action='move', target_room_id=target, expected_token=self.s.world.state_token(self.s.conn)))
        raw = json.dumps({'branches':[dict(text='前往',node_name='花园',node_content='队伍抵达花园。',arrival='arrive'),
                                     dict(text='等待',node_name='大厅',node_content='队伍原地等待。',arrival='stay')]})
        node = self.draft(request, raw); self.prepare(node); self.expand(node)
        old_key = confirmation_key(self.s.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',(node,)).fetchone()[0])
        self.cycle()
        fx = self.fx(node)
        self.assertEqual(fx['interaction']['expected_token'], self.s.world.state_token(self.s.conn))
        self.prepare(node)
        response = self.s.client.post('/api/game/commit-scene', json=dict(node_id=node, operation_key='old', interaction_confirmation=old_key))
        self.assertEqual(response.status_code, 409, response.text)
        key = confirmation_key(self.s.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',(node,)).fetchone()[0])
        self.assertEqual(self.commit(node, interaction_confirmation=key)['status'], 'success')
        from spatial import current_room
        self.assertEqual(current_room(self.s.conn), target)

    def test_restored_npc_approval_keeps_bulk_confirmation_and_identity(self):
        from providers import DecisionResult
        branches = json.loads(self.raw)
        branches['branches'][0]['new_entities'] = [dict(ref=f'visitor{i}', name=f'访客{i}', entity_type='npc') for i in range(3)]
        node = self.draft(raw=json.dumps(branches))
        with patch('npc_review.evaluate', side_effect=lambda state, questions: {
                k: DecisionResult(value='create', status='ok', provider='test', evidence='独立人物') for k in questions}):
            self.prepare(node)
        self.expand(node)
        self.cycle()
        self.assertEqual(len(self.prepare(node)['npc_additions']), 3)
        response = self.s.client.post('/api/game/commit-scene', json=dict(node_id=node, operation_key='no-confirm'))
        self.assertEqual(response.status_code, 409, response.text)
        first = self.commit(node, confirm_npc_additions=True)
        second = self.commit(node, confirm_npc_additions=True)
        self.assertEqual(first['entity_references'], second['entity_references'])
        self.assertEqual(second['status'], 'already_applied')
        self.assertEqual(self.s.conn.execute('SELECT count(*) FROM characters').fetchone()[0], 4)

    def invalid_review(self, fault):
        from database import atomic
        node = self.draft(); self.prepare(node); self.expand(node)
        fx = self.fx(node)
        with atomic(self.s.conn):
            identifier = fx['npc_review']['id']
            if fault == 'missing':
                self.s.conn.execute('DELETE FROM npc_generation_reviews WHERE id=?', (identifier,))
            elif fault in ('epoch', 'state_token', 'status'):
                self.s.conn.execute(f"UPDATE npc_generation_reviews SET {fault}='invalid' WHERE id=?", (identifier,))
            elif fault == 'effects':
                fx['stat_changes'][0]['hp_delta'] = -5
                self.s.conn.execute('UPDATE pending_effects SET payload=? WHERE node_id=?', (json.dumps(fx), node))
            elif fault == 'prose':
                self.s.conn.execute("UPDATE nodes SET expanded_content='不匹配的正文' WHERE id=?", (node,))
            else:
                payload = json.loads(self.s.conn.execute('SELECT payload FROM npc_generation_reviews WHERE id=?', (identifier,)).fetchone()[0])
                payload['request'][fault] = 999999
                self.s.conn.execute('UPDATE npc_generation_reviews SET payload=? WHERE id=?', (json.dumps(payload), identifier))
        self.cycle()
        fresh = self.fx(node)
        self.assertEqual(fresh['phase'], 'DRAFT_SUMMARY')
        self.assertNotIn('npc_review', fresh)
        self.assertNotIn('expanded_content', fresh)
        response = self.s.client.post('/api/game/commit-scene', json=dict(node_id=node, operation_key='unapproved'))
        self.assertEqual(response.status_code, 409, response.text)
        self.prepare(node); self.expand(node)
        self.assertEqual(self.commit(node)['status'], 'success')
        self.assertEqual(self.s.conn.execute('SELECT hp FROM characters WHERE id=?',(self.character['id'],)).fetchone()[0],
                         95 if fault == 'effects' else 97)


for _fault in ('missing', 'epoch', 'state_token', 'status', 'effects', 'prose', 'timeline_id', 'current_node_id', 'node_id'):
    def test(self, fault=_fault):
        self.invalid_review(fault)
    setattr(RestoreCandidatesTests, f'test_invalid_{_fault}_requires_new_review', test)


if __name__ == '__main__':
    unittest.main(verbosity=2)
