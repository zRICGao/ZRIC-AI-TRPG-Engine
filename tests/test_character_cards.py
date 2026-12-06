"""Cards through production APIs: isolation, lifecycle, identity and generation recovery."""
import copy
import json
import uuid
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_world as h
from database import atomic
import character_cards as cards
from character_profiles import read_profile, profile_text


class CharacterCardTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    node = h.WorldTests.node
    char = h.WorldTests.char

    def key(self):
        return uuid.uuid4().hex

    def token(self):
        return h.world.state_token(self.conn)

    def card(self, **profile):
        response = self.client.post('/api/character-cards', json={'name': '医生', 'profile': profile, 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['card']

    def admit(self, card, **values):
        body = dict(name=card['name'], card_revision=card['revision'], expected_token=self.token(), operation_key=self.key(), **values)
        response = self.client.post(f"/api/character-cards/{card['id']}/instantiate", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json(), body

    def profile(self, uid):
        response = self.client.get(f'/api/characters/{uid}/profile')
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def stage(self, uid, profile, current=None):
        current = current or self.profile(uid)
        response = self.client.put(f'/api/characters/{uid}/profile', json={'profile': profile, 'expected_revision': current['revision'], 'expected_draft_revision': (current['draft'] or {}).get('revision', 0)})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def generate(self, effects=None):
        node = self.node()
        branch = {'text': '交谈', 'node_name': '遇见', 'node_content': '医生与队伍交谈。', **(effects or {})}
        body = {'current_node_id': node, 'player_action': '与医生交谈', 'action_type': 'mixed', 'operation_key': self.key()}
        with patch.object(h.agent, '_call_ai', return_value=json.dumps({'branches': [branch, {'text': '等待', 'node_name': '观察', 'node_content': '队伍在等待。'}]})):
            response = self.client.post('/api/ai/dynamic-options', json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['status'], 'success', response.text)
        return response.json()['new_options'], body

    def test_library_round_trip_no_world_change_or_model_calls(self):
        token = self.token()
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('card operations are offline')):
            card = self.card(core='谨慎', gm_notes='主持备注', custom=[{'title': '偏好', 'content': '清茶'}])
            exported = self.client.get(f"/api/character-cards/{card['id']}/export").json()
            self.assertNotIn('id', exported)
            self.assertNotIn('entity_uid', exported)
            imported = self.client.post('/api/character-cards/import', json={'document': exported, 'preview': False, 'operation_key': self.key()}).json()['card']
            self.assertNotEqual(card['id'], imported['id'])
            self.assertEqual(card['profile'], imported['profile'])
            self.assertEqual(token, self.token())

    def test_minimal_card_admission_replay_and_duplicate_names(self):
        card = self.card()
        first, body = self.admit(card)
        replay = self.client.post(f"/api/character-cards/{card['id']}/instantiate", json=body)
        self.assertEqual(first, replay.json())
        second, _ = self.admit(card)
        self.assertNotEqual(first['entity_uid'], second['entity_uid'])
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM map_rooms').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM characters').fetchone()[0], 2)

    def test_instance_survives_template_edit_and_delete(self):
        card = self.card(core='原始性格')
        instance, body = self.admit(card)
        update = self.client.put(f"/api/character-cards/{card['id']}", json={'name': '新版模板', 'profile': {'core': '新性格'}, 'expected_revision': card['revision'], 'operation_key': self.key()})
        self.assertEqual(update.status_code, 200)
        self.assertEqual(read_profile(self.conn, instance['entity_uid'])['core'], '原始性格')
        response = self.client.request('DELETE', f"/api/character-cards/{card['id']}", json={'expected_revision': update.json()['card']['revision'], 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.post(f"/api/character-cards/{card['id']}/instantiate", json=body).json(), instance)

    def test_profile_staging_does_not_stale_candidates_and_apply_requires_idle(self):
        card = self.card(core='旧设定')
        instance, _ = self.admit(card)
        uid = instance['entity_uid']
        options, _ = self.generate()
        token = self.token()
        original = self.profile(uid)
        staged = self.stage(uid, {'core': '新设定'}, original)
        self.assertEqual(token, self.token())
        self.assertIn('旧设定', profile_text(self.conn, uid))
        apply = {'expected_revision': original['revision'], 'expected_draft_revision': staged['draft_revision'], 'expected_token': token, 'operation_key': self.key()}
        self.assertEqual(self.client.post(f'/api/characters/{uid}/profile/apply', json=apply).status_code, 409)
        cancelled = self.client.post('/api/ai/candidates/cancel', json={'expected_token': token, 'operation_key': self.key()})
        self.assertEqual(cancelled.status_code, 200, cancelled.text)
        self.assertEqual(self.token(), token)
        done = self.client.post(f'/api/characters/{uid}/profile/apply', json=apply)
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(done.json(), self.client.post(f'/api/characters/{uid}/profile/apply', json=apply).json())
        self.assertIn('新设定', profile_text(self.conn, uid))
        for option in options:
            self.assertIsNotNone(self.conn.execute('SELECT content FROM nodes WHERE id=?', (option['next_node_id'],)).fetchone())
            self.assertIsNone(self.conn.execute('SELECT 1 FROM pending_effects WHERE node_id=?', (option['next_node_id'],)).fetchone())

    def test_cancel_during_generation_rejects_late_summary(self):
        import summary_operations as operations
        import agent_operations as ops
        req = h.agent.DynamicActionRequest(current_node_id=self.node(), player_action='等待', action_type='mixed', operation_key=self.key())
        _, lease = operations.claim(req)
        preparation = ops.prepare_dynamic(req)
        preparation['_operation_id'] = lease
        response = self.client.post('/api/ai/candidates/cancel', json={'expected_token': self.token(), 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200)
        raw = json.dumps({'branches': [{'text': '等', 'node_name': '等', 'node_content': '继续等待。'}] * 2})
        with self.assertRaises(Exception):
            ops.finish_dynamic(req, preparation, raw)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM pending_effects').fetchone()[0], 0)
        with self.assertRaises(Exception):
            operations.claim(req)

    def test_pending_revision_rejects_stale_editor(self):
        instance, _ = self.admit(self.card())
        uid = instance['entity_uid']
        original = self.profile(uid)
        self.stage(uid, {'core': '先保存的内容'}, original)
        response = self.client.put(f'/api/characters/{uid}/profile', json={'profile': {'core': '旧页面'}, 'expected_revision': original['revision'], 'expected_draft_revision': 0})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.profile(uid)['draft']['profile']['core'], '先保存的内容')

    def test_legacy_editor_and_chat_share_updated_profile(self):
        char = self.char('医生', 'NPC')
        response = self.client.post(f"/api/game/character/{char['id']}", json={'hp': 100, 'san': 80, 'personality': '保持礼貌但拒绝泄露秘密'})
        self.assertEqual(response.status_code, 200, response.text)
        with patch('knowledge.retrieve', return_value=SimpleNamespace(text='')):
            context = h.agent.build_system_context(self.conn, '医生')
        self.assertIn('保持礼貌但拒绝泄露秘密', str(context))
        seen = []
        def stream(system, user, **kwargs):
            from agent_operations import sse
            seen.append(system)
            yield sse('done', full_text='这件事我不能透露。')
        with patch.object(h.agent, '_stream_ai_sse', side_effect=stream):
            reply = self.client.post('/api/ai/npc-chat/stream', json={'entity_uid': char['entity_uid'], 'player_message': '你好', 'operation_key': self.key()})
        self.assertEqual(reply.status_code, 200)
        self.assertIn('保持礼貌但拒绝泄露秘密', seen[0])

    def test_gm_notes_not_in_context_or_public_payload(self):
        instance, _ = self.admit(self.card(core='VISIBLE_MARKER', gm_notes='SECRET_MARKER'))
        with patch('knowledge.retrieve', return_value=SimpleNamespace(text='')):
            context = h.agent.build_system_context(self.conn, '医生')
        self.assertIn('VISIBLE_MARKER', str(context))
        self.assertNotIn('SECRET_MARKER', str(context))
        self.assertNotIn('SECRET_MARKER', self.client.get('/api/world-entities').text)
        self.assertNotIn('SECRET_MARKER', self.client.get('/api/game/state').text)
        self.assertNotIn('SECRET_MARKER', profile_text(self.conn, instance['entity_uid']))

    def test_growth_exports_only_selected_content(self):
        card = self.card(core='守信', gm_notes='不分享')
        instance, _ = self.admit(card)
        uid = instance['entity_uid']
        with atomic(self.conn):
            memory = self.conn.execute("INSERT INTO entity_memories(entity_uid,content,visibility) VALUES(?,?,'public')", (uid, '收到了药品')).lastrowid
        current = self.profile(uid)
        response = self.client.post(f'/api/characters/{uid}/export-card', json={'name': '成长的医生', 'expected_revision': current['revision'], 'fields': ['core'], 'memory_ids': [memory], 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200, response.text)
        new = response.json()['card']
        self.assertNotEqual(new['id'], card['id'])
        self.assertEqual(new['profile']['past_memories'], '收到了药品')
        self.assertEqual(new['profile']['gm_notes'], '')
        self.assertEqual(self.client.get(f"/api/character-cards/{card['id']}/export").json()['profile']['past_memories'], '')

    def test_restore_new_and_old_saves_isolates_profiles_but_keeps_library(self):
        card = self.card(core='原始设定')
        instance, _ = self.admit(card)
        uid = instance['entity_uid']
        self.stage(uid, {'core': '待应用的设定'})
        with atomic(self.conn):
            snapshot = h.world.snapshot(self.conn)
            h.world.restore(self.conn, h.BASE)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM character_profiles').fetchone()[0], 0)
        with atomic(self.conn):
            h.world.restore(self.conn, snapshot)
        self.assertEqual(self.profile(uid)['draft']['profile']['core'], '待应用的设定')
        legacy = copy.deepcopy(snapshot)
        for key in ('character_profiles', 'character_profile_drafts', 'character_operations'):
            legacy.pop(key, None)
        with atomic(self.conn):
            h.world.restore(self.conn, legacy)
        self.assertIsNone(self.profile(uid)['draft'])
        self.assertEqual(self.profile(uid)['profile']['core'], '原始设定')
        self.assertEqual(self.client.get(f"/api/character-cards/{card['id']}/export").status_code, 200)

    def test_presence_keeps_identity_and_memories(self):
        instance, _ = self.admit(self.card())
        uid = instance['entity_uid']
        for status in ('benched', 'active'):
            response = self.client.post(f'/api/characters/{uid}/presence', json={'status': status, 'expected_token': self.token(), 'operation_key': self.key()})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(self.conn.execute('SELECT entity_uid FROM characters').fetchone()[0], uid)

    def test_malformed_map_does_not_lose_text_in_text_mode(self):
        options, _ = self.generate({'map_actions': 'none'})
        self.assertEqual(len(options), 2)
        node = options[0]['next_node_id']
        self.assertTrue(options[0]['reference_warnings'])
        response = self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()})
        self.assertEqual(response.json()['status'], 'success', response.text)

    def test_missing_npc_name_is_reviewable_without_losing_other_candidates(self):
        options, _ = self.generate({'new_entities': [{'ref': 'visitor', 'entity_type': 'npc'}], 'npc_memories': [{'entity_uid': 'visitor', 'memory': '见过队伍'}]})
        node = options[0]['next_node_id']
        data = self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()}).json()
        self.assertEqual(data['status'], 'diagnostics_required')
        self.assertEqual(len(data['effects']), 2)
        response = self.client.post(f'/api/ai/candidates/{node}/diagnostics', json={'identity': data['identity'], 'choices': {str(e['index']): 'omit' for e in data['effects']}})
        self.assertEqual(response.status_code, 200, response.text)
        response = self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()})
        self.assertEqual(response.json()['status'], 'success', response.text)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM world_entities').fetchone()[0], 0)

    def test_duplicate_temporary_refs_quarantine_dependent_effects(self):
        options, _ = self.generate({'new_entities': [{'ref': 'same', 'name': '甲', 'entity_type': 'npc'}, {'ref': 'same', 'name': '乙', 'entity_type': 'npc'}], 'emotion_deltas': [{'entity_uid': 'same', 'trust': 5}]})
        self.assertEqual(len(options), 2)
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (options[0]['next_node_id'],)).fetchone()[0])
        self.assertEqual(fx['new_entities'], [])
        self.assertEqual(fx['emotion_deltas'], [])
        self.assertEqual(len(fx['deferred_effects']), 3)

    def test_new_endpoints_require_local_dm(self):
        from fastapi.testclient import TestClient
        self.assertTrue(self.client.get('/character_cards.html').status_code == 200)
        with patch('character_cards.is_local', return_value=False):
            self.assertEqual(self.client.get('/api/character-cards').status_code, 403)
            self.assertEqual(self.client.post('/api/game/character', json={'name': 'remote'}).status_code, 403)

    def test_invalid_import_does_not_change_library_or_world(self):
        token = self.token()
        count = len(self.client.get('/api/character-cards').json()['cards'])
        response = self.client.post('/api/character-cards/import', json={'document': {'format': 'apertus-character-card', 'schema_version': 99, 'name': 'bad'}, 'operation_key': self.key(), 'preview': False})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.token(), token)
        self.assertEqual(len(self.client.get('/api/character-cards').json()['cards']), count)

    def test_context_budget_preserves_stored_long_profile(self):
        instance, _ = self.admit(self.card(core='长' * 12000, background='背' * 20000))
        uid = instance['entity_uid']
        self.assertLessEqual(len(profile_text(self.conn, uid)), 6000)
        self.assertEqual(len(read_profile(self.conn, uid)['core']), 12000)
        with patch('knowledge.retrieve', return_value=SimpleNamespace(text='')):
            context = str(h.agent.build_system_context(self.conn, '医生'))
        self.assertLessEqual(context.count('长') + context.count('背'), 6000)

    def test_cancelled_expansion_cannot_save_late_prose(self):
        import agent_operations as operations
        import expansion_operations as leases
        options, _ = self.generate()
        node = options[0]['next_node_id']
        self.assertEqual(self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()}).status_code, 200)
        req = h.agent.ExpandBranchRequest(node_id=node)
        _, _, token, identity = operations.prepare_expansion(req)
        claim = leases.claim(req, token, identity)
        before = self.conn.execute('SELECT content,expanded_content FROM nodes WHERE id=?', (node,)).fetchone()
        response = self.client.post('/api/ai/candidates/cancel', json={'node_ids': [node], 'expected_token': token, 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200, response.text)
        with self.assertRaises(Exception):
            operations.save_expansion(req, '迟到的正文', token, identity, claim)
        self.assertEqual(tuple(before), tuple(self.conn.execute('SELECT content,expanded_content FROM nodes WHERE id=?', (node,)).fetchone()))
        self.assertIsNotNone(self.conn.execute('SELECT 1 FROM pending_effects WHERE node_id=?', (options[1]['next_node_id'],)).fetchone())

    def test_old_generation_lease_does_not_block_current_profile(self):
        import summary_operations as operations
        from character_profiles import busy_state
        req = h.agent.DynamicActionRequest(current_node_id=self.node(), player_action='等待', operation_key=self.key())
        _, lease = operations.claim(req)
        self.assertTrue(busy_state(self.conn)['busy'])
        with atomic(self.conn):
            self.conn.execute("UPDATE npc_generation_reviews SET epoch='previous-world' WHERE id=?", (lease[0],))
        self.assertFalse(busy_state(self.conn)['busy'])

    def test_omitted_effects_override_summary_in_expansion_context(self):
        effects = {'map_actions': None, 'deferred_effects': [
            {'field': 'map_actions', 'effect': '移动到未核实的地点', 'resolved': 'omit'},
            {'field': 'npc_memories', 'effect': {'memory': '已绑定项目'}, 'resolved': 'bind'}]}
        text, _ = h.agent._build_fx_context({'payload': json.dumps(effects)})
        self.assertIn('优先于原摘要', text)
        self.assertIn('保持原位置', text)
        self.assertNotIn('已绑定项目', text)
        self.assertNotIn('对象未确定', text)

    def test_profile_read_and_stage_do_not_create_world_facts(self):
        with atomic(self.conn):
            uid = h.world.create_entity(self.conn, name='独立人物', state_desc=h.world.encode({'desc': '旧背景'}))
        before = self.token()
        current = self.profile(uid)
        self.assertEqual(self.token(), before)
        self.stage(uid, {'core': '新性格'}, current)
        self.assertEqual(self.token(), before)

    def test_actual_save_api_reload_without_template_database(self):
        from pathlib import Path
        instance, _ = self.admit(self.card(core='已生效'))
        uid = instance['entity_uid']
        self.stage(uid, {'core': '待应用'})
        with atomic(self.conn):
            self.conn.execute("INSERT INTO entity_memories(entity_uid,content,visibility) VALUES(?,?,'public')", (uid, '同行经历'))
        with patch.object(h.main, 'CAMPAIGNS_DIR', str(Path(h._runtime.name) / 'saved-worlds')):
            saved = self.client.post('/api/game/export', json={'save_name': self.key()})
            self.assertEqual(saved.status_code, 200, saved.text)
            with atomic(self.conn):
                h.world.restore(self.conn, h.BASE)
            with patch.object(cards, '_library_file', str(Path(h._runtime.name) / 'absent-library' / 'character_cards.db')):
                loaded = self.client.post('/api/game/load', json={'filename': saved.json()['filename']})
                self.assertEqual(loaded.status_code, 200, loaded.text)
                current = self.profile(uid)
                self.assertEqual(current['profile']['core'], '已生效')
                self.assertEqual(current['draft']['profile']['core'], '待应用')
                self.assertEqual(current['memories'][0]['content'], '同行经历')


if __name__ == '__main__':
    unittest.main()
