"""Location interactions through production APIs, using an isolated world."""
import json
import uuid
import unittest
from unittest.mock import patch

import test_world as h
from database import atomic
from spatial import current_room
import knowledge


class InteractionTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    char = h.WorldTests.char
    node = h.WorldTests.node

    def key(self):
        return uuid.uuid4().hex

    def token(self):
        return h.world.state_token(self.conn)

    def room(self, name, **values):
        r = self.client.post('/api/map/rooms', json={'label': name, **values})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()['id']

    def position(self, room, team=None):
        p = {'expected_token': self.token()}
        if room is not None: p['room_id'] = room
        if team is not None: p['timeline_id'] = team
        r = self.client.post('/api/map/move', params=p)
        self.assertEqual(r.status_code, 200, r.text)

    def locate(self, uid, room):
        entity = h.world.resolve_entity(self.conn, uid=uid)
        p = {'expected_token': self.token()}
        if room is not None: p['room_id'] = room
        r = self.client.put(f"/api/world-entities/{entity['id']}/room", params=p)
        self.assertEqual(r.status_code, 200, r.text)

    def context(self, **params):
        r = self.client.get('/api/interactions/context', params=params)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def mapped(self, locked=False):
        pc = self.char('调查员')
        npc = self.char('守卫', 'NPC')
        origin, target = self.room('大厅'), self.room('花园')
        self.client.post('/api/map/edges', json={'from_id': origin, 'to_id': target, 'locked': locked})
        self.position(origin); self.locate(npc['entity_uid'], origin)
        scene = self.node()
        self.client.post('/api/player/state', json={'current_scene_id': scene})
        return pc, npc, origin, target, scene

    def talk(self, uid, actor=None, key=None, mapped=False):
        req = {'entity_uid': uid, 'speaker_uid': actor, 'player_message': '请记住是谁在问路。', 'operation_key': key or self.key()}
        if mapped:
            req['interaction'] = {'action': 'talk', 'target_uid': uid, 'actor_uid': actor, 'expected_token': self.token()}
        return req

    def stream(self, req, reply='我可以稍后送你一把钥匙。'):
        def events(*args, **kwargs):
            yield 'data: ' + json.dumps({'type': 'done', 'full_text': reply}) + '\n\n'
        with patch.object(h.agent, '_stream_ai_sse', side_effect=events):
            return self.client.post('/api/ai/npc-chat/stream', json=req)

    def generate(self, target, scene, *, move=None, first_effects=None, team=None):
        req = {'current_node_id': scene, 'player_action': '前往花园', 'action_type': 'mixed', 'operation_key': self.key(),
               'interaction': {'action': 'move', 'target_room_id': target, 'expected_token': self.token()}}
        if team is not None:
            req['timeline_id'] = team
        branches = [{'text': '沿通道前往', 'node_name': '到达花园', 'node_content': '队伍穿过相邻通道抵达花园。',
                     'map_actions': {'movement': {'target_room_id': target if move is None else move}}},
                    {'text': '原地等待', 'node_name': '等待', 'node_content': '队伍留在原地，暂不前往。'}]
        if first_effects is not None:
            del branches[0]['map_actions']
            branches[0].update(first_effects)
        with patch.object(h.agent, '_call_ai', return_value=json.dumps({'branches': branches})) as model:
            r = self.client.post('/api/ai/dynamic-options', json=req)
        return r, req, model

    def cancel(self):
        r = self.client.post('/api/ai/candidates/cancel', json={'operation_key': self.key(), 'expected_token': self.token()})
        self.assertEqual(r.status_code, 200, r.text)

    def test_positions_and_unlocated_chat_do_not_invent_a_map(self):
        npc = self.char('旅人', 'NPC')
        ctx = self.context(target_uid=npc['entity_uid'])
        self.assertEqual(ctx['relationship'], 'unknown')
        self.assertTrue(ctx['operations']['talk']['enabled'])
        self.assertFalse(ctx['operations']['move']['enabled'])
        r = self.stream(self.talk(npc['entity_uid'], mapped=True))
        self.assertIn('"type": "done"', r.text)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM map_rooms').fetchone()[0], 0)

    def test_same_elsewhere_and_unknown_positions(self):
        pc, npc, a, b, scene = self.mapped()
        self.assertTrue(self.context(target_uid=npc['entity_uid'])['operations']['talk']['enabled'])
        self.locate(npc['entity_uid'], b)
        ctx = self.context(target_uid=npc['entity_uid'])
        self.assertEqual(ctx['relationship'], 'elsewhere')
        self.assertFalse(ctx['operations']['talk']['enabled'])
        self.assertTrue(ctx['operations']['move']['enabled'])
        self.assertEqual(self.stream(self.talk(npc['entity_uid'], mapped=True)).status_code, 422)
        self.locate(npc['entity_uid'], None)
        self.assertTrue(self.context(target_uid=npc['entity_uid'])['operations']['talk']['enabled'])

    def test_locked_unknown_cross_map_and_missing_targets(self):
        pc, npc, a, b, scene = self.mapped(locked=True)
        self.assertIn('上锁', self.context(target_room_id=b)['operations']['move']['reason'])
        isolated = self.room('孤岛')
        self.assertFalse(self.context(target_room_id=isolated)['operations']['move']['enabled'])
        remote = self.room('另一地图', map_id=2)
        self.assertFalse(self.context(target_room_id=remote)['operations']['move']['enabled'])
        self.assertEqual(self.client.get('/api/interactions/context', params={'target_room_id': 99999}).status_code, 422)
        with atomic(self.conn): self.conn.execute('UPDATE map_edges SET locked=0,discovered=0')
        self.assertIn('尚未发现', self.context(target_room_id=b)['operations']['move']['reason'])

    def test_actor_must_belong_to_current_party(self):
        pc, npc, a, b, scene = self.mapped()
        self.assertEqual(self.client.get('/api/interactions/context', params={'actor_uid': npc['entity_uid']}).status_code, 422)
        team = self.client.post('/api/timelines', json={'label': '分队', 'char_ids': str(pc['id']), 'current_node_id': scene}).json()['id']
        self.assertEqual(self.client.get('/api/interactions/context', params={'actor_uid': pc['entity_uid']}).status_code, 422)
        self.assertEqual(self.context(timeline_id=team, actor_uid=pc['entity_uid'])['actor_name'], '调查员')

    def test_speaker_channels_duplicate_names_and_promise_is_not_inventory(self):
        a, b = self.char('甲'), self.char('乙')
        first, second = self.char('守卫', 'NPC'), self.char('守卫', 'NPC')
        requests = [self.talk(first['entity_uid']), self.talk(first['entity_uid'], a['entity_uid']),
                    self.talk(first['entity_uid'], b['entity_uid']), self.talk(second['entity_uid'], a['entity_uid'])]
        for req in requests:
            self.assertIn('"type": "done"', self.stream(req).text)
            history = self.client.get('/api/ai/npc-chat/history', params={k: v for k,v in req.items() if k in ('entity_uid', 'speaker_uid') and v is not None}).json()['logs']
            self.assertEqual(len(history), 2)
            self.assertTrue(all(r['speaker_uid'] == req['speaker_uid'] for r in history))
        self.assertTrue(all(not r[0] for r in self.conn.execute('SELECT inventory FROM characters')))
        payload = json.loads(self.conn.execute("SELECT payload FROM world_events WHERE kind='npc_chat' ORDER BY id DESC").fetchone()[0])
        self.assertEqual(payload['speaker_uid'], a['entity_uid'])
        with patch.object(h.agent, '_stream_ai_sse', side_effect=AssertionError('must replay')):
            self.assertIn('"type": "done"', self.client.post('/api/ai/npc-chat/stream', json=requests[-1]).text)

    def test_move_only_commits_after_expansion_and_replays_once(self):
        pc, npc, a, b, scene = self.mapped()
        r, req, model = self.generate(b, scene)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()['status'], 'success', r.text)
        self.assertIn('target_room_id', model.call_args.args[1])
        node = r.json()['new_options'][0]['next_node_id']
        self.assertEqual(current_room(self.conn), a)
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
        self.assertEqual(fx['interaction']['target_room_id'], b)
        prepare = self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()})
        self.assertEqual(prepare.status_code, 200, prepare.text)
        with patch.object(h.agent, '_call_ai', return_value='队伍沿已登记通道抵达花园。'):
            expanded = self.client.post('/api/ai/expand-branch', json={'node_id': node})
        self.assertEqual(expanded.status_code, 200, expanded.text)
        self.assertEqual(current_room(self.conn), a)
        preview = self.client.get(f'/api/interactions/candidates/{node}').json()
        self.assertEqual(preview['destination'], '花园')
        self.assertEqual(self.client.post('/api/ai/apply-branch-effects', json={'node_id': node}).status_code, 409)
        self.assertEqual(current_room(self.conn), a)
        for _ in range(2):
            result = self.client.post('/api/game/commit-scene', json={'node_id': node, 'operation_key':self.key(), 'interaction_confirmation':preview['confirmation_key']})
            self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(current_room(self.conn), b)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM world_events WHERE operation_key=?", ('branch:'+str(node),)).fetchone()[0], 1)
        entities = self.client.get('/api/world-entities').json()['entities']
        self.assertEqual(next(e for e in entities if e['uid']==pc['entity_uid'])['location'], '花园')
        profile = self.client.get(f"/api/characters/{pc['entity_uid']}/profile").json()
        self.assertEqual(len(profile['memories']), 1)
        self.assertIn('已抵达', profile['memories'][0]['content'])
        own_page = knowledge.entity_page(self.conn, pc['entity_uid'], 'entity:'+pc['entity_uid'], None)
        self.assertIn('已抵达', own_page['body'])
        self.assertNotIn('已抵达', knowledge.entity_page(self.conn, pc['entity_uid'], 'public', None)['body'])

    def test_wrong_model_move_is_quarantined_without_losing_text(self):
        pc, npc, a, b, scene = self.mapped()
        other = self.room('错的目标')
        r, req, _ = self.generate(b, scene, move=other)
        self.assertEqual(r.json()['status'], 'success', r.text)
        options = r.json()['new_options']
        self.assertTrue(options[0]['deferred_effects'])
        self.assertEqual(len(options), 2)
        self.assertEqual(current_room(self.conn), a)
        node = options[0]['next_node_id']
        self.assertEqual(self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()}).json()['status'], 'diagnostics_required')
        self.cancel()
        self.assertEqual(self.client.post('/api/ai/expand-branch', json={'node_id': node}).status_code, 409)
        self.assertTrue(self.conn.execute('SELECT content FROM nodes WHERE id=?', (node,)).fetchone()[0])

    def test_arrival_contract_binds_only_the_clicked_adjacent_room(self):
        _, _, origin, target, scene = self.mapped()
        r, _, _ = self.generate(target, scene, first_effects={'arrival': 'arrive'})
        node = r.json()['new_options'][0]['next_node_id']
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
        self.assertEqual(fx['map_actions'], {'movement': {'target_room_id': target}})
        self.assertEqual(self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()}).json()['status'], 'success')
        self.assertEqual(current_room(self.conn), origin)

    def test_ambiguous_arrival_retains_prose_and_requires_explicit_outcome(self):
        _, _, origin, target, scene = self.mapped()
        for proposal, choice in [({}, 'arrive'), ({'arrival':'stay','map_actions':{'movement':{'target_room_id':target}}}, 'stay'),
                                 ({'arrival':'arrive','map_actions':'bad'}, 'stay')]:
            r, _, _ = self.generate(target, scene, first_effects=proposal)
            node = r.json()['new_options'][0]['next_node_id']
            req = {'node_id': node, 'operation_key': self.key()}
            diag = self.client.post('/api/ai/prepare-branch', json=req).json()
            self.assertEqual(diag['status'], 'diagnostics_required')
            self.assertEqual(diag['effects'][0]['field'], 'interaction_arrival')
            self.assertEqual(self.client.post('/api/ai/expand-branch',json={'node_id':node}).status_code, 409)
            url = f'/api/ai/candidates/{node}/diagnostics'
            self.assertEqual(self.client.post(url, json={'identity':diag['identity'], 'choices':{'0':'omit'}}).status_code, 422)
            self.assertEqual(self.client.post(url, json={'identity':diag['identity'], 'choices':{'0':choice}}).status_code, 200)
            self.assertEqual(self.client.post('/api/ai/prepare-branch', json=req).json()['status'], 'success')
            fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
            self.assertEqual(bool(fx['map_actions']), choice == 'arrive')
            self.assertIn('花园', fx['skeleton'])
            self.assertEqual(current_room(self.conn), origin)
            self.cancel()

    def test_remote_wiki_cannot_forge_owner_and_map_control_requires_dm(self):
        pc = self.char('调查员')
        with patch('character_cards.is_local', return_value=False):
            self.assertEqual(self.client.get('/api/wiki', params={'viewer':'public'}).status_code, 200)
            for viewer in ('gm', 'entity:'+pc['entity_uid']):
                self.assertEqual(self.client.get('/api/wiki', params={'viewer':viewer}).status_code, 403)
            self.assertEqual(self.client.get('/api/interactions/context').status_code, 403)
            self.assertEqual(self.client.get('/api/wiki',params={'viewer':'public','timeline_id':1}).status_code, 403)
            self.assertEqual(self.client.post('/api/wiki/synthesize',json={'page_key':'anything'}).status_code, 403)

    def test_single_party_candidates_are_accessible_and_commit_only_that_party(self):
        pc, npc, origin, target, scene = self.mapped()
        main_member = self.char('主队成员')
        team = self.client.post('/api/timelines', json={'label':'分队', 'char_ids':str(pc['id']), 'current_node_id':scene}).json()['id']
        self.position(origin, team)
        r, _, _ = self.generate(target, scene, first_effects={'arrival':'arrive'}, team=team)
        self.assertEqual(r.status_code, 200, r.text)
        ctx = self.context(timeline_id=team, target_room_id=target)
        self.assertEqual(len(ctx['candidates']), 2)
        self.assertEqual(self.context(target_room_id=target)['candidates'], [])
        node = ctx['candidates'][0]['node_id']
        self.assertEqual(self.client.post('/api/ai/prepare-branch', json={'node_id':node,'timeline_id':team,'operation_key':self.key()}).status_code,200)
        with patch.object(h.agent, '_call_ai', return_value='分队抵达花园。'):
            self.assertEqual(self.client.post('/api/ai/expand-branch',json={'node_id':node,'timeline_id':team}).status_code,200)
        preview = self.client.get(f'/api/interactions/candidates/{node}',params={'timeline_id':team}).json()
        result = self.client.post('/api/game/commit-scene',json={'node_id':node,'timeline_id':team,'operation_key':self.key(),'interaction_confirmation':preview['confirmation_key']})
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(current_room(self.conn,team),target)
        self.assertEqual(current_room(self.conn),origin)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM entity_memories WHERE entity_uid=?',(main_member['entity_uid'],)).fetchone()[0],0)

    def test_current_candidates_block_legacy_chat_and_new_interaction_until_cancel(self):
        pc, npc, a, b, scene = self.mapped()
        r, _, _ = self.generate(b, scene)
        self.assertEqual(r.json()['status'], 'success')
        self.assertEqual(self.stream(self.talk(npc['entity_uid'])).status_code, 409)
        self.assertFalse(self.context(target_uid=npc['entity_uid'])['operations']['talk']['enabled'])
        r, _, _ = self.generate(b, scene)
        self.assertEqual(r.status_code, 409)
        self.cancel()
        self.assertIn('"type": "done"', self.stream(self.talk(npc['entity_uid'])).text)

    def test_missing_scene_still_allows_inspection_and_chat(self):
        pc, npc, a, b, scene = self.mapped()
        with atomic(self.conn): self.conn.execute("DELETE FROM system_state WHERE key='player_current_scene_id'")
        ctx = self.context(target_uid=npc['entity_uid'])
        self.assertTrue(ctx['operations']['talk']['enabled'])
        self.assertIn('场景', self.context(target_room_id=b)['operations']['move']['reason'])

    def test_readers_follow_party_and_benched_does_not_stay_on_map(self):
        pc, npc, a, b, scene = self.mapped()
        with atomic(self.conn):
            self.conn.execute('UPDATE world_entities SET room_id=?,location=? WHERE uid=?', (b, '过时位置', pc['entity_uid']))
        self.assertEqual(self.context(target_uid=pc['entity_uid'])['target']['room_id'], a)
        with atomic(self.conn): self.conn.execute("UPDATE characters SET status='benched' WHERE entity_uid=?", (npc['entity_uid'],))
        target = self.context(target_uid=npc['entity_uid'])
        self.assertFalse(target['target']['present'])
        self.assertIsNone(target['target']['room_id'])
        self.assertFalse(target['operations']['talk']['enabled'])

    def test_dm_position_checks_version_identity_place_and_party(self):
        pc, npc, a, b, scene = self.mapped()
        e = h.world.resolve_entity(self.conn, uid=npc['entity_uid'])
        self.assertEqual(self.client.put(f"/api/world-entities/{e['id']}/room", params={'room_id': b}).status_code, 422)
        self.assertEqual(self.client.put(f"/api/world-entities/{e['id']}/room", params={'room_id': b, 'expected_token': 'stale'}).status_code, 409)
        self.assertEqual(self.client.put('/api/world-entities/99999/room', params={'expected_token': self.token()}).status_code, 404)
        self.assertEqual(self.client.put(f"/api/world-entities/{e['id']}/room", params={'room_id': 99999, 'expected_token': self.token()}).status_code, 422)
        self.locate(npc['entity_uid'], b)
        self.assertEqual(h.world.resolve_entity(self.conn, uid=npc['entity_uid'])['location'], '花园')

    def test_private_profile_sources_revision_and_pending_boundary(self):
        from character_profiles import write_profile, read_profile
        npc = self.char('秘密守卫', 'NPC'); uid = npc['entity_uid']
        with atomic(self.conn):
            write_profile(self.conn, uid, {'background': '公开来历', 'goals': '只给本人看的目标', 'past_memories': '我以为见过龙', 'gm_notes': '主持密码'})
            h.world.refresh_wiki(self.conn)
        records = knowledge.collect(self.conn)
        for scope in ('gm', 'entity:'+uid):
            text = records[f'entity/{uid}/{scope}']['body']
            self.assertIn('只给本人看的目标', text)
            self.assertIn('主观记忆', text)
            self.assertNotIn('主持密码', text)
        public = records[f'entity/{uid}/public']['body']
        self.assertIn('公开来历', public); self.assertNotIn('只给本人看的目标', public)
        own = f'entity/{uid}/entity:{uid}'
        self.assertIsNone(knowledge.page_allowed(self.conn, own, 'entity:someone-else'))
        profile = self.client.get(f'/api/characters/{uid}/profile').json()
        new = {**read_profile(self.conn, uid), 'goals': '暂存目标'}
        self.client.put(f'/api/characters/{uid}/profile', json={'profile': new, 'expected_revision': profile['revision'], 'expected_draft_revision': 0})
        self.assertNotIn('暂存目标', knowledge.collect(self.conn)[own]['body'])

    def test_map_removal_preserves_identity_history_and_text_chat(self):
        pc, npc, a, b, scene = self.mapped()
        self.stream(self.talk(npc['entity_uid']))
        self.client.delete(f'/api/map/rooms/{a}')
        self.assertEqual(self.context(target_uid=npc['entity_uid'])['relationship'], 'unknown')
        self.assertIn('"type": "done"', self.stream(self.talk(npc['entity_uid'], mapped=True)).text)
        self.assertEqual(len(self.client.get('/api/ai/npc-chat/history', params={'entity_uid': npc['entity_uid']}).json()['logs']), 4)

    def test_restore_keeps_interaction_candidate_and_nullable_old_channels(self):
        pc, npc, a, b, scene = self.mapped()
        self.stream(self.talk(npc['entity_uid'], pc['entity_uid']))
        r, _, _ = self.generate(b, scene)
        node = r.json()['new_options'][0]['next_node_id']
        with atomic(self.conn):
            snapshot = h.world.snapshot(self.conn)
            h.world.restore(self.conn, snapshot)
        response = self.client.post('/api/ai/prepare-branch', json={'node_id': node, 'operation_key': self.key()})
        self.assertEqual(response.status_code, 200, response.text)
        with patch.object(h.agent, '_call_ai', return_value='队伍抵达花园。'):
            self.assertEqual(self.client.post('/api/ai/expand-branch', json={'node_id': node}).status_code, 200)
        self.cancel()
        for table in ('npc_chat_logs', 'chat_operations'):
            for row in snapshot[table]:
                for key in ('speaker_uid', 'speaker_name', 'world_token', 'interaction'):
                    row.pop(key, None)
        with atomic(self.conn): h.world.restore(self.conn, snapshot)
        history = self.client.get('/api/ai/npc-chat/history', params={'entity_uid': npc['entity_uid']}).json()['logs']
        self.assertEqual(len(history), 2)
        self.assertTrue(all(r['speaker_uid'] is None for r in history))
        self.assertEqual(self.client.get('/api/ai/npc-chat/history', params={'entity_uid': npc['entity_uid'], 'speaker_uid': pc['entity_uid']}).json()['logs'], [])

    def test_chat_lease_blocks_other_windows_and_background_memory_defers(self):
        import chat_service
        pc, npc, a, b, scene = self.mapped()
        req = h.agent.NPCChatRequest(**self.talk(npc['entity_uid']))
        with atomic(self.conn): op = chat_service.claim(self.conn, req)
        self.assertEqual(self.stream(self.talk(npc['entity_uid'])).status_code, 409)
        r, _, _ = self.generate(b, scene)
        self.assertEqual(r.status_code, 409)
        with atomic(self.conn): chat_service.finish(self.conn, op, '还没有交付钥匙。')
        r, _, _ = self.generate(b, scene)
        self.assertEqual(r.json()['status'], 'success', r.text)
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('候选未确认时不能整理记忆')):
            self.assertFalse(chat_service.enrich_one(h.main.DB_FILE))
        self.cancel()
        with patch.object(h.agent, '_call_ai', return_value='{"memory":"讨论过问路","trust_delta":0}'):
            self.assertTrue(chat_service.enrich_one(h.main.DB_FILE))
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM entity_memories').fetchone()[0], 1)

    def test_failed_chat_keeps_input_and_world_change_rejects_late_reply(self):
        import chat_service
        pc, npc, a, b, scene = self.mapped()
        req = self.talk(npc['entity_uid'], pc['entity_uid'])
        with patch.object(h.agent, '_stream_ai_sse', return_value=iter(['data: {"type":"error","content":"offline"}\n\n'])):
            failed = self.client.post('/api/ai/npc-chat/stream', json=req)
        self.assertIn('offline', failed.text)
        self.assertIn('"type": "done"', self.stream(req).text)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM npc_chat_logs').fetchone()[0], 2)
        req = h.agent.NPCChatRequest(**self.talk(npc['entity_uid']))
        with atomic(self.conn): op = chat_service.claim(self.conn, req)
        with atomic(self.conn): h.world.record_event(self.conn, 'test_world_edit', '另一端改变了世界', {})
        with self.assertRaises(Exception):
            with atomic(self.conn): chat_service.finish(self.conn, op, '迟到的回复')
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM npc_chat_logs WHERE message='迟到的回复'").fetchone()[0], 0)

    def test_no_private_profile_or_notes_in_other_entities_context(self):
        from character_profiles import write_profile
        from entity_service import get_world_entities_text
        npc = self.char('守卫', 'NPC')
        with atomic(self.conn):
            write_profile(self.conn, npc['entity_uid'], {'background': '可见背景', 'goals': '隐藏目标', 'gm_notes': 'DM秘钥'})
        other = get_world_entities_text(self.conn, '守卫', viewer='entity:someone-else')
        self.assertIn('可见背景', other)
        self.assertNotIn('隐藏目标', other)
        self.assertNotIn('DM秘钥', other)

    def test_same_name_action_resolves_label_and_quarantines_conflicting_id(self):
        pc, npc, a, b, scene = self.mapped()
        other = self.char('守卫', 'NPC')
        req = {'current_node_id': scene, 'player_action': '请求协助', 'action_type': 'mixed', 'operation_key': self.key(),
               'interaction': {'action': 'action', 'target_uid': npc['entity_uid'], 'actor_uid': pc['entity_uid'], 'expected_token': self.token()}}
        raw = {'branches': [{'text':'答应','node_name':'援助','node_content':'守卫愿意帮忙。', 'npc_memories':[
            {'entity_uid':'守卫','memory':'有人求助。'}, {'entity_uid':other['entity_uid'], 'memory':'不应该写给同名人物。'}]},
            {'text':'再考虑','node_name':'思考','node_content':'守卫思索着。'}]}
        with patch.object(h.agent, '_call_ai', return_value=json.dumps(raw)):
            response = self.client.post('/api/ai/dynamic-options', json=req)
        self.assertEqual(response.json()['status'], 'success', response.text)
        node = response.json()['new_options'][0]['next_node_id']
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
        self.assertEqual([m['entity_uid'] for m in fx['npc_memories']], [npc['entity_uid']])
        self.assertTrue(any(e['needs_resolution'] for e in fx['deferred_effects']))

    def test_confirmed_action_records_experience_only_for_named_participants(self):
        pc, npc, origin, target, scene = self.mapped()
        other = self.char('守卫', 'NPC')
        req = {'current_node_id':scene, 'player_action':'请求守卫示范如何辨认草药', 'action_type':'mixed', 'operation_key':self.key(),
               'interaction':{'action':'action','actor_uid':pc['entity_uid'],'target_uid':npc['entity_uid'],'expected_token':self.token()}}
        raw = {'branches':[{'text':'示范','node_name':'讲解','node_content':'守卫示范辨认药草。'},
                           {'text':'稍等','node_name':'等待','node_content':'守卫请你稍等。'}]}
        with patch.object(h.agent, '_call_ai', return_value=json.dumps(raw)):
            response = self.client.post('/api/ai/dynamic-options',json=req)
        self.assertEqual(response.status_code,200,response.text)
        node = response.json()['new_options'][0]['next_node_id']
        self.client.post('/api/ai/prepare-branch',json={'node_id':node,'operation_key':self.key()}).raise_for_status()
        with patch.object(h.agent, '_call_ai', return_value='守卫拿出药草，示范如何辨认叶形。'):
            self.client.post('/api/ai/expand-branch',json={'node_id':node}).raise_for_status()
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM entity_memories').fetchone()[0],0)
        preview = self.client.get(f'/api/interactions/candidates/{node}').json()
        self.client.post('/api/game/commit-scene',json={'node_id':node,'operation_key':self.key(),'interaction_confirmation':preview['confirmation_key']}).raise_for_status()
        owners = {row[0] for row in self.conn.execute('SELECT entity_uid FROM entity_memories')}
        self.assertEqual(owners,{pc['entity_uid'],npc['entity_uid']})
        self.assertNotIn(other['entity_uid'],owners)
        self.assertEqual(current_room(self.conn),origin)

    def test_legacy_previews_show_only_team_channel(self):
        pc, npc, a, b, scene = self.mapped()
        self.stream(self.talk(npc['entity_uid']), '队伍会话内容')
        self.stream(self.talk(npc['entity_uid'], pc['entity_uid']), '个人会话内容')
        self.assertEqual(self.client.get('/api/ai/npc-chat/previews').json()['logs'][0]['message'], '队伍会话内容')
        self.assertEqual(self.client.get('/api/ai/npc-chat/previews', params={'speaker_uid':pc['entity_uid']}).json()['logs'][0]['message'], '个人会话内容')


if __name__ == '__main__':
    unittest.main()
