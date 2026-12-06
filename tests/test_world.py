from inference_fixtures import summary_json, prepare_first
"""Offline integration checks for identity, commits, scoped memory and provider failures."""
import os
import sys
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
_runtime=tempfile.TemporaryDirectory(prefix='apertus_tests_')
os.environ['RPG_DB_FILE']=str(Path(_runtime.name)/'test.db')
os.environ['WIKI_AUTO_SYNTHESIS']='false'
import main
import agent
import world
import rag
import trigger
import memory_service as memory
import providers
import npc_review
from database import atomic, connect_db
from engine import apply_branch
from fastapi.testclient import TestClient

main._startup_wire_agent()
with main.safe_db() as _baseline_conn:
    BASE=world.snapshot(_baseline_conn)


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.conn=main.get_db_connection()
        with atomic(self.conn): world.restore(self.conn,BASE)
        self.conn.close()
        self.conn=main.get_db_connection()
        self.client=TestClient(main.app)
        self.settings=providers.generation.settings
        providers.generation.configure(replace(self.settings,decision_provider='apertus',embedding_key='',embedding_url='https://unused.example/v1',rerank_enabled=False))
        rag.configure_rag(main.DB_FILE)
        # These world tests exercise effects, not model judgment; NPC review has its own adversarial suite.
        reviewer = patch.object(npc_review, 'evaluate', side_effect=lambda state, questions: {
            key: providers.DecisionResult(value='create' if 'create' in q.get('criteria', {}) else 'ok',
                                          status='ok', provider='test', evidence='独立人物参与互动')
            for key, q in questions.items()})
        reviewer.start(); self.addCleanup(reviewer.stop)

    def tearDown(self):
        self.conn.close(); self.client.close(); providers.generation.configure(self.settings)

    def char(self,name='甲',role='PC',inventory=''):
        data=self.client.post('/api/game/character',json={'name':name,'role':role,'inventory':inventory}).json()
        self.assertEqual(data['status'],'success'); return data

    def node(self):
        result=self.client.post('/api/game/node',json={'name':'大厅','summary':'','content':'队伍在大厅'}).json()
        return result['id']

    def test_two_devices_cannot_overwrite_a_newer_scene_edit(self):
        node=self.node()
        base=['大厅','','队伍在大厅']
        first={'name':'第一台修改','summary':'','content':'已保存正文','expected_fields':base}
        self.assertEqual(self.client.put(f'/api/game/node/{node}',json=first).status_code,200)
        stale={'name':'第二台旧编辑','summary':'','content':'不能覆盖','expected_fields':base}
        self.assertEqual(self.client.put(f'/api/game/node/{node}',json=stale).status_code,409)
        row=self.conn.execute('SELECT name,content FROM nodes WHERE id=?',(node,)).fetchone()
        self.assertEqual(tuple(row),('第一台修改','已保存正文'))

    def test_player_socket_snapshot_reads_state_before_db_closes(self):
        node=self.node()
        self.client.post('/api/player/state',json={'current_scene_id':node,'scene_ai_text':'已确认叙事','bgm_name':'test'})
        with self.client.websocket_connect('/ws/player') as ws:
            data=ws.receive_json()
        self.assertEqual(data['current_scene_id'],node)
        self.assertEqual(data['scene_ai_text'],'已确认叙事')

    def draft(self,parent=None,ready=True,**fx):
        parent=parent or self.node()
        data={'branches':[{'text':'继续','node_name':'结果','node_content':'行动完成',**fx}]}
        req=agent.DynamicActionRequest(current_node_id=parent,player_action='行动',action_type='mixed')
        reviewed=npc_review.review_dynamic(req,{'token':world.state_token(self.conn)},data)
        if reviewed is not None:
            self.assertEqual(reviewed['status'],'success',reviewed)
            node=reviewed['new_options'][0]['next_node_id']
        else:
            with atomic(self.conn):
                result=agent._post_process_dynamic_result(self.conn,data,'大厅','行动',parent)
            node=result[0][0]['next_node_id']
        if ready:
            with patch.object(agent,'_call_ai',return_value='Expanded candidate narrative'):
                response=self.client.post('/api/ai/expand-branch',json={'node_id':node})
            self.assertEqual(response.status_code,200,response.text)
        return node

    def test_duplicate_names_have_independent_ids(self):
        a,b=self.char('守卫','NPC'),self.char('守卫','NPC')
        self.assertNotEqual(a['entity_uid'],b['entity_uid'])
        with self.assertRaises(ValueError): world.resolve_entity(self.conn,name='守卫')
        self.assertEqual(world.resolve_entity(self.conn,uid=a['entity_uid'])['name'],'守卫')

    def test_map_position_can_be_cleared_without_affecting_other_teams(self):
        a=self.client.post('/api/timelines',json={'label':'A','char_ids':''}).json()['id']
        b=self.client.post('/api/timelines',json={'label':'B','char_ids':''}).json()['id']
        response=self.client.post('/api/map/rooms',json={'map_id':1,'label':'Room','x':0,'y':0,'w':160,'h':80})
        self.assertEqual(response.status_code,200,response.text)
        room=response.json()['id']
        for team in (a,b):
            self.assertEqual(self.client.post(f'/api/map/move?room_id={room}&timeline_id={team}' + '&expected_token=' + __import__('world').state_token(self.conn)).status_code,200)
        cleared=self.client.post(f'/api/map/move?timeline_id={a}' + '&expected_token=' + __import__('world').state_token(self.conn))
        self.assertEqual(cleared.status_code,200,cleared.text)
        teams={t['id']:t for t in self.client.get('/api/timelines').json()['timelines']}
        self.assertIsNone(teams[a]['current_room_id'])
        self.assertEqual(teams[b]['current_room_id'],room)

    def test_map_move_rejects_missing_timeline(self):
        response=self.client.post('/api/map/move?timeline_id=999999' + '&expected_token=' + __import__('world').state_token(self.conn))
        self.assertEqual(response.status_code,404,response.text)

    def test_local_origin_can_preflight_rag_patch(self):
        response=self.client.options('/api/rag/documents/1/hidden',headers={
            'Origin':'http://localhost:8000','Access-Control-Request-Method':'PATCH'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn('PATCH',response.headers['access-control-allow-methods'])

    def test_frontend_api_paths_have_registered_backend_routes(self):
        import re
        root=Path(__file__).resolve().parents[1]
        routes=[r for r in main.app.routes if getattr(r,'path','').startswith('/api/')]
        paths=set()
        for name in ('index.html','phone.html','frontend_api.js'):
            for path in re.findall(r'/api/(?:[a-zA-Z0-9_./-]+|\$\{[^}]+\})+', (root/name).read_text(encoding='utf-8')):
                path=re.sub(r'\$\{([^}]+)\}', lambda m: '' if '?' in m[1] else '1', path)
                if path.endswith('/'): path += '1'  # IDs appended with string concatenation.
                paths.add(path)
        self.assertGreater(len(paths),40)
        for path in paths:
            self.assertTrue(any(route.path_regex.fullmatch(path) for route in routes),path)

    def test_frontend_branch_scope_rejects_wrong_party_and_replay(self):
        self.char()
        node=self.draft()
        with self.assertRaises(Exception) as error:
            apply_branch(self.conn,node,expected_timeline=123)
        self.assertEqual(error.exception.status_code,409)
        self.assertEqual(self.conn.execute('SELECT is_draft FROM nodes WHERE id=?',(node,)).fetchone()[0],1)
        apply_branch(self.conn,node,expected_timeline=None)
        with self.assertRaises(Exception) as error:
            apply_branch(self.conn,node,expected_timeline=123)
        self.assertEqual(error.exception.status_code,409)
        self.assertEqual(apply_branch(self.conn,node,expected_timeline=None)['status'],'already_applied')

    def test_rename_preserves_old_name_recall_without_model(self):
        c=self.char('旧名')
        self.client.post('/api/game/character/'+str(c['id']),json={'name':'新名','hp':100,'san':80})
        result=world.resolve_mention(self.conn,'旧名')
        self.assertEqual(result['status'],'resolved'); self.assertEqual(result['entity_uid'],c['entity_uid'])

    def test_preview_does_not_enter_memory(self):
        self.char()
        before=self.conn.execute("SELECT value FROM system_state WHERE key='session_memory'").fetchone()[0]
        with patch.object(agent,'_call_ai',return_value='尚未确认的描述'):
            self.client.post('/api/ai/expand-text',json={'scene_name':'大厅','content':'石门'})
        after=self.conn.execute("SELECT value FROM system_state WHERE key='session_memory'").fetchone()[0]
        self.assertEqual(before,after)

    def test_draft_does_not_change_entities_memory_or_wiki(self):
        character=self.char(); parent=self.node(); world.refresh_wiki(self.conn); self.conn.commit()
        before=world.state_token(self.conn)
        node=self.draft(parent,stat_changes=[{'entity_uid':character['entity_uid'],'hp_delta':-10}])
        self.assertEqual(world.state_token(self.conn),before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events WHERE kind="branch_committed"').fetchone()[0],0)
        self.assertTrue(self.conn.execute('SELECT node_id FROM pending_effects WHERE node_id=?',(node,)).fetchone())

    def test_branch_atomic_idempotent_and_siblings_invalidated(self):
        character=self.char(); parent=self.node()
        a=self.draft(parent,stat_changes=[{'entity_uid':character['entity_uid'],'hp_delta':-10}])
        b=self.draft(parent)
        first=apply_branch(self.conn,a); second=apply_branch(self.conn,a)
        self.assertEqual(first['event_id'],second['event_id']); self.assertEqual(second['status'],'already_applied')
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],90)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0],1)
        self.assertEqual(apply_branch(self.conn,b)['status'],'skipped')

    def test_concurrent_commit_applies_effect_once(self):
        c=self.char(); node=self.draft(stat_changes=[{'entity_uid':c['entity_uid'],'hp_delta':-10}])
        from concurrent.futures import ThreadPoolExecutor
        def commit():
            conn=main.get_db_connection()
            try: return apply_branch(conn,node)
            finally: conn.close()
        with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(lambda _:commit(),range(2)))
        self.assertEqual({r['status'] for r in results},{'success','already_applied'})
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],90)

    def test_failed_branch_rolls_back_even_nested_helper_commit(self):
        character=self.char()
        node=self.draft(npc={'ref':'npc1','name':'新守卫'},stat_changes=[{'entity_uid':character['entity_uid'],'hp_delta':-10}],
            state_changes=[{'entity_uid':character['entity_uid'],'state_key':'missing','value':4}])
        before=world.state_token(self.conn)
        with self.assertRaises(ValueError): apply_branch(self.conn,node)
        self.assertEqual(world.state_token(self.conn),before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events WHERE kind="branch_committed"').fetchone()[0],0)

    def test_stale_branch_has_no_effects(self):
        character=self.char(); node=self.draft(stat_changes=[{'entity_uid':character['entity_uid'],'hp_delta':-10}])
        self.char('后来者')
        response=self.client.post('/api/ai/apply-branch-effects',json={'node_id':node})
        self.assertEqual(response.status_code,409)
        self.assertEqual(self.conn.execute('SELECT hp FROM characters WHERE id=?',(character['id'],)).fetchone()[0],100)

    def test_model_defines_and_removes_arbitrary_state(self):
        c=self.char(); uid=c['entity_uid']
        node=self.draft(state_definitions=[{'key':'poison_level','display_name':'中毒程度','description':'中毒程度，0无中毒','value_type':'integer','min_value':0,'max_value':10}],
            state_changes=[{'entity_uid':uid,'state_key':'poison_level','value':3,'visibility':'public'}])
        apply_branch(self.conn,node)
        self.assertEqual(world.entity_state_context(self.conn,uid)[0]['value'],3)
        with atomic(self.conn): world.apply_state_changes(self.conn,[],[{'entity_uid':uid,'state_key':'poison_level','op':'remove'}],None)
        self.assertEqual(world.entity_state_context(self.conn,uid),[])

    def test_private_state_and_expiry_are_enforced(self):
        uid=self.char()['entity_uid']
        with atomic(self.conn):
            world.apply_state_changes(self.conn,[{'key':'secret','description':'隐秘状态','value_type':'text'}],
               [{'entity_uid':uid,'state_key':'secret','value':'秘密','visibility':'team:2','expires_at_tick':2}],None)
        self.assertEqual(world.entity_state_context(self.conn,uid,'public',1),[])
        self.assertEqual(world.entity_state_context(self.conn,uid,'public',2)[0]['value'],'秘密')
        with atomic(self.conn): self.conn.execute("UPDATE system_state SET value='2' WHERE key='game_tick'")
        self.assertEqual(world.entity_state_context(self.conn,uid),[])

    def test_new_entity_reference_gets_program_uid(self):
        node=self.draft(new_entities=[{'ref':'new_sword','name':'小鸡剑','entity_type':'item'}],
            state_definitions=[{'key':'durability','description':'耐久程度','value_type':'integer'}],
            state_changes=[{'entity_uid':'new_sword','state_key':'durability','value':5}])
        result=apply_branch(self.conn,node); uid=result['entity_references']['new_sword']
        self.assertTrue(uid.startswith('ent_')); self.assertEqual(world.entity_state_context(self.conn,uid)[0]['value'],5)

    def generated_candidate(self, effects, action_type='mixed', stream=False):
        """Exercise the same generation/expansion endpoints used by the UI."""
        from agent_operations import sse
        parent = self.node()
        before = world.state_token(self.conn)
        raw = summary_json({'branches': [{'text': '继续', 'node_name': '守卫来访',
            'node_content': '守卫前来与队伍交谈。', **effects}]})
        with patch.object(agent, '_call_ai', return_value=raw), patch.object(
                agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=raw)])):
            response = self.client.post('/api/ai/dynamic-options' + ('/stream' if stream else ''),
                json={'current_node_id': parent, 'player_action': '与守卫交谈', 'action_type': action_type})
        self.assertEqual(response.status_code, 200, response.text)
        if stream:
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
            self.assertEqual([e['type'] for e in events], ['result'], response.text)
            result = events[0]['data']
        else:
            result = response.json()
        self.assertEqual(result['status'], 'success', result)
        result = prepare_first(self.client, result)
        node = result['new_options'][0]['next_node_id']
        narrative = '守卫前来与队伍交谈，记住了这次相遇。'
        with patch.object(agent, '_call_ai', return_value=narrative) as generate, patch.object(
                agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=narrative)])) as generate_stream:
            response = self.client.post('/api/ai/expand-branch' + ('/stream' if stream else ''), json={'node_id': node})
        self.assertEqual(response.status_code, 200, response.text)
        pending = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
        self.assertEqual(pending['phase'], 'EXPANDED', response.text)
        self.assertEqual(world.state_token(self.conn), before)
        return node, (generate_stream if stream else generate).call_args.args[0]

    def test_generated_legacy_npc_and_explicit_ref_commit_once(self):
        # Both the persisted legacy format without ref and the explicit-ref format already work.
        for stream in (False, True):
            with self.subTest(stream=stream):
                npc = {'name': '守卫', 'hp': 40, 'san': 60, 'backstory': '车站守卫'}
                if stream: npc['ref'] = 'guard'
                ref = npc.get('ref', 'new_npc')
                node, _ = self.generated_candidate({'npc': npc,
                    'stat_changes': [{'entity_uid': ref, 'hp_delta': -3}],
                    'emotion_deltas': [{'entity_uid': ref, 'trust': 2}],
                    'npc_memories': [{'entity_uid': ref, 'memory': '我遇到了旅客'}]}, stream=stream)
                first = self.commit(node); second = self.commit(node)
                self.assertEqual(first.status_code, 200, first.text)
                self.assertEqual(second.json()['status'], 'already_applied')
                uid = first.json()['entity_references'][ref]
                self.assertEqual(self.conn.execute('SELECT hp FROM characters WHERE entity_uid=?', (uid,)).fetchone()[0], 37)
                self.assertEqual(self.conn.execute('SELECT count(*) FROM entity_memories WHERE entity_uid=?', (uid,)).fetchone()[0], 1)
                self.assertEqual(first.json()['spawned_npc']['entity_uid'], uid)

    def test_generated_new_entities_npcs_have_character_stats(self):
        existing = self.char('守卫', 'NPC')
        node, _ = self.generated_candidate({
            'new_entities': [{'ref': 'guard_a', 'name': '守卫', 'entity_type': 'npc', 'hp': 40, 'san': 60,
                              'inventory': '钥匙', 'description': '车站守卫'},
                             {'ref': 'guard_b', 'name': '守卫', 'entity_type': 'npc'}],
            'stat_changes': [{'entity_uid': 'guard_a', 'hp_delta': -3}, {'entity_uid': 'guard_b', 'san_delta': -2}],
            'emotion_deltas': [{'entity_uid': 'guard_a', 'trust': 2}],
            'npc_memories': [{'entity_uid': 'guard_a', 'memory': '我遇到了旅客'}],
            'state_definitions': [{'key': 'recognizes', 'description': '认出了对方', 'value_type': 'boolean'}],
            'state_changes': [{'entity_uid': 'guard_a', 'target_uid': 'guard_b', 'state_key': 'recognizes', 'value': True}]}, stream=True)
        first = self.commit(node)
        self.assertEqual(first.status_code, 200, first.text)
        refs = first.json()['entity_references']; uid = refs['guard_a']
        self.assertEqual(len({existing['entity_uid'], uid, refs['guard_b']}), 3)
        char = self.conn.execute('SELECT * FROM characters WHERE entity_uid=?', (uid,)).fetchone()
        self.assertEqual((char['hp'], char['san'], char['inventory'], char['role']), (37, 60, '钥匙', 'NPC'))
        self.assertEqual(self.conn.execute('SELECT san FROM characters WHERE entity_uid=?', (refs['guard_b'],)).fetchone()[0], 58)
        self.assertEqual(world.entity_state_context(self.conn, uid)[0]['target_uid'], refs['guard_b'])
        self.assertEqual(json.loads(world.resolve_entity(self.conn, uid=uid)['state_desc'])['emotion']['trust'], 2)
        page = self.client.get('/api/wiki/page', params={'key': f'entity/{uid}/gm'}).json()['page']['body']
        self.assertIn('我遇到了旅客', page)
        self.assertEqual(self.commit(node).json()['status'], 'already_applied')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0], 3)

    def test_dialogue_san_delta_preserves_entity_uid(self):
        c = self.char()
        node, _ = self.generated_candidate({'san_delta': {'entity_uid': c['entity_uid'], 'delta': -5}}, action_type='dialogue')
        response = self.commit(node)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.conn.execute('SELECT hp,san FROM characters WHERE entity_uid=?', (c['entity_uid'],)).fetchone()[:], (100, 75))

    def test_dialogue_new_entity_emotions_work_without_legacy_npc_field(self):
        node, _ = self.generated_candidate({
            'new_entities': [{'ref': 'guard', 'name': '守卫', 'entity_type': 'npc', 'description': '车站守卫'}],
            'emotion_deltas': [{'entity_uid': 'guard', 'trust': 2}],
            'npc_memories': [{'entity_uid': 'guard', 'memory': '我遇到了旅客'}]}, action_type='dialogue')
        response = self.commit(node)
        self.assertEqual(response.status_code, 200, response.text)
        uid = response.json()['entity_references']['guard']
        self.assertEqual(json.loads(world.resolve_entity(self.conn, uid=uid)['state_desc'])['emotion']['trust'], 2)
        self.assertEqual(self.conn.execute('SELECT content FROM entity_memories WHERE entity_uid=?', (uid,)).fetchone()[0], '我遇到了旅客')

    def test_new_entity_details_reach_expansion_before_registration(self):
        node, prompt = self.generated_candidate({'new_entities': [
            {'ref': 'guard', 'name': '林舟', 'entity_type': 'npc', 'description': '左手佩戴铜戒指的车站守卫'}]})
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_entities').fetchone()[0], 0)
        self.assertIn('林舟', prompt)
        self.assertIn('左手佩戴铜戒指的车站守卫', prompt)
        self.assertEqual(self.commit(node).status_code, 200)

    def test_undeclared_reference_rolls_back_new_npc_registration(self):
        # A saved candidate changed after review is rejected before any NPC is registered.
        node = self.draft(npc={'name': '守卫', 'ref': 'guard'})
        fx=json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',(node,)).fetchone()[0])
        fx['npc_memories']=[{'entity_uid':'undeclared_guard','memory':'无法确定的目标'}]
        with atomic(self.conn):
            self.conn.execute('UPDATE pending_effects SET payload=? WHERE node_id=?',(world.encode(fx),node))
        before = world.state_token(self.conn)
        response = self.commit(node)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn('审核不一致', response.json()['message'])
        self.assertEqual(world.state_token(self.conn), before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM wiki_jobs').fetchone()[0], 0)

    def test_generated_names_in_uid_fields_use_existing_and_declared_entities(self):
        existing = self.char('主角名')
        node, _ = self.generated_candidate({
            'npc': {'ref': 'new_1', 'name': '阿尔弗雷德', 'aliases': ['新登场的ETH肃清者']},
            'stat_changes': [{'entity_uid': '主角名', 'san_delta': -10}],
            'npc_memories': [{'entity_uid': '新登场的ETH肃清者', 'memory': '记住了旅客'}]})
        response = self.commit(node)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.conn.execute('SELECT san FROM characters WHERE entity_uid=?', (existing['entity_uid'],)).fetchone()[0], 70)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_entities WHERE name=?', ('主角名',)).fetchone()[0], 1)
        uid = response.json()['entity_references']['new_1']
        self.assertEqual(self.conn.execute('SELECT content FROM entity_memories WHERE entity_uid=?', (uid,)).fetchone()[0], '记住了旅客')

    def test_saved_name_in_uid_is_resolved_without_renaming_or_creating_pc(self):
        existing = self.char('主角名')
        node = self.draft(stat_changes=[{'entity_uid': '主角名', 'san_delta': -15}])
        response = self.commit(node)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['stat_changes'][0]['entity_uid'], existing['entity_uid'])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_entities').fetchone()[0], 1)

    def test_natural_scene_reference_gets_a_declaration_without_regeneration(self):
        from agent_operations import sse
        parent = self.node()
        branch = {'text': '交谈', 'node_name': '车厢', 'node_content': '坐对面的ETH学生开口回答。',
                  'npc_memories': [{'entity_uid': '坐对面的ETH学生', 'memory': '我回答了旅客'}]}
        for stream in (False, True):
            with self.subTest(stream=stream):
                raw = summary_json({'branches': [branch]})
                before = world.state_token(self.conn)
                with patch.object(agent, '_call_ai', return_value=raw) as call, patch.object(
                        agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=raw)])):
                    response = self.client.post('/api/ai/dynamic-options' + ('/stream' if stream else ''), json={
                        'current_node_id': parent, 'player_action': '交谈', 'action_type': 'mixed'})
                self.assertEqual(call.call_count, 0 if stream else 1)
                result = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')][-1]['data'] if stream else response.json()
                self.assertEqual(result['status'], 'success', result)
                node = result['new_options'][0]['next_node_id']
                payload = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node,)).fetchone()[0])
                declaration = payload['new_entities'][0]
                self.assertEqual(declaration['name'], '坐对面的ETH学生')
                self.assertEqual(payload['npc_memories'][0]['entity_uid'], declaration['ref'])
                self.assertEqual(world.state_token(self.conn), before)

    def test_invalid_resolved_entity_returns_json_before_stream_starts(self):
        parent = self.node()
        with TestClient(main.app, raise_server_exceptions=False) as client:
            for suffix in ('', '/stream'):
                response = client.post('/api/ai/dynamic-options' + suffix, json={
                    'current_node_id': parent, 'player_action': '交谈', 'action_type': 'mixed',
                    'resolved_entities': {'守卫': 'missing_guard'}})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn('application/json', response.headers['content-type'])
                self.assertIn('missing_guard', response.json()['message'])

    def test_unknown_reference_defers_only_its_effect_and_preserves_all_branches(self):
        parent = self.node()
        before = world.state_token(self.conn)
        valid = {'text': '等待', 'node_name': '等待', 'node_content': '队伍等待。'}
        invalid = {**valid, 'npc_memories': [{'entity_uid': '坐对面的ETH学生', 'memory': '记住了旅客'}]}
        raw = summary_json({'branches': [valid, invalid]})
        with patch.object(agent, '_call_ai', return_value=raw) as call:
            response = self.client.post('/api/ai/dynamic-options', json={
                'current_node_id': parent, 'player_action': '交谈', 'action_type': 'mixed'})
        self.assertEqual(call.call_count, 1)
        self.assertEqual(response.json()['status'], 'success')
        options = response.json()['new_options']
        self.assertEqual(len(options), 2)
        fx = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',
                                         (options[1]['next_node_id'],)).fetchone()[0])
        self.assertEqual(fx['npc_memories'], [])
        self.assertEqual(fx['deferred_effects'][0]['effect']['entity_uid'], '坐对面的ETH学生')
        self.assertTrue(options[1]['reference_warnings'])
        self.assertEqual(world.state_token(self.conn), before)

    def test_namesake_reference_preserves_story_without_guessing_effect_target(self):
        self.char('守卫', 'NPC'); self.char('守卫', 'NPC'); parent = self.node()
        raw = summary_json({'branches': [{'text': '交谈', 'node_name': '交谈', 'node_content': '守卫回答。',
            'npc_memories': [{'entity_uid': '守卫', 'memory': '记住了旅客'}]}]})
        with patch.object(agent, '_call_ai', return_value=raw) as call:
            response = self.client.post('/api/ai/dynamic-options', json={
                'current_node_id': parent, 'player_action': '交谈', 'action_type': 'mixed'})
        self.assertEqual(call.call_count, 1)
        self.assertEqual(response.json()['status'], 'success')
        option = response.json()['new_options'][0]
        self.assertIn('有歧义', option['reference_warnings'][0])
        self.assertEqual(option['node_content'], '守卫回答。')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0], 2)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM entity_memories').fetchone()[0], 0)

    def test_inventory_removal_does_not_match_substring(self):
        c=self.char(inventory='剑, 大宝剑')
        apply_branch(self.conn,self.draft(stat_changes=[{'entity_uid':c['entity_uid'],'inventory_remove':'剑'}]))
        self.assertEqual(self.conn.execute('SELECT inventory FROM characters').fetchone()[0],'大宝剑')

    def test_ambiguous_recall_asks_player(self):
        self.client.post('/api/world-entities',json={'name':'大宝剑','entity_type':'item'})
        self.client.post('/api/world-entities',json={'name':'小鸡剑','entity_type':'item'})
        with patch('providers.evaluate',return_value={'entity':providers.DecisionResult(value='unknown',provider='apertus',status='ok')}):
            result=world.resolve_mention(self.conn,'剑','我要卖掉剑')
        self.assertEqual(result['status'],'clarification_required'); self.assertEqual(len(result['candidates']),2)

    def test_wiki_rebuild_removes_deleted_lore_and_preserves_private_scope(self):
        self.conn.execute('INSERT INTO lorebook(keywords,content) VALUES(?,?)',('秘密','密室在地窖')); self.conn.commit()
        world.refresh_wiki(self.conn); self.conn.commit()
        self.assertIn('地窖',world.wiki_context(self.conn,'密室'))
        self.assertEqual(world.wiki_context(self.conn,'密室',viewer='public'),'')
        self.conn.execute('DELETE FROM lorebook'); world.refresh_wiki(self.conn); self.conn.commit()
        self.assertEqual(world.wiki_context(self.conn,'密室'),'')

    def test_wiki_model_cannot_invent_source_lines(self):
        c=self.char('书记员'); key=f"entity/{c['entity_uid']}/gm"
        with patch.object(providers.generation,'generate',return_value='{"sections":[{"title":"身份","lines":[0,1]}]}'):
            result=world.synthesize_wiki(main.DB_FILE,key)
        self.assertEqual(result['status'],'success')
        with patch.object(providers.generation,'generate',return_value='{"sections":[{"title":"身份","lines":[999]}]}'):
            with self.assertRaises(ValueError): world.synthesize_wiki(main.DB_FILE,key)

    def test_no_embedding_chinese_retrieval_and_team_scope(self):
        for title,scope,tl,text in [('密道','public',None,'小鸡剑藏在钟楼的密道里'),('乙队发现','team:2',2,'小鸡剑有个秘密机关')]:
            rag.rag_ingest(rag.RagIngestRequest(title=title,text=text,visibility=scope,timeline_id=tl))
        result=rag._hybrid_retrieve(self.conn,'小鸡剑在哪里',viewer='public',timeline_id=1)
        self.assertEqual(len(result),1); self.assertEqual(result[0]['title'],'密道')
        result=rag._hybrid_retrieve(self.conn,'小鸡剑',viewer='gm',timeline_id=1)
        self.assertEqual(len(result),1)

    def test_memory_compaction_cannot_overwrite_new_append(self):
        with atomic(self.conn): self.conn.execute("UPDATE system_state SET value='old' WHERE key='session_memory'")
        def fold(text):
            with memory.safe_db() as conn: memory.append_to_memory(conn,'new')
            return 'summary'
        with patch.object(memory,'fold_memory_with_ai',side_effect=fold): memory._async_fold_memory_task('session','old')
        value=self.conn.execute("SELECT value FROM system_state WHERE key='session_memory'").fetchone()[0]
        self.assertIn('new',value); self.assertNotEqual(value,'summary')

    def test_failed_archive_keeps_source_in_raw_wiki(self):
        with atomic(self.conn): memory._l1_append(self.conn,'大厅','掏出小鸡剑','守卫看到了')
        rows=self.conn.execute('SELECT * FROM memory_l1').fetchall()
        with patch.object(providers.generation,'generate',side_effect=RuntimeError('offline')):
            memory._l1_evict_to_l3(self.conn,rows)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0],0)
        self.assertIn('小鸡剑',self.conn.execute("SELECT content FROM wiki_sources WHERE source_key LIKE 'memory/%'").fetchone()[0])

    def test_roundtrip_preserves_ids_aliases_states_and_links(self):
        c=self.char('丙','NPC')
        with atomic(self.conn): self.conn.execute('UPDATE world_entities SET aliases=? WHERE uid=?',(world.encode(['旧名']),c['entity_uid']))
        from campaigns import export_save,load_save
        with tempfile.TemporaryDirectory() as folder:
            save=export_save(main.DB_FILE,Path(folder)/'campaigns','回合存档')
            self.char('后来者'); load_save(main.DB_FILE,folder,save['filename'])
        char=self.conn.execute('SELECT * FROM characters').fetchone()
        self.assertEqual(char['entity_uid'],c['entity_uid']); self.assertEqual(char['id'],c['id'])
        self.assertIn('旧名',world.resolve_entity(self.conn,uid=c['entity_uid'])['aliases'])

    def test_legacy_save_assigns_stable_identity_without_renumbering(self):
        from campaigns import load_save
        with tempfile.TemporaryDirectory() as folder:
            Path(folder,'legacy.json').write_text(json.dumps({'characters':[{'id':42,'name':'旧角色','role':'PC','hp':20,'san':40}]}),encoding='utf-8')
            load_save(main.DB_FILE,folder,'legacy.json')
        c=self.conn.execute('SELECT * FROM characters').fetchone()
        self.assertEqual(c['id'],42); self.assertTrue(c['entity_uid'].startswith('ent_'))

    def test_unrelated_json_cannot_replace_world(self):
        from campaigns import load_save
        self.char('保留的角色')
        before = world.snapshot(self.conn)
        with tempfile.TemporaryDirectory() as folder:
            for name, value in [('lock.json', {'version': 1, 'skills': {}}),
                                ('list.json', []), ('bad.json', {'nodes': 'wrong'}),
                                ('snapshot.json', {'schema_version': 2, 'world_snapshot': {}})]:
                Path(folder, name).write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_save(main.DB_FILE, folder, name)
        self.assertEqual(world.snapshot(self.conn), before)

    def test_campaign_listing_filters_unrelated_and_malformed_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'valid.json').write_text('{"nodes": [], "characters": []}', encoding='utf-8')
            (root / 'skills-lock.json').write_text('{"version":1}', encoding='utf-8')
            (root / 'broken.json').write_text('{', encoding='utf-8')
            campaigns = root / 'campaigns'
            (campaigns / 'story').mkdir(parents=True)
            (campaigns / 'ordinary').mkdir()
            (campaigns / 'story' / 'campaign.json').write_text('{"nodes": []}', encoding='utf-8')
            (campaigns / 'ordinary' / 'campaign.json').write_text('{"name":"not a story"}', encoding='utf-8')
            with patch.object(main, 'BASE_DIR', folder), patch.object(main, 'CAMPAIGNS_DIR', str(campaigns)):
                files = self.client.get('/api/campaigns').json()['files']
            self.assertEqual({f['path'] for f in files}, {'valid.json', 'campaigns/story'})

    def test_checkpoint_restores_identity_state_and_memory(self):
        c=self.char(); node=self.node()
        self.client.post('/api/game/checkpoint',json={'from_node_id':node})
        apply_branch(self.conn,self.draft(node,stat_changes=[{'entity_uid':c['entity_uid'],'hp_delta':-20}]))
        response=self.client.post('/api/game/rollback')
        self.assertEqual(response.status_code,200)
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],100)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0],0)

    def test_trigger_unknown_under_not_does_not_fire(self):
        tree={'op':'not','children':[{'type':'ai','value':'是否有剑'}]}
        self.assertFalse(trigger._eval_tree(tree,0,[],'',{'是否有剑':None}))

    def test_exhausted_decision_chain_cannot_trigger_under_not(self):
        providers.generation.configure(replace(providers.generation.settings,decision_provider='jev'))
        with patch.object(providers.JevDecisionProvider,'evaluate',side_effect=TimeoutError), \
                patch.object(providers.ApertusDecisionProvider,'evaluate',side_effect=TimeoutError):
            answers=trigger._batch_judge_ai(['是否有剑'],'审计场景','',self.conn)
        self.assertIsNone(answers['是否有剑'])
        tree={'op':'not','children':[{'type':'ai','value':'是否有剑'}]}
        self.assertFalse(trigger._eval_tree(tree,0,[],'',answers))

    def test_exhausted_decision_chain_keeps_entity_clarification(self):
        self.client.post('/api/world-entities',json={'name':'大宝剑','entity_type':'item'})
        self.client.post('/api/world-entities',json={'name':'小鸡剑','entity_type':'item'})
        providers.generation.configure(replace(providers.generation.settings,decision_provider='jev'))
        with patch.object(providers.JevDecisionProvider,'evaluate',side_effect=TimeoutError), \
                patch.object(providers.ApertusDecisionProvider,'evaluate',side_effect=TimeoutError):
            result=world.resolve_mention(self.conn,'剑','我要卖掉剑')
        self.assertEqual(result['status'],'clarification_required')
        self.assertIsNone(result['entity_uid'])

    def test_trigger_dynamic_state_condition(self):
        uid=self.char()['entity_uid']
        with atomic(self.conn): world.apply_state_changes(self.conn,[{'key':'poison','description':'中毒','value_type':'integer'}],
                     [{'entity_uid':uid,'state_key':'poison','value':3}],None)
        leaf={'type':'entity_state','value':{'entity_uid':uid,'state_key':'poison','operator':'ge','value':2}}
        self.assertTrue(trigger._eval_tree(leaf,0,[],'',{},conn=self.conn))

    def test_team_membership_and_unified_clock(self):
        c=self.char(); req={'label':'甲队','char_ids':str(c['id'])}
        first=self.client.post('/api/timelines',json=req); self.assertEqual(first.status_code,200)
        self.assertEqual(self.client.post('/api/timelines',json=req).status_code,409)
        token=self.client.get('/api/world').json()['state_token']
        self.assertEqual(self.client.post('/api/world/tick',json={'tick':5,'expected_token':token}).status_code,200)
        self.assertEqual(self.conn.execute('SELECT game_tick FROM timelines').fetchone()[0],5)

    def test_expansion_cannot_publish_unselected_draft(self):
        self.char(inventory='Key'); self.rule([{'type':'mod_stat','target':'PC','delta':-5}])
        node=self.draft(ready=False)
        self.assertEqual(self.commit(node).status_code,409)
        before=world.state_token(self.conn)
        with patch.object(agent,'_call_ai',return_value='Expanded preview'):
            response=self.client.post('/api/ai/expand-branch',json={'node_id':node})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(world.state_token(self.conn),before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events WHERE kind="branch_committed"').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT fire_count FROM triggers').fetchone()[0],0)
        state=self.client.get('/api/game/state').json()
        self.assertEqual(next(x for x in state['nodes'] if x['id']==node)['scene_phase'],'EXPANDED')
        self.assertEqual(self.commit(node).status_code,200)
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],95)
        self.assertEqual(next(x for x in self.client.get('/api/game/state').json()['nodes'] if x['id']==node)['scene_phase'],'COMMITTED')

    def test_failed_expansion_keeps_summary_and_never_commits(self):
        self.char(); n=self.draft(ready=False)
        events=['data: {"type":"text","content":"partial"}\n\n','data: {"type":"error","content":"offline"}\n\n']
        with patch.object(agent,'_stream_ai_sse',return_value=iter(events)):
            response=self.client.post('/api/ai/expand-branch/stream',json={'node_id':n})
        self.assertIn('error',response.text)
        self.assertEqual(self.commit(n).status_code,409)
        row=self.conn.execute('SELECT is_draft,expanded_content FROM nodes WHERE id=?',(n,)).fetchone()
        self.assertEqual(row['is_draft'],1); self.assertFalse(row['expanded_content'])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM wiki_jobs').fetchone()[0],0)

    def test_truncated_generation_never_stores_draft(self):
        node=self.node()
        with patch.object(agent,'_call_ai',return_value='{"branches":['):
            response=self.client.post('/api/ai/dynamic-options',json={'current_node_id':node,'player_action':'继续','action_type':'action'})
        self.assertEqual(response.json()['status'],'error')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0],0)

    def test_draft_cannot_be_logged_or_broadcast(self):
        node=self.draft()
        r=self.client.post('/api/game/log-scene-visit',json={'node_id':node,'node_name':'假想结果','option_text':'继续'})
        self.assertEqual(r.status_code,409)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM chronicle_log').fetchone()[0],0)

    def test_unselected_draft_cannot_be_the_source_for_next_action(self):
        node=self.draft()
        response=self.client.post('/api/ai/dynamic-options',json={'current_node_id':node,'player_action':'继续','action_type':'action'})
        self.assertEqual(response.status_code,409)

    def test_trigger_atomic_target_id_does_not_affect_namesake(self):
        a,b=self.char('守卫','NPC'),self.char('守卫','NPC')
        with atomic(self.conn):
            trigger._execute_actions(world.encode([{'type':'mod_stat','entity_uid':a['entity_uid'],'attr':'hp','delta':-5}]),self.conn,1,1,'大厅')
        self.assertEqual(self.conn.execute('SELECT hp FROM characters WHERE id=?',(a['id'],)).fetchone()[0],95)
        self.assertEqual(self.conn.execute('SELECT hp FROM characters WHERE id=?',(b['id'],)).fetchone()[0],100)

    def test_invalid_trigger_action_rolls_back_previous_action(self):
        c=self.char()
        with self.assertRaises(ValueError):
            with atomic(self.conn): trigger._execute_actions(world.encode([{'type':'mod_stat','entity_uid':c['entity_uid'],'delta':-5},
               {'type':'mod_npc','name':'不存在','field':'status','value':'dead'}]),self.conn,1,1,'大厅')
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],100)

    def test_npc_chat_commit_keeps_private_memory_and_idempotency(self):
        c=self.char('甲','NPC'); request={'entity_uid':c['entity_uid'],'player_message':'钟楼有密道','npc_reply':'我会记住', 'operation_key':'chat1'}
        with patch.object(agent,'_call_ai',return_value='{"trust_delta":2,"memory":"我知道钟楼有密道"}'):
            result=self.client.post('/api/ai/npc-chat/commit',json=request).json()
            second=self.client.post('/api/ai/npc-chat/commit',json=request).json()
            from chat_service import enrich_one
            enrich_one(main.DB_FILE)
        self.assertEqual(result['status'],'ok'); self.assertEqual(second['status'],'already_applied')
        row=self.conn.execute('SELECT * FROM entity_memories').fetchone(); self.assertEqual(row['visibility'],'entity:'+c['entity_uid'])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM npc_chat_logs').fetchone()[0],2)
        state=json.loads(self.conn.execute('SELECT state_desc FROM world_entities WHERE uid=?',(c['entity_uid'],)).fetchone()[0])
        self.assertEqual(state['emotion']['trust'],2)

    def test_stream_failure_does_not_commit_partial_json(self):
        node=self.node()
        events=['data: {"type":"text","content":"partial"}\n\n','data: {"type":"error","content":"offline"}\n\n']
        with patch.object(agent,'_stream_ai_sse',return_value=iter(events)):
            response=self.client.post('/api/ai/dynamic-options/stream',json={'current_node_id':node,'player_action':'继续','action_type':'action'})
        self.assertIn('error',response.text); self.assertNotIn('"type": "result"',response.text)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0],0)

    def test_map_key_in_another_team_cannot_unlock(self):
        c=self.char(inventory='青铜钥匙'); other=self.char('乙')
        room1=self.client.post('/api/map/rooms',json={'label':'大厅'}).json()['id']
        room2=self.client.post('/api/map/rooms',json={'label':'密室','x':200}).json()['id']
        self.client.post('/api/map/edges',json={'from_id':room1,'to_id':room2,'locked':True,'key_item':'青铜钥匙'})
        team=self.client.post('/api/timelines',json={'label':'乙队','char_ids':str(other['id']),'current_room_id':room1}).json()['id']
        from map_effects import apply_map_actions
        with self.assertRaises(ValueError):
            with atomic(self.conn): apply_map_actions(self.conn,{'map_actions':{'unlock_edge':{'from_room_id':room1,'to_room_id':room2,'key_used':'青铜钥匙'}}},room1,team)
        self.assertEqual(self.conn.execute('SELECT locked FROM map_edges').fetchone()[0],1)

    def test_removed_media_routes_and_config_redaction(self):
        paths={r.path for r in main.app.routes}
        self.assertFalse(any('stt' in p or 'generate-image' in p for p in paths))
        providers.generation.configure(replace(self.settings,api_key='secret_test',jev_key='jev_secret'))
        self.assertNotIn('secret_test',self.client.get('/api/config').text)
        self.assertNotIn('jev_secret',self.client.get('/api/config').text)

    def test_connection_diagnostic_returns_actionable_error(self):
        with patch.object(providers.generation, 'check_connection', side_effect=providers.ProviderError('dns', '无法解析服务域名')):
            result = self.client.post('/api/config/test').json()
        self.assertEqual(result, {'status': 'error', 'code': 'dns', 'message': '无法解析服务域名'})

    def test_generation_connection_failure_leaves_world_unchanged(self):
        from openai import APIConnectionError
        import httpx
        node = self.node()
        error = APIConnectionError(request=httpx.Request('POST', 'https://model.example/v1/chat/completions'))
        provider = providers.ApertusProvider(providers.Settings(base_url='https://model.example/v1', api_key='secret'))
        from unittest.mock import MagicMock
        client = MagicMock()
        client.chat.completions.create.side_effect = error
        provider._clients[('https://model.example/v1', 'secret')] = client
        token = world.state_token(self.conn)
        with patch.object(agent, 'generation', provider):
            result = self.client.post('/api/ai/dynamic-options', json={
                'current_node_id': node, 'player_action': '继续', 'action_type': 'action'}).json()
        self.assertEqual(result['status'], 'error')
        self.assertIn('model.example', result['message'])
        self.assertNotIn('secret', result['message'])
        self.assertEqual(world.state_token(self.conn), token)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0], 0)

    def test_empty_entity_updates_generate_drafts_in_both_response_modes(self):
        from agent_operations import sse
        node = self.node()
        token = world.state_token(self.conn)
        for value in ({}, [], None, '', '守卫放松了警惕'):
            for stream in (False, True):
                with self.subTest(value=value, stream=stream):
                    raw = summary_json({'branches': [{'text': '继续', 'node_name': '结果',
                        'node_content': '灯光照亮大厅。', 'entity_updates': value}]})
                    with patch.object(agent, '_call_ai', return_value=raw), patch.object(
                            agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=raw)])):
                        response = self.client.post('/api/ai/dynamic-options' + ('/stream' if stream else ''),
                            json={'current_node_id': node, 'player_action': '观察灯光', 'action_type': 'action'})
                    self.assertEqual(response.status_code, 200, response.text)
                    if stream:
                        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
                        self.assertEqual([e['type'] for e in events], ['result'], response.text)
                        result = events[0]['data']
                    else:
                        result = response.json()
                    self.assertEqual(result['status'], 'success', result)
                    draft = result['new_options'][0]['next_node_id']
                    expected = value if isinstance(value, str) else ''
                    pending = json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (draft,)).fetchone()[0])
                    self.assertEqual(pending['entity_updates'], expected)
                    self.assertEqual(result['new_options'][0]['pending_entity_updates'], expected)
                    self.assertEqual(world.state_token(self.conn), token)
                    self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0], 0)

    def test_nonempty_invalid_entity_updates_reject_all_drafts(self):
        node = self.node()
        token = world.state_token(self.conn)
        valid = {'text': '继续', 'node_name': '结果', 'node_content': '灯光照亮大厅。'}
        for value in ({'guard': 'angry'}, ['guard changed'], 0, False):
            with self.subTest(value=value):
                raw = summary_json({'branches': [valid, {**valid, 'entity_updates': value}]})
                with patch.object(agent, '_call_ai', return_value=raw):
                    result = self.client.post('/api/ai/dynamic-options', json={
                        'current_node_id': node, 'player_action': '观察灯光', 'action_type': 'action'}).json()
                self.assertEqual(result['status'], 'error')
                self.assertEqual(result['new_options'], [])
                self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0], 0)
                self.assertEqual(world.state_token(self.conn), token)

    def test_empty_entity_updates_can_be_expanded_and_committed(self):
        node = self.draft(entity_updates={})
        result = apply_branch(self.conn, node)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['entity_updates'], '')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0], 1)


    def rule(self, actions, **extra):
        req={'label':'Test rule','mode':'passive','conditions':[{'type':'item','value':'Key'}], 'actions':actions, **extra}
        response=self.client.post('/api/game/trigger',json=req)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['id']

    def commit(self,node,key='choice',**extra):
        return self.client.post('/api/game/commit-scene',json={'node_id':node,'operation_key':key,'option_text':'Continue',**extra})

    def test_preset_rules_commit_once_on_retry(self):
        self.char(inventory='Key'); n=self.node()
        tid=self.rule([{'type':'mod_stat','target':'PC','attr':'hp','delta':-5}])
        first=self.commit(n); second=self.commit(n)
        self.assertEqual(first.status_code,200,first.text)
        self.assertEqual(second.json()['status'],'already_applied')
        self.assertEqual(first.json()['event_id'],second.json()['event_id'])
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],95)
        self.assertEqual(self.conn.execute('SELECT fire_count FROM triggers WHERE id=?',(tid,)).fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM chronicle_log').fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM wiki_jobs').fetchone()[0],1)
        self.assertEqual(self.commit(n,option_text='Different').status_code,409)

    def test_generated_rules_only_run_on_commit(self):
        c=self.char(inventory='Key')
        tid=self.rule([{'type':'mod_stat','target':'PC','attr':'hp','delta':-5}])
        n=self.draft(stat_changes=[{'entity_uid':c['entity_uid'],'hp_delta':-10}])
        self.assertEqual(self.conn.execute('SELECT fire_count FROM triggers WHERE id=?',(tid,)).fetchone()[0],0)
        first=self.commit(n); second=self.commit(n,key='retry-with-another-key')
        self.assertEqual(first.status_code,200,first.text)
        self.assertEqual(second.json()['status'],'already_applied')
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],85)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events WHERE kind="trigger_fired"').fetchone()[0],1)

    def test_trigger_failure_rolls_back_generated_commit_and_queue(self):
        c=self.char(inventory='Key')
        self.rule([{'type':'mod_stat','target':'PC','delta':-5}, {'type':'mod_npc','name':'Missing','field':'status','value':'dead'}])
        n=self.draft(stat_changes=[{'entity_uid':c['entity_uid'],'hp_delta':-10}])
        before=world.state_token(self.conn)
        response=self.commit(n)
        self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(world.state_token(self.conn),before)
        self.assertEqual(self.conn.execute('SELECT is_draft FROM nodes WHERE id=?',(n,)).fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM wiki_jobs').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events WHERE kind="branch_committed"').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT fire_count FROM triggers').fetchone()[0],0)

    def test_squad_rule_changes_only_its_members_and_memory(self):
        a=self.char('A',inventory='Key'); b=self.char('B',inventory='Key'); n=self.node()
        def team(c):
            r=self.client.post('/api/timelines',json={'label':str(c['id']),'char_ids':str(c['id']),'current_node_id':n})
            self.assertEqual(r.status_code,200,r.text); return r.json()['id']
        ta,tb=team(a),team(b)
        self.rule([{'type':'mod_stat','target':'PC','delta':-5},{'type':'add_memory','text':'A-only fact'}],timeline_id=ta)
        self.assertEqual(self.commit(n,timeline_id=tb).status_code,200)
        self.assertEqual(self.conn.execute('SELECT fire_count FROM triggers').fetchone()[0],0)
        response=self.commit(n,key='team-a',timeline_id=ta)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual([r[0] for r in self.conn.execute('SELECT hp FROM characters ORDER BY id')],[95,100])
        self.assertIn('A-only fact',self.conn.execute('SELECT memory FROM timelines WHERE id=?',(ta,)).fetchone()[0])
        self.assertNotIn('A-only fact',self.conn.execute('SELECT memory FROM timelines WHERE id=?',(tb,)).fetchone()[0])

    def test_shared_parent_drafts_are_scoped_and_other_party_pending_survives(self):
        a=self.char('A'); b=self.char('B'); n=self.node()
        ta=self.client.post('/api/timelines',json={'label':'A','char_ids':str(a['id']),'current_node_id':n}).json()['id']
        tb=self.client.post('/api/timelines',json={'label':'B','char_ids':str(b['id']),'current_node_id':n}).json()['id']
        def draft(tl):
            with atomic(self.conn):
                return agent._post_process_dynamic_result(self.conn,{'branches':[{'text':str(tl),'node_name':'New','node_content':'New scene'}]},'Hall','Go',n,timeline_id=tl)[0][0]['next_node_id']
        na,nb=draft(ta),draft(tb)
        state=self.client.get('/api/game/state').json()
        parent=next(x for x in state['nodes'] if x['id']==n)
        self.assertEqual(parent['options'],[])
        self.assertEqual({x['timeline_id'] for x in parent['all_options']},{ta,tb})
        with patch.object(agent,'_call_ai',return_value='A expanded'):
            expanded=self.client.post('/api/ai/expand-branch',json={'node_id':na,'timeline_id':ta})
        self.assertEqual(expanded.status_code,200,expanded.text)
        self.assertEqual(self.commit(na,timeline_id=ta).status_code,200)
        self.assertTrue(self.conn.execute('SELECT id FROM pending_effects WHERE node_id=?',(nb,)).fetchone())
        self.assertEqual(self.commit(nb,timeline_id=ta,key='wrong').status_code,409)

    def test_forced_navigation_is_committed_without_frontend(self):
        self.char(inventory='Key'); n=self.node(); target=self.node()
        self.rule([],mode='hard',target_node_id=target)
        response=self.commit(n)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['trigger_results']['navigation'],target)
        state=self.client.get('/api/game/state').json()
        self.assertEqual(state['current_node_id'],target)
        self.assertEqual(self.commit(n).json()['status'],'already_applied')
        self.assertEqual(self.client.get('/api/game/state').json()['current_node_id'],target)

    def test_conflicting_forced_rules_roll_back_preset(self):
        self.char(inventory='Key'); n=self.node(); a=self.node(); b=self.node()
        self.rule([],mode='hard',target_node_id=a); self.rule([],mode='hard',target_node_id=b)
        before=world.state_token(self.conn)
        response=self.commit(n)
        self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(world.state_token(self.conn),before)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM wiki_jobs').fetchone()[0],0)

    def test_chat_retains_memory_emotion_and_runs_rule_once(self):
        self.char('PC',inventory='Key'); c=self.char('Guard','NPC'); n=self.node()
        self.client.post('/api/player/state',json={'current_scene_id':n})
        self.rule([{'type':'mod_stat','target':'PC','delta':-5}])
        req={'entity_uid':c['entity_uid'],'player_message':'Secret','npc_reply':'Remembered','operation_key':'chat-rule'}
        with patch.object(agent,'_call_ai',return_value='{"trust_delta":2,"memory":"Secret"}'):
            first=self.client.post('/api/ai/npc-chat/commit',json=req)
            second=self.client.post('/api/ai/npc-chat/commit',json=req)
            from chat_service import enrich_one
            enrich_one(main.DB_FILE)
        self.assertEqual(first.status_code,200,first.text)
        self.assertEqual(json.loads(self.conn.execute('SELECT state_desc FROM world_entities WHERE uid=?',(c['entity_uid'],)).fetchone()[0])['emotion']['trust'],2)
        self.assertEqual(second.json()['status'],'already_applied')
        self.assertEqual(self.conn.execute('SELECT hp FROM characters WHERE role="PC"').fetchone()[0],95)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM entity_memories').fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM npc_chat_logs').fetchone()[0],2)

    def test_durable_wiki_job_retries_and_finishes(self):
        from wiki_jobs import run_one
        self.char(); response=self.commit(self.node())
        self.assertEqual(response.status_code,200,response.text)
        with patch('wiki_service.maintain_wiki',side_effect=RuntimeError('offline')): self.assertTrue(run_one(main.DB_FILE))
        row=self.conn.execute('SELECT * FROM wiki_jobs').fetchone()
        self.assertEqual((row['status'],row['attempts']),('pending',1))
        self.conn.execute('UPDATE wiki_jobs SET next_attempt=0'); self.conn.commit()
        with patch('wiki_service.maintain_wiki',return_value=True): self.assertTrue(run_one(main.DB_FILE))
        row=self.conn.execute('SELECT * FROM wiki_jobs').fetchone()
        self.assertEqual((row['status'],row['attempts']),('done',2))



class ProviderTests(unittest.TestCase):
    def test_connection_error_distinguishes_dns_tls_timeout_and_auth(self):
        import httpx, socket, ssl
        from openai import APIConnectionError, APITimeoutError, AuthenticationError
        request = httpx.Request('POST', 'https://model.example/v1')
        for cause, code in [(socket.gaierror('dns failed'), 'dns'),
                            (ssl.SSLCertVerificationError('CERTIFICATE_VERIFY_FAILED'), 'tls'),
                            (ConnectionRefusedError('refused'), 'refused')]:
            error = APIConnectionError(request=request)
            error.__cause__ = cause
            result = providers.provider_error(error, 'https://user:secret@model.example/v1?key=private')
            self.assertEqual(result.code, code)
            self.assertIn('model.example', str(result))
            self.assertNotIn('secret', str(result)); self.assertNotIn('private', str(result))
        self.assertEqual(providers.provider_error(APITimeoutError(request=request), 'https://model.example').code, 'timeout')
        error = AuthenticationError('secret upstream body', response=httpx.Response(401, request=request), body={})
        result = providers.provider_error(error, 'https://model.example')
        self.assertEqual(result.code, 'http_401'); self.assertNotIn('secret', str(result))

    def test_connection_check_validates_configured_model(self):
        from unittest.mock import MagicMock
        provider = providers.ApertusProvider(providers.Settings(model='expected'))
        client = MagicMock()
        client.__enter__.return_value = client
        client.models.list.return_value = [SimpleNamespace(id='other')]
        with patch('providers.OpenAI', return_value=client):
            with self.assertRaises(providers.ProviderError) as result:
                provider.check_connection()
            self.assertEqual(result.exception.code, 'model_missing')
            client.models.list.return_value = [SimpleNamespace(id='expected')]
            self.assertEqual(provider.check_connection()['status'], 'success')
            client.chat.completions.create.assert_not_called()

    def test_stream_network_failure_closes_stream_and_reports_error(self):
        import httpx
        class BrokenStream:
            closed = False
            def __iter__(self):
                raise httpx.ReadError('network disconnected')
            def close(self): self.closed = True
        stream = BrokenStream()
        with self.assertRaises(providers.ProviderError):
            list(providers.ApertusProvider._checked_stream(stream, 'https://model.example/v1'))
        self.assertTrue(stream.closed)

    def test_jev_request_protocol_and_typed_answer(self):
        old=providers.generation.settings
        providers.generation.configure(replace(old,jev_key='test'))
        response=SimpleNamespace(__enter__=lambda s:s,__exit__=lambda *args:None)
        import io
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
        body={'answers':{'entity':{'type':'choice','choice':'a','probabilities':{'a':.9,'unknown':.1},'confidence':.8}}}
        try:
            with patch('urllib.request.urlopen',return_value=Response(json.dumps(body).encode())) as call:
                result=providers.JevDecisionProvider().evaluate({'mention':'剑'},{'entity':{'type':'choice','criteria':{'a':'大宝剑','unknown':'不确定'},'instructions':'选择'}})
                sent=json.loads(call.call_args[0][0].data)
            self.assertEqual(sent['model'],old.jev_model); self.assertEqual(result['entity'].value,'a')
        finally: providers.generation.configure(old)

    def test_jev_failure_falls_back_to_8b(self):
        old=providers.generation.settings; providers.generation.configure(replace(old,decision_provider='jev',jev_key=''))
        try:
            with patch.object(providers.ApertusDecisionProvider,'evaluate',return_value={'q':providers.DecisionResult(value='a',status='ok',provider='apertus')}):
                result=providers.evaluate({}, {'q':{'type':'choice','criteria':{'a':'继续','unknown':'未知'}}})
            self.assertTrue(result['q'].fallback)
            self.assertEqual(result['q'].provider,'apertus-8b')
        finally: providers.generation.configure(old)

    def test_generated_confidence_is_not_probability(self):
        answer=providers._answer({'type':'choice','criteria':{'a':'甲'}},{'choice':'a','confidence':1,'evidence':'明确事实'},'apertus')
        self.assertIsNone(answer.confidence); self.assertEqual(answer.probabilities,{})

    def test_small_model_uncertainty_falls_back_to_70b(self):
        old=providers.generation.settings; providers.generation.configure(replace(old,decision_provider='apertus-8b'))
        try:
            with patch.object(providers.ApertusDecisionProvider,'evaluate',side_effect=[
                {'q':providers.DecisionResult(value=.5,status='ok',provider='apertus-8b')},
                {'q':providers.DecisionResult(value=1,status='ok',provider='apertus')}]) as calls:
                result=providers.evaluate({}, {'q':{'type':'noul','instructions':'有毒吗'}})
            self.assertEqual(calls.call_count,2); self.assertTrue(result['q'].fallback); self.assertEqual(result['q'].value,1)
        finally: providers.generation.configure(old)

    def test_stream_requires_normal_completion(self):
        chunk=SimpleNamespace(choices=[SimpleNamespace(finish_reason=None)])
        with self.assertRaises(providers.InvalidOutput): list(providers.ApertusProvider._checked_stream(iter([chunk])))


if __name__=='__main__': unittest.main()
