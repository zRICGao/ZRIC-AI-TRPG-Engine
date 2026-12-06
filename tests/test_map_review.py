from inference_fixtures import summary_json, prepare_first
"""Offline spatial identity, review, topology and transactional map regression."""
import copy
import json
import unittest
import uuid
from unittest.mock import patch

import test_world as h
import map as maps
import map_review as review
import npc_review
from database import atomic
from providers import DecisionResult


class MapTests(unittest.TestCase):
    tearDown=h.WorldTests.tearDown
    char=h.WorldTests.char
    node=h.WorldTests.node

    def setUp(self):
        h.WorldTests.setUp(self)
        self.parent=self.node()
        self.origin=self.room('大厅',floor=3)
        self.assertEqual(self.client.post(f'/api/map/move?room_id={self.origin}' + '&expected_token=' + __import__('world').state_token(self.conn)).status_code,200)

    def room(self,label='储藏室',**kwargs):
        response=self.client.post('/api/map/rooms',json={'label':label,**kwargs})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['id']

    def edge(self,a,b,**kwargs):
        response=self.client.post('/api/map/edges',json={'from_id':a,'to_id':b,**kwargs})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['id']

    def judge(self,decision='create',arrival='stay'):
        def evaluate(state,questions):
            return {key:DecisionResult(value=('ok' if 'ok' in q['criteria'] else arrival if key.endswith(':arrival') else
                     decision(key,q) if callable(decision) else decision),status='ok',provider='test',evidence='独立地点与通道证据明确')
                    for key,q in questions.items()}
        return patch.object(review,'evaluate',side_effect=evaluate)

    def model(self,system,user,**kwargs):
        data=json.loads(user)
        branches=copy.deepcopy(data['branches'])
        for branch in branches:
            branch['node_content']='队伍进入了目标区域。' if (branch.get('map_actions') or {}).get('movement') else '队伍留在原位观察。'
        return json.dumps({'branches':branches},ensure_ascii=False)

    def generate(self,actions,decision='create',arrival='stay',stream=False,body=None,**extras):
        body=body or {'current_node_id':self.parent,'player_action':'检查通道','action_type':'mixed','operation_key':uuid.uuid4().hex}
        branch={'text':'继续','node_name':'区域线索','node_content':'队伍发现了一片区域。','map_actions':actions,**extras}
        raw=summary_json({'branches':[branch]},ensure_ascii=False)
        from agent_operations import sse
        def generate(system,user,**kwargs):
            return self.model(system,user,**kwargs) if '修正器' in system else raw
        with self.judge(decision,arrival) as classify,patch.object(h.agent,'_call_ai',side_effect=generate),patch.object(
                h.agent,'_stream_ai_sse',return_value=iter([sse('done',full_text=raw)])):
            response=self.client.post('/api/ai/dynamic-options'+('/stream' if stream else ''),json=body)
            self.assertEqual(response.status_code,200,response.text)
            if stream:
                event=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')][-1]
                self.assertEqual(event['type'],'result')
                data=event['data']
            else:
                data=response.json()
            result=prepare_first(self.client,data,body.get('timeline_id'))
            self.last_review_call_count=classify.call_count
            return result,body

    def commit(self,result,timeline=None):
        self.assertEqual(result['status'],'success',result)
        node=result['node_id'] if 'node_id' in result else result['new_options'][0]['next_node_id']
        with patch.object(h.agent,'_call_ai',return_value='已审核的最终叙事。'):
            expanded=self.client.post('/api/ai/expand-branch',json={'node_id':node,'timeline_id':timeline})
        self.assertEqual(expanded.status_code,200,expanded.text)
        response=self.client.post('/api/game/commit-scene',json={'node_id':node,'timeline_id':timeline,'operation_key':'map:'+str(node)})
        self.assertEqual(response.status_code,200,response.text)
        return response.json(),node

    def current(self,timeline=None):
        from spatial import current_room
        return current_room(self.conn,timeline)

    def test_discover_inherits_floor_without_entering_or_binding_wrong_scene(self):
        result,_=self.generate({'new_room':{'label':'密室','description':'墙后的独立房间'}})
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],1)
        committed,node=self.commit(result)
        uid=committed['map_result']['new_room']['room_id']
        row=self.conn.execute('SELECT * FROM map_rooms WHERE id=?',(uid,)).fetchone()
        self.assertEqual((row['floor'],row['state'],row['node_id']),(3,'discovered',None))
        self.assertEqual(self.current(),self.origin)
        self.assertEqual(self.conn.execute('SELECT room_id FROM scene_locations WHERE node_id=?',(node,)).fetchone()[0],self.origin)

    def test_create_and_enter_updates_party_and_scene_binding_once(self):
        char=self.char()
        self.client.post(f'/api/map/move?room_id={self.origin}' + '&expected_token=' + __import__('world').state_token(self.conn))
        actions={'new_room':{'ref':'secret','label':'密室'},'movement':{'target_room_ref':'secret'}}
        result,body=self.generate(actions,stream=True)
        committed,node=self.commit(result)
        uid=committed['map_result']['new_room']['room_id']
        self.assertEqual(self.current(),uid)
        self.assertEqual(h.world.resolve_entity(self.conn,uid=char['entity_uid'])['room_id'],uid)
        row=self.conn.execute('SELECT * FROM map_rooms WHERE id=?',(uid,)).fetchone()
        self.assertEqual((row['state'],row['floor'],row['node_id']),('explored',3,node))
        before=self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0]
        repeated=self.client.post('/api/ai/apply-branch-effects',json={'node_id':node})
        self.assertEqual(repeated.json()['status'],'already_applied')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],before)
        with patch.object(h.agent,'_call_ai',side_effect=AssertionError('retry must not generate')):
            self.assertEqual(self.client.post('/api/ai/dynamic-options',json=body).status_code,409)

    def test_inferred_arrival_repairs_the_candidate_before_display(self):
        result,_=self.generate({'new_room':{'label':'密室'}},arrival='enter')
        self.assertEqual(result['status'],'success',result)
        committed,_=self.commit(result)
        self.assertEqual(self.current(),committed['map_result']['new_room']['room_id'])

    def test_alias_reuses_existing_room_without_overwriting_description(self):
        old=self.room('酒馆地下室',floor=3,aliases=['老板的储藏间'],description='原有酒桶与机关')
        self.edge(self.origin,old)
        result,_=self.generate({'new_room':{'label':'老板的储藏间','description':'模型新编的房间'}},decision=f'reveal:{old}',arrival='enter')
        committed,_=self.commit(result)
        self.assertIsNone(committed['map_result']['new_room'])
        self.assertEqual(self.current(),old)
        self.assertEqual(self.conn.execute('SELECT description FROM map_rooms WHERE id=?',(old,)).fetchone()[0],'原有酒桶与机关')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],2)

    def test_hidden_existing_passage_is_revealed_not_recreated(self):
        target=self.room('密室',floor=3)
        edge=self.edge(self.origin,target,discovered=False)
        result,_=self.generate({'new_room':{'label':'密室'},'movement':{'target_room_ref':'new_room'}},decision=f'reveal:{target}')
        self.commit(result)
        self.assertEqual(self.current(),target)
        self.assertEqual(self.conn.execute('SELECT discovered FROM map_edges WHERE id=?',(edge,)).fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_edges').fetchone()[0],1)

    def test_known_actions_are_preflighted_without_model_review(self):
        target=self.room('走廊',floor=3,state='discovered');self.edge(self.origin,target)
        result,_=self.generate({'movement':{'target_room_id':target}})
        self.assertEqual(self.last_review_call_count,0)
        self.commit(result)
        self.assertEqual(self.current(),target)

    def test_same_names_on_different_floors_can_be_distinct(self):
        self.room('走廊',floor=1)
        result,_=self.generate({'new_room':{'label':'走廊'}})
        committed,_=self.commit(result)
        self.assertEqual(committed['map_result']['new_room']['floor'],3)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM map_rooms WHERE label='走廊'").fetchone()[0],2)

    def test_cross_floor_connection_requires_explicit_type(self):
        result,_=self.generate({'new_room':{'label':'阁楼','floor':4,'edge_type':'stairs'},'movement':{'target_room_ref':'new_room'}})
        committed,_=self.commit(result)
        uid=committed['map_result']['new_room']['room_id']
        self.assertEqual(self.conn.execute('SELECT floor FROM map_rooms WHERE id=?',(uid,)).fetchone()[0],4)
        self.assertEqual(self.conn.execute('SELECT edge_type FROM map_edges WHERE to_id=?',(uid,)).fetchone()[0],'stairs')
        invalid,_=self.generate({'new_room':{'label':'屋顶','floor':5}})
        self.assertEqual(invalid['status'],'review_required')
        self.assertNotIn('create',invalid['entries'][0]['options'])

    def test_other_floor_does_not_collide_and_crowded_canvas_can_expand(self):
        for x,y in ((160,0),(0,120),(-160,0),(0,-120)):
            self.room('楼下',floor=1,x=x,y=y)
        with atomic(self.conn): uid=maps.auto_place_room(self.conn,1,self.origin,'同层新房',None)
        self.assertEqual(self.conn.execute('SELECT x,y,floor FROM map_rooms WHERE id=?',(uid,)).fetchone()[:],(160,0,3))
        for x,y in ((0,120),(-160,0),(0,-120)):
            self.room('当前层',floor=3,x=x,y=y)
        with atomic(self.conn): second=maps.auto_place_room(self.conn,1,self.origin,'更远处新房',None)
        self.assertIsNotNone(second)

    def test_auto_helper_and_edge_api_reject_cross_map_connections(self):
        other=self.room('另一张地图',map_id=2,floor=3)
        with self.assertRaises(ValueError): maps.auto_place_room(self.conn,2,self.origin,'错误新房',None)
        self.assertEqual(self.client.post('/api/map/edges',json={'map_id':1,'from_id':self.origin,'to_id':other}).status_code,422)

    def test_unknown_map_review_resolves_explicit_identity_and_arrival(self):
        result,_=self.generate({'new_room':{'label':'密室'}},decision='unknown',arrival='unknown',stream=True)
        self.assertEqual(result['status'],'review_required')
        url=f"/api/ai/map-reviews/{result['review_id']}/resolve"
        choices={'map:0':'create','map:0:arrival':'enter'}
        with self.judge(),patch.object(h.agent,'_call_ai',side_effect=self.model):
            resolved=self.client.post(url,json={'choices':choices,'operation_key':'choice'})
        self.assertEqual(resolved.status_code,200,resolved.text)
        self.assertEqual(self.client.post(url,json={'choices':choices,'operation_key':'choice'}).json(),resolved.json())
        self.commit(resolved.json())

    def test_omit_rewrites_spatial_story_without_changing_other_effects(self):
        char=self.char()
        result,_=self.generate({'new_room':{'label':'多余角落'}},decision='omit',
            stat_changes=[{'entity_uid':char['entity_uid'],'hp_delta':-2}])
        self.assertEqual(result['status'],'success',result)
        self.commit(result)
        self.assertEqual(self.current(),self.origin)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT hp FROM characters').fetchone()[0],98)

    def test_impossible_movement_is_not_shown_as_ready_candidate(self):
        far=self.room('远方',floor=3)
        result,_=self.generate({'movement':{'target_room_id':far}},decision='unknown')
        self.assertEqual(result['status'],'review_required')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events').fetchone()[0],0)

    def test_map_review_seal_staleness_and_legacy_drafts(self):
        result,_=self.generate({'new_room':{'label':'密室'}})
        node=result['new_options'][0]['next_node_id']
        fx=json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',(node,)).fetchone()[0])
        fx['map_actions']['new_room']['label']='篡改地点'
        with atomic(self.conn): self.conn.execute('UPDATE pending_effects SET payload=? WHERE node_id=?',(h.world.encode(fx),node))
        with patch.object(h.agent,'_call_ai',side_effect=AssertionError('must reject before generation')):
            self.assertEqual(self.client.post('/api/ai/expand-branch',json={'node_id':node}).status_code,409)
        result,_=self.generate({'new_room':{'label':'新密室'}},decision='unknown')
        self.room('世界已变化',floor=3)
        self.assertEqual(self.client.post(f"/api/ai/map-reviews/{result['review_id']}/resolve",json={
            'choices':{'map:0':'create','map:0:arrival':'stay'},'operation_key':'stale'}).status_code,409)

    def test_auto_room_endpoint_cannot_bypass_review_or_duplicate_retries(self):
        body={'map_id':1,'parent_room_id':self.origin,'label':'密室','node_id':self.parent}
        self.assertEqual(self.client.post('/api/map/auto-room',json=body).status_code,422)
        body['operation_key']='auto-room'
        with self.judge():
            created=self.client.post('/api/map/auto-room',json=body)
            replay=self.client.post('/api/map/auto-room',json=body)
        self.assertEqual(created.status_code,200,created.text)
        self.assertEqual(created.json()['outcome'],'created',created.text)
        self.assertEqual(replay.json(),created.json())
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],2)

    def test_manual_move_and_clear_synchronize_only_acting_party(self):
        a=self.char('甲');b=self.char('乙')
        team=self.client.post('/api/timelines',json={'label':'A','char_ids':str(a['id']),'current_node_id':self.parent}).json()['id']
        target=self.room('队伍地点',floor=3)
        self.client.post(f'/api/map/move?room_id={target}&timeline_id={team}' + '&expected_token=' + __import__('world').state_token(self.conn))
        self.assertEqual(h.world.resolve_entity(self.conn,uid=a['entity_uid'])['room_id'],target)
        self.assertNotEqual(h.world.resolve_entity(self.conn,uid=b['entity_uid'])['room_id'],target)
        self.client.post(f'/api/map/move?timeline_id={team}' + '&expected_token=' + __import__('world').state_token(self.conn))
        self.assertIsNone(h.world.resolve_entity(self.conn,uid=a['entity_uid'])['room_id'])

    def test_delete_room_clears_positions_bindings_and_edges(self):
        char=self.char();self.client.post(f'/api/map/move?room_id={self.origin}' + '&expected_token=' + __import__('world').state_token(self.conn))
        from spatial import bind_scene
        with atomic(self.conn): bind_scene(self.conn,self.parent,self.origin)
        target=self.room('走廊',floor=3);self.edge(self.origin,target)
        response=self.client.delete(f'/api/map/rooms/{self.origin}')
        self.assertEqual(response.status_code,200)
        self.assertIsNone(self.current())
        self.assertIsNone(h.world.resolve_entity(self.conn,uid=char['entity_uid'])['room_id'])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM scene_locations').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_edges').fetchone()[0],0)

    def test_invalid_import_is_atomic_and_valid_import_clears_old_references(self):
        char=self.char();self.client.post(f'/api/map/move?room_id={self.origin}' + '&expected_token=' + __import__('world').state_token(self.conn))
        before=h.world.state_token(self.conn)
        invalid={'map_rooms':[{'id':77,'label':'新地图','floor':1}], 'map_edges':[{'from_id':77,'to_id':999}]}
        self.assertEqual(self.client.post('/api/map/import-file',json=invalid).status_code,422)
        self.assertEqual(h.world.state_token(self.conn),before)
        valid={**invalid,'map_edges':[]}
        self.assertEqual(self.client.post('/api/map/import-file',json=valid).status_code,200)
        self.assertIsNone(self.current())
        self.assertIsNone(h.world.resolve_entity(self.conn,uid=char['entity_uid'])['room_id'])

    def test_rename_preserves_alias_and_rejects_stale_editor(self):
        row=dict(self.conn.execute('SELECT * FROM map_rooms WHERE id=?',(self.origin,)).fetchone())
        token=h.world.state_token(self.conn)
        body={**row,'label':'旧大厅新名称','expected_token':token};body.pop('aliases')
        self.assertEqual(self.client.put(f'/api/map/rooms/{self.origin}',json=body).status_code,200)
        self.assertEqual(self.client.put(f'/api/map/rooms/{self.origin}',json=body).status_code,409)
        self.assertIn('大厅',json.loads(self.conn.execute('SELECT aliases FROM map_rooms WHERE id=?',(self.origin,)).fetchone()[0]))

    def test_full_registry_recall_includes_undiscovered_and_nonlocal_places(self):
        target=self.room('古井下的仓库',floor=3,aliases=['旧仓'],description='独特的青铜水车')
        for i in range(25): self.room(f'普通区域{i}',floor=3)
        result,_=self.generate({'new_room':{'label':'旧仓','description':'青铜水车'}},decision='unknown')
        self.assertIn(target,[c['room_id'] for c in result['entries'][0]['candidates']])

    def test_squad_create_and_enter_does_not_move_other_party(self):
        member=self.char('分队成员')
        team=self.client.post('/api/timelines',json={'label':'A','char_ids':str(member['id']),'current_node_id':self.parent}).json()['id']
        self.client.post(f'/api/map/move?room_id={self.origin}&timeline_id={team}' + '&expected_token=' + __import__('world').state_token(self.conn))
        result,_=self.generate({'new_room':{'label':'队伍密室'},'movement':{'target_room_ref':'new_room'}},
            body={'current_node_id':self.parent,'timeline_id':team,'player_action':'进门','action_type':'action'})
        committed,_=self.commit(result,timeline=team)
        self.assertEqual(self.current(team),committed['map_result']['new_room']['room_id'])
        self.assertEqual(self.current(),self.origin)

    def test_auto_enter_retry_returns_original_room_after_position_changed(self):
        body={'map_id':1,'parent_room_id':self.origin,'label':'密室','node_id':self.parent,'enter':True,'operation_key':'auto-enter'}
        with self.judge():
            first=self.client.post('/api/map/auto-room',json=body)
            second=self.client.post('/api/map/auto-room',json=body)
        self.assertEqual(first.status_code,200,first.text)
        self.assertEqual(first.json(),second.json())
        self.assertEqual(self.current(),first.json()['id'])

    def test_export_import_preserves_multiple_scene_bindings(self):
        from spatial import bind_scene
        other=self.node()
        with atomic(self.conn):
            bind_scene(self.conn,self.parent,self.origin);bind_scene(self.conn,other,self.origin)
        data=self.client.post('/api/map/export-file').json()['data']
        self.assertEqual(len(data['scene_locations']),2)
        response=self.client.post('/api/map/import-file',json=data)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM scene_locations').fetchone()[0],2)

    def test_selected_omit_needs_no_repair_generation_or_partial_map_writes(self):
        result, _ = self.generate({'new_room': {'label': '密室'}}, decision='omit')
        self.assertEqual(result['status'], 'success', result)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0], 1)
        fx=json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (result['node_id'],)).fetchone()[0])
        self.assertIsNone(fx['map_actions'])
        self.assertEqual(fx['review_decisions'][0]['decision'], 'omit')

    def test_snapshot_rollback_invalidates_map_approvals_and_keeps_map_facts(self):
        result,_=self.generate({'new_room':{'label':'密室'}},decision='unknown')
        snapshot=h.world.snapshot(self.conn)
        with atomic(self.conn): h.world.restore(self.conn,snapshot)
        response=self.client.post(f"/api/ai/map-reviews/{result['review_id']}/resolve",json={
            'choices':{'map:0':'create','map:0:arrival':'stay'},'operation_key':'after-rollback'})
        self.assertEqual(response.status_code,409)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM map_rooms').fetchone()[0],1)

    def test_ambiguous_existing_labels_are_resolved_before_movement(self):
        a=self.room('走廊',floor=3,state='explored');b=self.room('走廊',floor=2,state='explored')
        self.edge(self.origin,a)
        result,_=self.generate({'movement':{'target_room_label':'走廊'}},decision=f'reuse:{a}')
        self.commit(result)
        self.assertEqual(self.current(),a)
        self.assertNotEqual(self.current(),b)

    def test_locked_or_unrevealed_existing_path_cannot_be_entered(self):
        target=self.room('密室',floor=3)
        self.edge(self.origin,target,locked=True,key_item='钥匙')
        result,_=self.generate({'movement':{'target_room_id':target}},decision='unknown')
        self.assertEqual(result['status'],'review_required')
        self.assertEqual(self.current(),self.origin)

    def test_combined_npc_and_map_approval_seals_final_spatial_effects(self):
        result,_=self.generate({'new_room':{'label':'守卫室'},'movement':{'target_room_ref':'new_room'}},
            npc={'ref':'guard','name':'守卫'},npc_memories=[{'entity_uid':'guard','memory':'带旅客进门'}])
        committed,_=self.commit(result)
        self.assertIsNotNone(committed['spawned_npc'])
        self.assertEqual(self.current(),committed['map_result']['new_room']['room_id'])

    def test_dialogue_cannot_silently_drop_a_spatial_effect(self):
        result,_=self.generate({'new_room':{'label':'密室'}},body={
            'current_node_id':self.parent,'player_action':'交谈','action_type':'dialogue'})
        self.assertEqual(result['status'],'review_required',result)
        self.assertEqual(result['entries'][0]['mode'],'invalid')
        self.assertEqual(self.conn.execute('SELECT count(*) FROM world_events').fetchone()[0],0)

    def test_dialogue_existing_movement_also_requires_correction(self):
        target=self.room('相邻走廊',floor=3);self.edge(self.origin,target)
        result,_=self.generate({'movement':{'target_room_id':target}},body={
            'current_node_id':self.parent,'player_action':'交谈','action_type':'dialogue'})
        self.assertEqual(result['status'],'review_required',result)
        self.assertEqual(result['entries'][0]['mode'],'invalid')

    def test_omitted_area_does_not_require_an_irrelevant_arrival_choice(self):
        result,_=self.generate({'new_room':{'label':'背景角落'}},decision='omit',arrival='unknown')
        self.assertEqual(result['status'],'success',result)
        self.commit(result)
        self.assertEqual(self.current(),self.origin)

    def test_discover_existing_hidden_entrance_without_entering(self):
        target=self.room('密室',floor=3)
        edge=self.edge(self.origin,target,discovered=False)
        result,_=self.generate({'new_room':{'label':'密室'}},decision=f'reveal:{target}',arrival='stay')
        self.commit(result)
        self.assertEqual(self.current(),self.origin)
        self.assertEqual(self.conn.execute('SELECT discovered FROM map_edges WHERE id=?',(edge,)).fetchone()[0],1)
        self.assertEqual(self.conn.execute('SELECT state FROM map_rooms WHERE id=?',(target,)).fetchone()[0],'discovered')

    def test_legacy_invalid_cross_floor_passage_requires_correction(self):
        target=self.room('楼下',floor=1)
        with atomic(self.conn):
            self.conn.execute('INSERT INTO map_edges(map_id,from_id,to_id,edge_type) VALUES(1,?,?,\'normal\')',(self.origin,target))
        result,_=self.generate({'movement':{'target_room_id':target}},decision='unknown')
        self.assertEqual(result['status'],'review_required',result)
        self.assertEqual(self.current(),self.origin)


if __name__=='__main__': unittest.main()
