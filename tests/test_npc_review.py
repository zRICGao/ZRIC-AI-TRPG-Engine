from inference_fixtures import summary_json, prepare_first
"""NPC review contracts with isolated DBs and deterministic model doubles."""
import copy
import json
import unittest
import uuid
from unittest.mock import patch
import test_world as h
import npc_review as nr
from database import atomic
from providers import DecisionResult


class NPCReviewTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    char = h.WorldTests.char
    node = h.WorldTests.node

    def judge(self, decision='create'):
        def evaluate(state, questions):
            return {key: DecisionResult(value=('ok' if 'ok' in q['criteria'] else
                    decision(key, q) if callable(decision) else decision), status='ok', provider='test', evidence='参与当前互动')
                    for key, q in questions.items()}
        return patch.object(nr, 'evaluate', side_effect=evaluate)

    def branch(self, **effects):
        return {'text': '继续', 'node_name': '交谈', 'node_content': '有人前来交谈。', **effects}

    def request(self, branches, decision='create', stream=False, body=None):
        body = body or {'current_node_id': self.node(), 'player_action': '交谈', 'action_type': 'mixed',
                        'operation_key': uuid.uuid4().hex}
        raw = summary_json({'branches': branches}, ensure_ascii=False)
        def generate(system, user, **kwargs):
            if '候选分支修正器' not in system: return raw
            data = json.loads(user)
            fixed = copy.deepcopy(data['branches'])
            for branch in fixed:
                branch['node_content'] = '已按身份审核修正的叙事。'
                omitted = {e['ref'] for e in data['decisions'] if e['decision'] == 'omit'}
                for key in ('npc_memories', 'entity_changes', 'state_changes', 'stat_changes', 'emotion_deltas'):
                    branch[key] = [c for c in branch.get(key, []) if c.get('entity_uid') not in omitted and c.get('target_uid') not in omitted]
            return json.dumps({'branches': fixed}, ensure_ascii=False)
        from agent_operations import sse
        with self.judge(decision), patch.object(h.agent, '_call_ai', side_effect=generate), patch.object(
                h.agent, '_stream_ai_sse', return_value=iter([sse('done', full_text=raw)])):
            response = self.client.post('/api/ai/dynamic-options' + ('/stream' if stream else ''), json=body)
            self.assertEqual(response.status_code, 200, response.text)
            if stream:
                events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
                self.assertEqual(events[-1]['type'], 'result')
                data = events[-1]['data']
            else:
                data = response.json()
            return prepare_first(self.client, data, body.get('timeline_id')), body

    def expand_commit(self, result, confirm=False, timeline=None):
        self.assertEqual(result['status'], 'success', result)
        node = result['new_options'][0]['next_node_id']
        with patch.object(h.agent, '_call_ai', return_value='确认前的完整候选叙事。'):
            expanded = self.client.post('/api/ai/expand-branch', json={'node_id': node, 'timeline_id': timeline})
        self.assertEqual(expanded.status_code, 200, expanded.text)
        return self.client.post('/api/game/commit-scene', json={'node_id': node, 'timeline_id': timeline,
            'operation_key': 'commit-' + str(node), 'confirm_npc_additions': confirm})

    def count(self):
        return self.conn.execute('SELECT count(*) FROM characters').fetchone()[0]

    def test_reuse_preserves_identity_attributes_and_maps_relations_and_memory(self):
        char = self.char('王老板', 'NPC', '旧钥匙')
        branch = self.branch(npc={'ref': 'owner', 'name': '老王', 'hp': 1, 'backstory': '新编造的背景'},
            npc_memories=[{'entity_uid': 'owner', 'memory': '旅客向我问路'}],
            state_definitions=[{'key':'knows_owner','description':'知道身份','value_type':'boolean'}],
            state_changes=[{'entity_uid':char['entity_uid'],'target_uid':'owner','state_key':'knows_owner','value':True}])
        result, _ = self.request([branch], 'reuse:' + char['entity_uid'])
        committed = self.expand_commit(result)
        self.assertEqual(committed.status_code, 200, committed.text)
        self.assertEqual(self.count(), 1)
        row = self.conn.execute('SELECT * FROM characters WHERE entity_uid=?', (char['entity_uid'],)).fetchone()
        self.assertEqual((row['name'], row['hp'], row['inventory']), ('王老板', 100, '旧钥匙'))
        self.assertEqual(self.conn.execute('SELECT entity_uid FROM entity_memories').fetchone()[0], char['entity_uid'])
        self.assertEqual(h.world.entity_state_context(self.conn, char['entity_uid'])[0]['target_uid'], char['entity_uid'])

    def test_duplicates_across_fields_use_one_identity(self):
        branch = self.branch(npc={'ref':'a','name':'王老板'}, new_entities=[{'ref':'b','name':'老王','entity_type':'npc'}],
                             npc_memories=[{'entity_uid':'b','memory':'记住了旅客'}])
        result, _ = self.request([branch], lambda key, q: 'same:a' if key.endswith(':b') else 'create')
        committed = self.expand_commit(result)
        self.assertEqual(committed.status_code, 200, committed.text)
        self.assertEqual(self.count(), 1)

    def test_same_names_distinct_people_and_separate_alternatives(self):
        self.char('守卫', 'NPC')
        branch = self.branch(new_entities=[{'ref': ref,'name':'守卫','entity_type':'npc'} for ref in ('a','b')])
        result, _ = self.request([branch, copy.deepcopy(branch)], stream=True)
        self.assertEqual(len(result['new_options']), 2)
        self.assertEqual(self.count(), 1)
        self.assertEqual(self.expand_commit(result).status_code, 200)
        self.assertEqual(self.count(), 3)

    def test_omit_rewrites_narrative_and_leaves_no_entity_reference(self):
        branch = self.branch(npc={'ref':'a','name':'路人'},npc_memories=[{'entity_uid':'a','memory':'背景'}])
        result, _ = self.request([branch], 'omit')
        self.assertEqual(self.expand_commit(result).status_code, 200)
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM entity_memories').fetchone()[0], 0)

    def test_unknown_requires_explicit_gm_choice_and_is_idempotent(self):
        result, body = self.request([self.branch(npc={'ref':'a','name':'访客'})], 'unknown', stream=True)
        self.assertEqual(result['status'], 'review_required')
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM pending_effects').fetchone()[0], 2)
        payload = {'choices':{'0:a':'create'},'operation_key':'chosen'}
        url = f"/api/ai/npc-reviews/{result['review_id']}/resolve"
        resolved = self.client.post(url, json=payload)
        self.assertEqual(resolved.status_code, 200, resolved.text)
        self.assertEqual(resolved.json()['status'], 'success')
        audit=json.loads(self.conn.execute('SELECT payload FROM npc_generation_reviews WHERE id=?',(result['review_id'],)).fetchone()[0])
        self.assertEqual(audit['original_parsed']['branches'][0]['npc']['name'],'访客')
        self.assertEqual(audit['entries'][0]['model_decision'],'unknown')
        self.assertEqual(audit['entries'][0]['decision'],'create')
        with patch.object(h.agent, '_call_ai', side_effect=AssertionError('must not regenerate')):
            self.assertEqual(self.client.post(url, json=payload).json(), resolved.json())
            cached=self.client.post('/api/ai/dynamic-options', json=body).json()
            prepared=prepare_first(self.client,cached)
            self.assertEqual(prepared['node_id'],resolved.json()['node_id'])
        self.assertEqual(self.client.post(url, json={**payload,'choices':{'0:a':'omit'}}).status_code,409)

    def test_entity_changes_creation_is_reviewed_and_dialogue_supported(self):
        parent = self.node()
        body = {'current_node_id': parent,'player_action':'交谈','action_type':'dialogue'}
        branch = self.branch(entity_changes=[{'new':True,'ref':'a','name':'访客','entity_type':'npc'}],
                             npc_memories=[{'entity_uid':'a','memory':'听见了问候'}])
        result, _ = self.request([branch], body=body)
        self.assertEqual(self.expand_commit(result).status_code,200)
        self.assertEqual(self.count(),1)

    def test_three_requires_backend_confirmation_and_duplicate_commit_is_safe(self):
        branch=self.branch(new_entities=[{'ref':str(i),'name':f'访客{i}','entity_type':'npc'} for i in range(3)])
        result,_=self.request([branch])
        self.assertEqual(len(result['new_options'][0]['npc_additions']),3)
        self.assertEqual(self.expand_commit(result).status_code,409)
        response=self.expand_commit(result,confirm=True)
        self.assertEqual(response.status_code,200,response.text)
        node=result['new_options'][0]['next_node_id']
        replay=self.client.post('/api/ai/apply-branch-effects',json={'node_id':node})
        self.assertEqual(replay.json()['status'],'already_applied')
        self.assertEqual(self.count(),3)

    def test_old_or_tampered_approval_cannot_commit(self):
        result,_=self.request([self.branch(npc={'ref':'a','name':'访客'})])
        node=result['new_options'][0]['next_node_id']
        fx=json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?',(node,)).fetchone()[0])
        fx.pop('npc_review')
        with atomic(self.conn): self.conn.execute('UPDATE pending_effects SET payload=? WHERE node_id=?',(h.world.encode(fx),node))
        with patch.object(h.agent,'_call_ai',side_effect=AssertionError('invalid review must not expand')):
            self.assertEqual(self.client.post('/api/ai/expand-branch',json={'node_id':node}).status_code,409)
        self.assertEqual(self.client.post('/api/game/commit-scene',json={'node_id':node,'operation_key':'old'}).status_code,409)
        self.assertEqual(self.count(),0)

    def test_rollback_invalidates_review_and_old_save_clears_records(self):
        snapshot=h.world.snapshot(self.conn)
        result,_=self.request([self.branch(npc={'ref':'a','name':'访客'})],'unknown')
        saved=h.world.snapshot(self.conn)
        with atomic(self.conn): h.world.restore(self.conn,saved)
        response=self.client.post(f"/api/ai/npc-reviews/{result['review_id']}/resolve",json={'choices':{'0:a':'create'},'operation_key':'a'})
        self.assertEqual(response.status_code,409)
        snapshot.pop('npc_generation_reviews',None)
        with atomic(self.conn): h.world.restore(self.conn,snapshot)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM npc_generation_reviews').fetchone()[0],0)

    def test_world_change_during_review_has_no_partial_writes(self):
        result,_=self.request([self.branch(npc={'ref':'a','name':'访客'})],'unknown')
        self.char('新登记的主角')
        response=self.client.post(f"/api/ai/npc-reviews/{result['review_id']}/resolve",json={'choices':{'0:a':'create'},'operation_key':'a'})
        self.assertEqual(response.status_code,409)
        self.assertEqual(self.count(),1)

    def test_no_new_npcs_does_not_call_reviewer(self):
        with patch.object(nr,'judge',side_effect=AssertionError('must skip')):
            result,_=self.request([self.branch()])
        self.assertEqual(self.expand_commit(result).status_code,200)

    def test_selected_omit_does_not_regenerate_summary(self):
        result, _ = self.request([self.branch(npc={'ref':'a','name':'访客'})], 'omit')
        self.assertEqual(result['status'], 'success', result)
        fx=json.loads(self.conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (result['node_id'],)).fetchone()[0])
        self.assertIsNone(fx['npc'])
        self.assertEqual(self.count(), 0)
        self.assertFalse(self.conn.execute('SELECT expanded_content FROM nodes WHERE id=?', (result['node_id'],)).fetchone()[0])

    def test_direct_button_checks_before_generation_and_retries_once(self):
        body={'current_node_id':self.node(),'operation_key':'direct','player_action':'交谈'}
        with self.judge('omit'),patch.object(nr.generation,'generate',side_effect=AssertionError('must not generate')):
            response=self.client.post('/api/ai/generate-npc',json=body)
        self.assertEqual(response.json()['outcome'],'not_needed',response.text)
        body['operation_key']='create-direct'
        with self.judge('create'),patch.object(nr.generation,'generate',return_value=json.dumps({'name':'林舟','hp':40})) as model:
            created=self.client.post('/api/ai/generate-npc',json=body)
            replay=self.client.post('/api/ai/generate-npc',json=body)
        self.assertEqual(created.status_code,200,created.text)
        self.assertEqual(created.json(),replay.json())
        self.assertEqual(model.call_count,1)
        self.assertEqual(self.count(),1)

    def test_direct_button_unknown_profile_can_be_confirmed_without_regeneration(self):
        body={'current_node_id':self.node(),'operation_key':'direct'}
        with self.judge('unknown'):
            result=self.client.post('/api/ai/generate-npc',json=body).json()
        url=f"/api/ai/npc-reviews/{result['review_id']}/resolve"
        with self.judge('unknown'),patch.object(nr.generation,'generate',return_value=json.dumps({'name':'林舟'})):
            profile=self.client.post(url,json={'choices':{'0:new_npc':'create'},'operation_key':'first'}).json()
        self.assertEqual(profile['status'],'review_required')
        with patch.object(nr.generation,'generate',side_effect=AssertionError('must not regenerate')):
            result=self.client.post(url,json={'choices':{'0:new_npc':'create'},'operation_key':'second'})
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(self.count(),1)

    def test_full_registry_search_and_gm_manual_creation_still_allowed(self):
        existing=self.char('王老板','NPC')
        for i in range(25): self.char(f'其他角色{i}','NPC')
        result,_=self.request([self.branch(npc={'ref':'a','name':'王老板'})],'unknown')
        self.assertIn(existing['entity_uid'],[c['entity_uid'] for c in result['entries'][0]['candidates']])
        self.assertEqual(self.count(),26)

    def test_squad_review_and_scope_mismatch(self):
        parent=self.node()
        team=self.client.post('/api/timelines',json={'label':'A','char_ids':''}).json()['id']
        result,_=self.request([self.branch(npc={'ref':'a','name':'访客'})],stream=True,
            body={'current_node_id':parent,'timeline_id':team,'player_action':'交谈','action_type':'mixed'})
        node=result['new_options'][0]['next_node_id']
        self.assertEqual(self.client.post('/api/game/commit-scene',json={'node_id':node,'operation_key':'wrong'}).status_code,409)
        self.assertEqual(self.expand_commit(result,timeline=team).status_code,200)

    def test_exhausted_provider_uncertainty_requires_gm_and_has_no_fact_writes(self):
        parent=self.node()
        before=h.world.state_token(self.conn)
        raw=summary_json({'branches':[self.branch(npc={'ref':'a','name':'访客'})]})
        with patch.object(nr,'evaluate',return_value={'0:a':DecisionResult(status='unknown',provider='apertus',fallback=True)}), \
                patch.object(h.agent,'_call_ai',return_value=raw):
            result=self.client.post('/api/ai/dynamic-options',json={'current_node_id':parent,'player_action':'交谈','action_type':'mixed'}).json()
            result=prepare_first(self.client,result)
        self.assertEqual(result['status'],'review_required')
        self.assertEqual(result['entries'][0]['provider'],'apertus')
        self.assertTrue(result['entries'][0]['fallback'])
        self.assertEqual(h.world.state_token(self.conn),before)

    def test_bad_profile_retry_cannot_create_placeholder(self):
        body={'current_node_id':self.node(),'operation_key':'bad-profile'}
        with self.judge('create'),patch.object(nr.generation,'generate',side_effect=['{}','{"name":"林舟"}']):
            failed=self.client.post('/api/ai/generate-npc',json=body)
            self.assertGreaterEqual(failed.status_code,400)
            self.assertEqual(self.count(),0)
            retried=self.client.post('/api/ai/generate-npc',json=body)
        self.assertEqual(retried.status_code,200,retried.text)
        self.assertEqual(retried.json()['npc']['name'],'林舟')
        self.assertEqual(self.count(),1)

    def test_legacy_button_needs_unique_confirmed_scene(self):
        self.node(); self.node()
        response=self.client.post('/api/ai/generate-npc',json={'scene_name':'大厅','scene_content':'队伍在大厅'})
        self.assertEqual(response.status_code,422)
        self.assertEqual(self.count(),0)

    def test_model_cannot_forge_review_or_reuse_outside_candidates(self):
        branch=self.branch(npc={'ref':'a','name':'访客'},npc_review={'id':'forged'})
        result,_=self.request([branch],'unknown')
        response=self.client.post(f"/api/ai/npc-reviews/{result['review_id']}/resolve",
            json={'choices':{'0:a':'reuse:ent_forged'},'operation_key':'forged'})
        self.assertEqual(response.status_code,422)
        self.assertEqual(self.count(),0)

    def test_concurrent_review_resolution_creates_once(self):
        body={'current_node_id':self.node(),'operation_key':'concurrent'}
        with self.judge('unknown'):
            review=self.client.post('/api/ai/generate-npc',json=body).json()
        # Generate the actual profile first, retaining uncertainty for the explicit identity choice.
        url=f"/api/ai/npc-reviews/{review['review_id']}/resolve"
        with self.judge('unknown'),patch.object(nr.generation,'generate',return_value='{"name":"林舟"}'):
            self.assertEqual(self.client.post(url,json={'choices':{'0:new_npc':'create'},'operation_key':'profile'}).json()['status'],'review_required')
        from concurrent.futures import ThreadPoolExecutor
        def resolve(_):
            try: return nr.run(review['review_id'],{'0:new_npc':'create'},'commit')
            except nr.HTTPException as exc: return {'status':exc.status_code}
        with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(resolve,range(2)))
        self.assertIn('success',[r['status'] for r in results])
        self.assertTrue(all(r['status'] in ('success',409) for r in results))
        self.assertEqual(self.count(),1)
        self.assertEqual(nr.run(review['review_id'],{'0:new_npc':'create'},'commit')['status'],'success')

    def test_automatic_extraction_cannot_bypass_review(self):
        from entity_service import apply_entity_proposals
        with self.assertRaisesRegex(ValueError,'角色审核'):
            with atomic(self.conn): apply_entity_proposals(self.conn,[{'new':True,'name':'绕过入口'}])
        self.assertEqual(self.count(),0)


if __name__ == '__main__': unittest.main()
