"""Desktop investigation, committed NPC notifications and retrieval startup contracts."""
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_world as h
import reranking
from providers import Settings, generation


class WorkbenchChangesTests(unittest.TestCase):
    setUp=h.WorldTests.setUp
    tearDown=h.WorldTests.tearDown
    char=h.WorldTests.char
    node=h.WorldTests.node
    draft=h.WorldTests.draft

    def test_retrieval_defaults_are_enabled_without_environment_flags(self):
        with patch.dict(os.environ,{},clear=True):
            settings=Settings.from_env()
        self.assertTrue(settings.embedding_enabled)
        self.assertTrue(settings.rerank_enabled)
        self.assertFalse(reranking.configured(settings),'Cloud retrieval still needs its own credentials')

    def test_disabled_embeddings_do_not_initialize_a_client(self):
        generation.configure(replace(generation.settings,embedding_enabled=False,embedding_key='test-key'))
        with patch('openai.OpenAI',side_effect=AssertionError('Disabled client')):
            h.rag.configure_rag(h.main.DB_FILE)
        self.assertEqual(h.rag.get_embeddings(['不发送的测试']),[])

    def test_retrieval_probe_tests_both_services_without_changing_the_world(self):
        generation.configure(replace(generation.settings,embedding_enabled=True,embedding_key='private-embedding-key',
            rerank_enabled=True,rerank_base_url='https://unused.example/v1',rerank_api_key='private-rerank-key'))
        before=h.world.state_token(self.conn)
        with patch('openai.OpenAI') as client, patch.object(reranking,'request_scores',return_value=({0:.9,1:.1},{})) as scores:
            client.return_value.__enter__.return_value.embeddings.create.return_value=SimpleNamespace(
                data=[SimpleNamespace(embedding=[.1,.2,.3])])
            response=self.client.post('/api/config/test-retrieval')
        data=response.json()
        self.assertTrue(data['ready'],data)
        self.assertEqual(data['services']['embedding']['dimensions'],3)
        self.assertEqual(data['services']['rerank']['status'],'ok')
        self.assertEqual(scores.call_count,1)
        self.assertNotIn('private-',response.text)
        self.assertEqual(h.world.state_token(self.conn),before)

    def test_retrieval_probe_distinguishes_disabled_unconfigured_and_failure(self):
        generation.configure(replace(generation.settings,embedding_enabled=False,rerank_enabled=True,
                                     rerank_api_key='',rerank_base_url='https://unused.example/v1'))
        data=self.client.post('/api/config/test-retrieval').json()
        self.assertEqual(data['services']['embedding']['status'],'disabled')
        self.assertEqual(data['services']['rerank']['status'],'unconfigured')
        self.assertFalse(data['ready'])
        generation.configure(replace(generation.settings,embedding_enabled=True,embedding_key='private-key',rerank_enabled=False))
        with patch('openai.OpenAI',side_effect=RuntimeError('private-key')):
            response=self.client.post('/api/config/test-retrieval')
        self.assertEqual(response.json()['services']['embedding']['status'],'error')
        self.assertNotIn('private-key',response.text)

    def test_investigation_uses_authoritative_expanded_scene_and_selected_model(self):
        node=self.node()
        self.conn.execute("UPDATE nodes SET expanded_content='已确认的完整正文' WHERE id=?",(node,));self.conn.commit()
        before=h.world.state_token(self.conn)
        with patch.object(h.agent,'_call_ai',return_value='调查得到的细节') as call:
            response=self.client.post('/api/ai/expand-text',json={'node_id':node,'scene_name':'伪造标题',
                'content':'伪造正文','model':'apertus-70b'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn('已确认的完整正文',call.call_args.args[1])
        self.assertNotIn('伪造正文',call.call_args.args[1])
        self.assertEqual(call.call_args.kwargs['model_override'],'apertus-70b')
        self.assertEqual(h.world.state_token(self.conn),before)

    def test_investigation_rejects_missing_nodes_and_pending_candidates(self):
        with patch.object(h.agent,'_call_ai',side_effect=AssertionError('No generation')):
            self.assertEqual(self.client.post('/api/ai/expand-text',json={'node_id':99999}).status_code,404)
        node=self.draft(ready=False)
        with patch.object(h.agent,'_call_ai',side_effect=AssertionError('No generation')):
            self.assertEqual(self.client.post('/api/ai/expand-text',json={'node_id':node}).status_code,409)

    def test_candidate_expansion_includes_parent_and_all_pending_effect_context(self):
        pc=self.char('林舟');parent=self.node()
        self.conn.execute("UPDATE nodes SET expanded_content='父场景的已确认细节' WHERE id=?",(parent,));self.conn.commit()
        node=self.draft(parent,ready=False,emotion_deltas=[{'entity_uid':pc['entity_uid'],'fear':3}],
                        npc_memories=[{'entity_uid':pc['entity_uid'],'memory':'看到了铜戒指'}])
        with patch.object(h.agent,'_call_ai',return_value='完整扩写') as call:
            response=self.client.post('/api/ai/expand-branch',json={'node_id':node})
        self.assertEqual(response.status_code,200,response.text)
        system,user=call.call_args.args
        self.assertIn('父场景的已确认细节',user)
        self.assertIn('候选情绪变化',system)
        self.assertIn('看到了铜戒指',system)

    def test_new_entities_npc_returns_full_profile_only_after_commit(self):
        node=self.draft(new_entities=[{'ref':'visitor','entity_type':'npc','name':'林浅','description':'戴着铜戒指的访客'}])
        self.assertEqual(self.conn.execute('SELECT count(*) FROM characters').fetchone()[0],0)
        response=self.client.post('/api/game/commit-scene',json={'node_id':node,'operation_key':'npc-profile'})
        self.assertEqual(response.status_code,200,response.text)
        npc=response.json()['spawned_npc']
        self.assertEqual((npc['name'],npc['hp'],npc['san']),( '林浅',50,60))
        self.assertEqual(npc['backstory'],'戴着铜戒指的访客')
        self.assertTrue(npc['entity_uid'])
        self.assertTrue(npc['id'])


if __name__=='__main__': unittest.main()
