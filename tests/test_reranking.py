"""Mock-service tests: filtering before disclosure, ranking, fallbacks and rollback."""
import json
import math
import os
import unittest
from dataclasses import replace
from unittest.mock import patch
import httpx
import test_world as h
import knowledge as k
import reranking as rr
from database import atomic


def scores(settings,query,documents):
    return {i:float('事实答案' in doc) for i,doc in enumerate(documents)},{}


class RerankingTests(unittest.TestCase):
    setUp=h.WorldTests.setUp
    tearDown=h.WorldTests.tearDown
    char=h.WorldTests.char

    def source(self,title,content,**kwargs):
        response=self.client.post('/api/wiki/sources',json={'title':title,'content':content,**kwargs})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['page_key']

    def enable(self):
        h.providers.generation.configure(replace(h.providers.generation.settings,
            rerank_enabled=True,rerank_base_url='https://unused.example/v1',rerank_api_key='rerank_secret'))

    def test_rerank_promotes_evidence_before_final_six_and_preserves_budget(self):
        for i in range(10):self.source('缆车手册'+str(i),'缆车风险仅作讨论 '+str(i))
        self.source('事实文档','缆车事实答案：风暴期间停运。')
        baseline=k.retrieve(self.conn,'缆车风险')
        self.assertNotIn('事实答案',baseline.text)
        self.enable()
        with patch.object(rr,'request_scores',side_effect=scores) as call:
            result=k.retrieve(self.conn,'缆车风险')
        self.assertEqual(call.call_count,1)
        self.assertIn('事实答案',result.evidence[0]['content'])
        self.assertLessEqual(len(result.evidence),6);self.assertLessEqual(len(result.text),10000)
        self.assertEqual(result.diagnostics['rerank']['status'],'ok')
        self.assertIn('rerank_score',next(t for t in result.trace if t.get('included')))

    def test_authorization_revision_and_hidden_filter_precede_service(self):
        self.source('缆车公开','缆车事实答案：公开材料。',visibility='public')
        self.source('缆车私密','缆车GM秘密。',visibility='gm')
        self.source('缆车隐藏','缆车隐藏秘密。',retrieval_enabled=False)
        self.source('缆车他队','缆车他队秘密。',visibility='public',timeline_id=902)
        stale=self.source('缆车失效','缆车撤销秘密。',visibility='public')
        self.conn.execute('UPDATE knowledge_sources SET active=0 WHERE source_key=?',(stale,));self.conn.commit()
        self.enable();captured=[]
        def check(settings,query,documents):
            captured.extend(documents);return scores(settings,query,documents)
        with patch.object(rr,'request_scores',side_effect=check):
            result=k.retrieve(self.conn,'缆车',viewer='public',timeline_id=901)
        self.assertTrue(captured)
        self.assertNotIn('秘密','\n'.join(captured));self.assertNotIn('秘密',result.text)

    def test_no_eligible_documents_never_call_embedding_or_rerank(self):
        self.source('缆车私密','GM秘密缆车。',visibility='gm');self.enable()
        with patch.object(h.rag,'get_embeddings',side_effect=AssertionError('No embedding allowed')), \
                patch.object(rr,'request_scores',side_effect=AssertionError('No rerank allowed')):
            self.assertEqual(k.retrieve(self.conn,'缆车',viewer='public').text,'')

    def test_expired_state_not_sent_as_current_evidence(self):
        uid=self.char()['entity_uid']
        with atomic(self.conn):
            h.world.apply_state_changes(self.conn,[{'key':'poison','description':'中毒状态','value_type':'text'}],
                [{'entity_uid':uid,'state_key':'poison','value':'过期状态秘密','visibility':'public','expires_at_tick':2}],None)
            self.conn.execute("UPDATE system_state SET value='2' WHERE key='game_tick'")
            h.world.refresh_wiki(self.conn)
        self.enable();captured=[]
        def check(settings,query,documents):captured.extend(documents);return scores(settings,query,documents)
        with patch.object(rr,'request_scores',side_effect=check):k.retrieve(self.conn,'甲 中毒状态')
        self.assertNotIn('过期状态秘密','\n'.join(captured))

    def test_network_failure_preserves_original_results(self):
        self.source('缆车','缆车有风险。');baseline=k.retrieve(self.conn,'缆车').text;self.enable()
        with patch.object(rr,'request_scores',side_effect=httpx.ReadTimeout('private upstream body')) as call:
            result=k.retrieve(self.conn,'缆车')
        self.assertEqual(result.text,baseline);self.assertEqual(call.call_count,1)
        self.assertEqual(result.diagnostics['rerank']['status'],'fallback')
        self.assertNotIn('private upstream body',json.dumps(result.diagnostics))

    def test_rollback_during_service_discards_old_results(self):
        self.source('缆车','缆车事实答案。')
        saved=h.world.snapshot(self.conn);self.conn.commit();self.enable()
        def rollback(settings,query,documents):
            with atomic(self.conn):h.world.restore(self.conn,saved)
            return scores(settings,query,documents)
        with patch.object(rr,'request_scores',side_effect=rollback):result=k.retrieve(self.conn,'缆车')
        self.assertEqual(result.text,'');self.assertEqual(result.diagnostics['rerank']['status'],'stale_world')

    def test_no_network_while_world_write_transaction_is_open(self):
        self.source('缆车','缆车事实答案。');self.enable()
        with atomic(self.conn),patch.object(rr,'request_scores',side_effect=AssertionError('Write lock')):
            result=k.retrieve(self.conn,'缆车')
        self.assertEqual(result.diagnostics['rerank']['status'],'transaction_active')
        self.assertIn('事实答案',result.text)

    def test_exact_duplicates_keep_all_provenances_after_rerank(self):
        self.source('缆车甲','缆车事实答案。');self.source('缆车乙','缆车事实答案。');self.enable()
        with patch.object(rr,'request_scores',side_effect=scores):result=k.retrieve(self.conn,'缆车')
        row=next(e for e in result.evidence if '事实答案' in e['content'])
        self.assertEqual(len(row['evidence_ids']),2);self.assertEqual(len(row['titles']),2)

    def test_audit_only_does_not_request_service(self):
        self.source('缆车','缆车事实答案。')
        with patch.object(rr,'request_scores',side_effect=AssertionError('Audit is offline')):
            result=k.retrieve(self.conn,'缆车',candidate_audit=True)
        self.assertEqual(result.diagnostics['rerank']['status'],'candidate_audit')
        self.assertTrue(result.diagnostics['rerank']['candidate_evidence_ids'])

    def test_endpoint_uses_independent_model_key_timeout_and_one_call(self):
        settings=replace(h.providers.generation.settings,rerank_base_url='https://rank.example/v1',
            rerank_model='independent-ranker',rerank_api_key='independent-secret',rerank_timeout=3.5)
        sent=[];real_client=httpx.Client
        def handle(request):
            sent.append(request)
            return httpx.Response(200,json={'results':[{'index':1,'relevance_score':.9},{'index':0,'relevance_score':.1}],
                'meta':{'tokens':{'input_tokens':10},'untrusted':'secret'}})
        def client(**kwargs):
            self.assertEqual(kwargs,{'timeout':3.5,'follow_redirects':False})
            return real_client(transport=httpx.MockTransport(handle),**kwargs)
        with patch.object(rr.httpx,'Client',side_effect=client):
            result,usage=rr.request_scores(settings,'缆车',['甲','乙'])
        self.assertEqual(len(sent),1);self.assertEqual(str(sent[0].url),'https://rank.example/v1/rerank')
        self.assertEqual(sent[0].headers['authorization'],'Bearer independent-secret')
        self.assertEqual(json.loads(sent[0].content)['model'],'independent-ranker')
        self.assertEqual(result,{0:.1,1:.9});self.assertEqual(usage,{'tokens':{'input_tokens':10}})

    def test_invalid_partial_duplicate_boolean_and_nan_scores_rejected(self):
        settings=replace(h.providers.generation.settings,rerank_base_url='https://rank.example/v1')
        bad=[[],[{'index':0,'relevance_score':1}]*2,
             [{'index':0,'relevance_score':True},{'index':1,'relevance_score':1}],
             [{'index':0,'relevance_score':'nan'},{'index':1,'relevance_score':1}],
             [{'index':0,'relevance_score':math.nan},{'index':1,'relevance_score':1}],
             [{'index':True,'relevance_score':1},{'index':0,'relevance_score':1}]]
        real_client=httpx.Client
        for rows in bad:
            with self.subTest(rows=rows):
                transport=httpx.MockTransport(lambda req:httpx.Response(200,content=json.dumps({'results':rows})))
                with patch.object(rr.httpx,'Client',side_effect=lambda **kw:real_client(transport=transport,**kw)):
                    with self.assertRaises(ValueError):rr.request_scores(settings,'缆车',['甲','乙'])

    def test_secret_redaction_and_disabled_service(self):
        self.enable();body=self.client.get('/api/config').text
        self.assertNotIn('rerank_secret',body)
        h.providers.generation.configure(replace(h.providers.generation.settings,rerank_enabled=False))
        self.source('缆车','缆车资料。')
        with patch.object(rr,'request_scores',side_effect=AssertionError('Disabled')):k.retrieve(self.conn,'缆车')


    def test_preview_and_trigger_pass_squad_before_retrieval(self):
        from types import SimpleNamespace
        import agent_operations
        self.conn.execute("INSERT INTO timelines(id,label) VALUES(901,'甲队'),(902,'乙队')")
        self.conn.commit()
        self.source('缆车他队','缆车乙队口令秘密。',visibility='public',timeline_id=902)
        captured={}
        def preview(system,user,**kwargs):captured['preview']=system;return ''
        with patch.object(h.agent,'_call_ai',side_effect=preview):
            agent_operations.preview(SimpleNamespace(scene_name='缆车',content='乙队口令',timeline_id=901,model=None))
        def judge(state,questions):
            captured['trigger']=json.dumps(state,ensure_ascii=False)
            return {key:h.providers.DecisionResult() for key in questions}
        with patch.object(h.trigger,'evaluate',side_effect=judge):
            h.trigger._batch_judge_ai(['条件'],'缆车','乙队口令',self.conn,timeline_id=901)
        self.assertNotIn('缆车乙队口令秘密','\n'.join(captured.values()))

    def test_config_requires_service_and_saves_timeout_as_string_without_secret_echo(self):
        response=self.client.post('/api/config',json={'rerank_enabled':True,'rerank_base_url':''})
        self.assertEqual(response.status_code,422)
        response=self.client.post('/api/config',json={'rerank_enabled':True,'rerank_base_url':'http://['})
        self.assertEqual(response.status_code,422)
        with patch('dotenv.set_key') as save,patch.dict(os.environ):
            response=self.client.post('/api/config',json={'rerank_enabled':True,
                'rerank_base_url':'http://127.0.0.1:8002/v1','rerank_api_key':'private-rerank-key','rerank_timeout':2.5})
            self.assertEqual(response.status_code,200,response.text)
            self.assertNotIn('private-rerank-key',response.text)
            self.assertTrue(any(call.args[-2:]==('RERANK_TIMEOUT','2.5') for call in save.call_args_list))

    def test_mixedbread_protocol_model_and_token_usage(self):
        model='mixedbread-ai/mxbai-rerank-v3.1-listwise'
        settings=replace(h.providers.generation.settings,rerank_base_url='https://api.mixedbread.com/v1',
            rerank_model=model,rerank_api_key='mock-mxb-key',rerank_timeout=3)
        real_client=httpx.Client;requests=[]
        def handle(request):
            requests.append(request)
            return httpx.Response(200,json={'model':model,'data':[{'index':1,'score':.9},{'index':0,'score':.1}],
                'usage':{'prompt_tokens':15,'completion_tokens':3,'total_tokens':18}})
        with patch.object(rr.httpx,'Client',side_effect=lambda **kw:real_client(transport=httpx.MockTransport(handle),**kw)):
            result,usage=rr.request_scores(settings,'缆车',['甲','乙'])
        self.assertEqual(str(requests[0].url),'https://api.mixedbread.com/v1/reranking')
        body=json.loads(requests[0].content)
        self.assertEqual(body['input'],['甲','乙']);self.assertEqual(body['top_k'],2)
        self.assertFalse(body['return_input']);self.assertFalse(body['rewrite_query'])
        self.assertNotIn('documents',body);self.assertNotIn('top_n',body)
        self.assertEqual(list(result),[1,0]);self.assertEqual(usage['total_tokens'],18)

    def test_mixedbread_different_model_rejected(self):
        settings=replace(h.providers.generation.settings,rerank_base_url='https://api.mixedbread.com/v1/reranking',
            rerank_model='mixedbread-ai/mxbai-rerank-v3.1-listwise')
        real_client=httpx.Client
        transport=httpx.MockTransport(lambda req:httpx.Response(200,json={'model':'other-model','data':[{'index':0,'score':1}]}))
        with patch.object(rr.httpx,'Client',side_effect=lambda **kw:real_client(transport=transport,**kw)):
            with self.assertRaises(ValueError):rr.request_scores(settings,'缆车',['甲'])

    def test_service_order_is_preserved_when_scores_tie(self):
        self.source('缆车甲','缆车甲的风险。');self.source('缆车乙','缆车乙的风险。');self.enable()
        def tied(settings,query,documents):return {i:.5 for i in reversed(range(len(documents)))},{}
        with patch.object(rr,'request_scores',side_effect=tied):result=k.retrieve(self.conn,'缆车风险')
        selected=[t for t in result.trace if t.get('reason')=='selected']
        self.assertEqual(selected[0]['rerank_input_index'],1)


if __name__=='__main__':unittest.main()
