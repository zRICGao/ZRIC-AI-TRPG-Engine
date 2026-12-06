"""Lifecycle, scope and evidence tests against isolated SQLite databases and mock models."""
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import test_world as harness
import knowledge as k
import encyclopedia_api as api
from database import atomic


class EncyclopediaTests(unittest.TestCase):
    setUp=harness.WorldTests.setUp
    tearDown=harness.WorldTests.tearDown
    char=harness.WorldTests.char

    def source(self,title='缆车',content='深夜缆车前往实验室。',**kwargs):
        response=self.client.post('/api/wiki/sources',json=dict(title=title,content=content,**kwargs))
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['page_key']

    def detail(self,key,**kwargs):
        response=self.client.get('/api/wiki/page',params=dict(key=key,**kwargs))
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def edit(self,key,content):
        source=self.detail(key)['sources'][0]
        return self.client.put('/api/wiki/source',params={'key':key},json=dict(title=source['title'],content=content,
            visibility=source['visibility'],expected_revision=source['revision_uid']))

    def compiler(self,system,user,**kwargs):
        data=json.loads(user)
        return json.dumps({'sections':[{'title':'设定','evidence_ids':[r['id'] for r in data['evidence']]}]})

    def test_repeated_read_does_not_make_revisions_or_jobs(self):
        key=self.source()
        before=[self.conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('source_revisions','wiki_revisions','knowledge_jobs')]
        for _ in range(3): self.detail(key)
        after=[self.conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('source_revisions','wiki_revisions','knowledge_jobs')]
        self.assertEqual(before,after)

    def test_edit_creates_history_and_rejects_lost_update(self):
        key=self.source(); old=self.detail(key)['sources'][0]
        self.assertEqual(self.edit(key,'缆车已经停运。').status_code,200)
        new=self.detail(key)['sources'][0]
        self.assertEqual(old['source_uid'],new['source_uid'])
        self.assertNotEqual(old['revision_uid'],new['revision_uid'])
        response=self.client.put('/api/wiki/source',params={'key':key},json=dict(title='旧编辑',content='不能覆盖',expected_revision=old['revision_uid']))
        self.assertEqual(response.status_code,409)
        rows=self.client.get('/api/wiki/source/history',params={'key':key}).json()['revisions']
        self.assertEqual(len(rows),2); self.assertEqual(rows[-1]['content'],old['content'])

    def test_compiler_publish_keeps_raw_and_survives_unrelated_change(self):
        key=self.source()
        with patch.object(harness.providers.generation,'generate',side_effect=self.compiler):
            result=harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        self.assertEqual(result['status'],'success')
        original=self.detail(key)
        self.assertIn('## 设定',original['page']['body'])
        self.source('其他资料','天空是蓝色。')
        self.assertEqual(self.detail(key)['page']['revision_uid'],original['page']['revision_uid'])
        self.assertEqual(original['sources'][0]['content'],'深夜缆车前往实验室。')

    def test_snapshot_restores_exact_compiled_page_and_invalidates_future(self):
        key=self.source()
        with patch.object(harness.providers.generation,'generate',side_effect=self.compiler):
            harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        before=self.detail(key)
        with atomic(self.conn): snap=harness.world.snapshot(self.conn)
        self.edit(key,'未来秘密：缆车已毁。')
        with atomic(self.conn): harness.world.restore(self.conn,snap)
        after=self.detail(key)
        self.assertEqual(before['page']['body'],after['page']['body'])
        self.assertEqual(before['page']['revision_uid'],after['page']['revision_uid'])
        self.assertNotEqual(before['epoch'],after['epoch'])
        self.assertNotIn('未来秘密',k.retrieve(self.conn,'缆车').text)

    def test_old_compiler_result_cannot_cross_rollback(self):
        key=self.source()
        with atomic(self.conn): snap=harness.world.snapshot(self.conn)
        def respond(*args,**kwargs):
            with atomic(self.conn): harness.world.restore(self.conn,snap)
            return self.compiler(*args,**kwargs)
        with patch.object(harness.providers.generation,'generate',side_effect=respond):
            result=harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        self.assertEqual(result['status'],'stale')
        self.assertFalse(self.detail(key)['page']['generated'])

    def test_source_edit_while_compiling_cannot_publish(self):
        key=self.source()
        def respond(*args,**kwargs):
            self.edit(key,'已关闭缆车。')
            return self.compiler(*args,**kwargs)
        with patch.object(harness.providers.generation,'generate',side_effect=respond):
            result=harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        self.assertEqual(result['status'],'stale')

    def test_model_invented_evidence_rejected_atomically(self):
        key=self.source(); before=self.detail(key)['page']['revision_uid']
        with patch.object(harness.providers.generation,'generate',return_value='{"sections":[{"title":"设定","evidence_ids":["fake"]}]}'):
            with self.assertRaises(ValueError): harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        self.assertEqual(self.detail(key)['page']['revision_uid'],before)

    def test_hidden_and_team_scope_shared_by_wiki_rag_and_prompt(self):
        key=self.source(content='密道在塔下。',visibility='public',timeline_id=2)
        self.assertEqual(self.client.get('/api/wiki/page',params={'key':key,'viewer':'public','timeline_id':1}).status_code,404)
        self.assertEqual(k.retrieve(self.conn,'密道',viewer='gm',timeline_id=1).text,'')
        self.assertEqual(harness.rag._hybrid_retrieve(self.conn,'密道',viewer='gm',timeline_id=1),[])
        hidden=self.source('隐藏','隐秘缆车口令。',retrieval_enabled=False)
        self.assertIn('隐秘',self.detail(hidden)['page']['body'])
        self.assertNotIn('隐秘',k.retrieve(self.conn,'隐秘').text)

    def test_backlinks_do_not_reveal_secret_titles_or_counts(self):
        entity=self.char('守门人')
        public_key=f"entity/{entity['entity_uid']}/public"
        key=self.source('秘密任务名称','守门人掌握秘密任务。',visibility='gm')
        public=self.detail(public_key,viewer='public')
        self.assertEqual(public['links'],[])
        gm=self.detail(f"entity/{entity['entity_uid']}/gm")
        self.assertTrue(any(e['page_key']==key for e in gm['links']))

    def test_mentions_preserve_identity_on_rename_and_refuse_namesakes(self):
        e=self.char('阿青'); key=self.source(content='阿青在车站。')
        first=self.detail(key)['links']; self.assertEqual(first[0]['target_uid'],e['entity_uid'])
        with atomic(self.conn):
            self.conn.execute('UPDATE world_entities SET name=?,aliases=? WHERE uid=?',('青先生',json.dumps(['阿青']),e['entity_uid']))
            harness.world.refresh_wiki(self.conn)
        self.assertEqual(self.detail(key)['links'][0]['target_uid'],e['entity_uid'])
        self.char('阿青')
        self.assertEqual(self.detail(key)['links'],[])

    def test_delete_removes_links_and_evidence_from_retrieval(self):
        e=self.char('雪人'); key=self.source(content='雪人在实验室工作。')
        source=self.detail(key)['sources'][0]
        self.client.delete('/api/wiki/source',params={'key':key,'expected_revision':source['revision_uid']})
        self.assertNotIn('实验室工作',k.retrieve(self.conn,'实验室').text)
        self.assertFalse(any(link['page_key']==key for link in self.detail(f"entity/{e['entity_uid']}/gm")['links']))

    def test_duplicate_source_evidence_merged_with_both_provenances(self):
        self.source('甲资料','绝不独自迎战高阶怪物。')
        self.source('乙资料','绝不独自迎战高阶怪物。')
        result=k.retrieve(self.conn,'高阶怪物')
        self.assertEqual(result.text.count('绝不独自迎战高阶怪物。'),1)
        self.assertEqual(len(result.evidence[0]['evidence_ids']),2)

    def test_route_excludes_lore_even_if_entities_selected(self):
        self.source(content='独有的缆车规则。')
        self.assertEqual(k.retrieve(self.conn,'缆车',sources={'entities'}).text,'')

    def test_expansion_receives_evidence_and_l1(self):
        self.source(content='深夜缆车只能前往底层实验室。')
        req=SimpleNamespace(scene_name='缆车站',player_action='乘坐深夜缆车',timeline_id=None,scene_content='在站台')
        with patch.object(harness.agent,'_l1_get_working_context',return_value='上回合已购票'):
            system,user=harness.agent._build_expand_prompts(self.conn,req,'缆车出发','走入车厢','','action')
        self.assertIn('底层实验室',system); self.assertIn('上回合已购票',system)

    def test_old_save_clears_new_tables_and_history(self):
        key=self.source(content='不该跨存档的秘密。')
        old={name:value for name,value in harness.BASE.items() if name not in k.TABLES}
        with atomic(self.conn): harness.world.restore(self.conn,old)
        self.assertFalse(self.conn.execute('SELECT 1 FROM source_revisions WHERE content LIKE ?',('%跨存档%',)).fetchone())

    def test_partial_vector_failure_keeps_prior_index(self):
        self.source('甲','甲缆车'); self.source('乙','乙缆车')
        before=[tuple(r) for r in self.conn.execute('SELECT id,embedding,embedding_meta FROM rag_chunks')]
        with patch.object(harness.rag,'_embed_client',object()),patch.object(harness.rag,'get_embeddings',return_value=[[1,0],[]]):
            response=self.client.post('/api/rag/reindex')
        self.assertEqual(response.status_code,503)
        self.assertEqual(before,[tuple(r) for r in self.conn.execute('SELECT id,embedding,embedding_meta FROM rag_chunks')])

    def test_vector_model_dimensions_alone_are_not_provenance(self):
        key=self.source(content='特殊规则')
        with atomic(self.conn):
            self.conn.execute('UPDATE rag_documents SET embedding_model=?',(harness.providers.generation.settings.embedding_model,))
            self.conn.execute("UPDATE rag_chunks SET embedding='[1,0]' ")
        with patch.object(harness.rag,'get_embeddings',return_value=[[1,0]]):
            self.assertEqual(harness.rag._hybrid_retrieve(self.conn,'totally_unrelated'),[])

    def test_llm_link_remains_candidate_until_review_not_world_relation(self):
        e=self.char('旅人'); key=self.source(content='有人前往车站。')
        def respond(system,user,**kwargs):
            block=json.loads(user)['evidence'][0]['id']
            return json.dumps({'sections':[{'title':'设定','evidence_ids':[block]}],
                'links':[{'entity_uid':e['entity_uid'],'evidence_id':block}]})
        with patch.object(harness.providers.generation,'generate',side_effect=respond): harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        detail=self.detail(key); self.assertFalse(detail['links']); self.assertEqual(len(detail['candidates']),1)
        self.client.post('/api/wiki/links/review',json={'link_uid':detail['candidates'][0]['link_uid'],'approve':True})
        self.assertEqual(len(self.detail(key)['links']),1)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM entity_relations').fetchone()[0],0)

    def test_multi_source_topic_keeps_dependency_and_invalidates(self):
        first=self.source('缆车','缆车前往实验室。'); second=self.source('缆车规则','缆车午夜关闭。')
        def respond(system,user,**kwargs):
            refs=[b['id'] for b in json.loads(user)['evidence']]
            return json.dumps({'sections':[{'title':'设定','evidence_ids':refs}], 'pages':[{'title':'缆车指南','evidence_ids':refs}]})
        with patch.object(harness.providers.generation,'generate',side_effect=respond): harness.world.synthesize_wiki(harness.main.DB_FILE,first)
        topic=self.conn.execute("SELECT page_key FROM wiki_pages WHERE page_key LIKE 'topic/%'").fetchone()[0]
        self.assertEqual(len(self.detail(topic)['sources']),2)
        self.edit(second,'缆车全天关闭。')
        self.assertFalse(k.page_allowed(self.conn,topic))
        self.assertTrue(k.page_allowed(self.conn,first))

    def test_document_links_have_stable_source_identity_and_reverse_navigation(self):
        target=self.source('缆车守则','缆车风险来自午夜风暴。')
        start=self.source('乘车资料','阅读缆车守则以了解风险。')
        outgoing=self.detail(start)['links']
        edge=next(e for e in outgoing if e['page_key']==target)
        self.assertEqual(edge['target_kind'],'source')
        incoming=self.detail(target)['links']
        self.assertTrue(any(e['page_key']==start and e['direction']=='incoming' for e in incoming))
        for i in range(3): self.source('乘车资料 风险 '+str(i),'乘车资料涉及风险，但这是其他说明。')
        bundle=k.retrieve(self.conn,'乘车资料 风险',one_hop=True)
        self.assertTrue(any(len(t.get('path',[]))==3 and t['path'][1]==edge['link_uid'] for t in bundle.trace))

    def test_gm_team_context_does_not_read_other_team_entity_memory(self):
        e=self.char('双队守卫')
        with atomic(self.conn):
            self.conn.execute("INSERT INTO timelines(id,label) VALUES(901,'甲'),(902,'乙')")
            self.conn.execute('INSERT INTO entity_memories(entity_uid,content,timeline_id,visibility) VALUES(?,?,?,?)',
                              (e['entity_uid'],'乙队专属密钥',902,'public'))
            harness.world.refresh_wiki(self.conn)
        page=k.entity_page(self.conn,e['entity_uid'],'gm',901)
        self.assertNotIn('乙队专属密钥',page['body'])
        from entity_service import get_world_entities_text
        self.assertNotIn('乙队专属密钥',get_world_entities_text(self.conn,'双队守卫',timeline_id=901))

    def test_source_restore_creates_revision_without_world_rollback(self):
        key=self.source(); before=self.detail(key); old=before['sources'][0]
        self.edit(key,'缆车改道了。'); current=self.detail(key)['sources'][0]
        response=self.client.post('/api/wiki/source/restore',params={'key':key},json={'revision_uid':old['revision_uid'],'expected_revision':current['revision_uid']})
        self.assertEqual(response.status_code,200,response.text)
        after=self.detail(key)
        self.assertEqual(after['epoch'],before['epoch'])
        self.assertEqual(after['sources'][0]['content'],old['content'])
        self.assertNotEqual(after['sources'][0]['revision_uid'],old['revision_uid'])

    def test_vector_rebuild_rejects_concurrent_edit(self):
        key=self.source()
        def vectors(texts):
            self.edit(key,'新版缆车资料。')
            return [[1,0] for _ in texts]
        with patch.object(harness.rag,'_embed_client',object()),patch.object(harness.rag,'get_embeddings',side_effect=vectors):
            response=self.client.post('/api/rag/reindex')
        self.assertEqual(response.status_code,409)
        self.assertEqual(self.conn.execute('SELECT embedding FROM rag_chunks').fetchone()[0],'[]')

    def test_successful_rebuild_records_provenance(self):
        self.source()
        with patch.object(harness.rag,'_embed_client',object()),patch.object(harness.rag,'get_embeddings',side_effect=lambda texts:[[1,0] for _ in texts]):
            response=self.client.post('/api/rag/reindex')
            self.assertEqual(response.status_code,200,response.text)
            self.assertTrue(harness.rag._hybrid_retrieve(self.conn,'no_lexical_matches'))
        meta=json.loads(self.conn.execute('SELECT embedding_meta FROM rag_chunks').fetchone()[0])
        self.assertEqual(meta['dimensions'],2); self.assertTrue(meta['content_hash']); self.assertTrue(meta['service'])

    def test_vector_rebuild_rejects_changed_service_and_nonfinite_data(self):
        self.source()
        settings=harness.providers.generation.settings
        original=settings.embedding_model
        def changed(texts):
            settings.embedding_model='changed-during-call'
            return [[1,0] for _ in texts]
        try:
            with patch.object(harness.rag,'_embed_client',object()),patch.object(harness.rag,'get_embeddings',side_effect=changed):
                self.assertEqual(self.client.post('/api/rag/reindex').status_code,409)
        finally: settings.embedding_model=original
        with patch.object(harness.rag,'_embed_client',object()),patch.object(harness.rag,'get_embeddings',return_value=[[float('nan'),0]]):
            self.assertEqual(self.client.post('/api/rag/reindex').status_code,503)
        self.assertEqual(self.conn.execute('SELECT embedding FROM rag_chunks').fetchone()[0],'[]')

    def test_directory_import_checks_file_and_saved_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); campaign=root/'campaigns'/'fixture'
            (campaign/'knowledge').mkdir(parents=True)
            (campaign/'campaign.json').write_text('{}',encoding='utf-8')
            source=campaign/'knowledge'/'rules.md'; source.write_text('初版缆车规则',encoding='utf-8')
            with patch.object(api,'__file__',str(root/'encyclopedia_api.py')),patch('campaigns.is_campaign_file',return_value=True):
                self.assertEqual(self.client.get('/api/wiki/scan',params={'folder':'../escape'}).status_code,422)
                entry=self.client.get('/api/wiki/scan',params={'folder':'fixture'}).json()['files'][0]
                request={'filename':entry['filename'],'content_hash':entry['hash'],'expected_revision':entry['expected_revision']}
                source.write_text('新版缆车规则',encoding='utf-8')
                self.assertEqual(self.client.post('/api/wiki/scan/import?folder=fixture',json=request).status_code,409)
                entry=self.client.get('/api/wiki/scan?folder=fixture').json()['files'][0]
                request['content_hash']=entry['hash']
                response=self.client.post('/api/wiki/scan/import?folder=fixture',json=request)
                self.assertEqual(response.status_code,200,response.text)
                entry=self.client.get('/api/wiki/scan?folder=fixture').json()['files'][0]
                self.assertEqual(entry['state'],'unchanged')
                self.edit(response.json()['page_key'],'存档内人工更新')
                request['expected_revision']=entry['expected_revision']
                self.assertEqual(self.client.post('/api/wiki/scan/import?folder=fixture',json=request).status_code,409)

    def test_compiler_jobs_bound_failures_and_retry_expired_lease(self):
        key=self.source()
        from wiki_compiler import run_one
        with atomic(self.conn):
            self.conn.execute("UPDATE knowledge_jobs SET status='done' WHERE source_key!=?",(key,))
            self.conn.execute("UPDATE knowledge_jobs SET status='running',lease_until=0 WHERE source_key=?",(key,))
        with patch.object(harness.providers.generation,'generate',side_effect=RuntimeError('offline')):
            for _ in range(3):
                self.assertTrue(run_one(harness.main.DB_FILE))
                with atomic(self.conn): self.conn.execute('UPDATE knowledge_jobs SET next_attempt=0 WHERE source_key=?',(key,))
        job=self.conn.execute('SELECT * FROM knowledge_jobs WHERE source_key=?',(key,)).fetchone()
        self.assertEqual(job['status'],'failed'); self.assertEqual(job['attempts'],3)
        self.assertTrue(self.detail(key)['sources'][0]['content'])

    def test_reading_compiled_page_cannot_hide_original_search_evidence(self):
        key=self.source(content='缆车前往实验室。\n另一段保留的独特证据。')
        with patch.object(harness.providers.generation,'generate',return_value='{"sections":[{"title":"设定","lines":[0]}]}'):
            harness.world.synthesize_wiki(harness.main.DB_FILE,key)
        results=self.client.get('/api/wiki',params={'query':'独特证据'}).json()['pages']
        self.assertTrue(any(p['page_key']==key for p in results))


if __name__=='__main__': unittest.main()
