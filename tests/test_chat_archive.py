"""Conversation recovery and background archive contracts through production APIs."""
import json
import unittest
from unittest.mock import patch
import test_world as h
import chat_service as chat
import memory_archive
import knowledge
from database import atomic


class ChatArchiveTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    char = h.WorldTests.char

    def request(self,key='one'):
        c = self.char('Guard','NPC')
        return dict(entity_uid=c['entity_uid'],player_message='Is there a tunnel?',operation_key=key)

    def events(self,system,user,**kwargs):
        self.assertIn('1–3',system)
        self.assertIn('history',kwargs)
        yield 'data: '+json.dumps({'type':'text','content':'I am not sure.'})+'\n\n'
        yield 'data: '+json.dumps({'type':'done','full_text':'I am not sure.'})+'\n\n'

    def test_stream_saves_before_done_and_replay_does_not_generate(self):
        req = self.request()
        with patch.object(h.agent,'_stream_ai_sse',side_effect=self.events) as generate, patch.object(h.agent,'_call_ai',side_effect=AssertionError('No enrichment in foreground')):
            first = self.client.post('/api/ai/npc-chat/stream',json=req)
            second = self.client.post('/api/ai/npc-chat/stream',json=req)
            self.assertIn('message_ids',first.text)
            self.assertIn('I am not sure.',second.text)
            self.assertEqual(generate.call_count,1)
        logs = self.client.get('/api/ai/npc-chat/history',params={'entity_uid':req['entity_uid']}).json()['logs']
        self.assertEqual([r['sender'] for r in logs],['player','npc'])
        self.assertTrue(all(r['status']=='done' for r in logs))
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM entity_memories').fetchone()[0],0)

    def test_interrupted_message_survives_and_retry_reuses_player(self):
        req = self.request()
        with patch.object(h.agent,'_stream_ai_sse',return_value=iter(['data: {"type":"text","content":"half"}\n\n','data: {"type":"error","content":"offline"}\n\n'])):
            self.client.post('/api/ai/npc-chat/stream',json=req)
        rows = self.client.get('/api/ai/npc-chat/history',params={'entity_uid':req['entity_uid']}).json()['logs']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['status'],'failed')
        with patch.object(h.agent,'_stream_ai_sse',side_effect=self.events):
            self.client.post('/api/ai/npc-chat/stream',json=req)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM npc_chat_logs').fetchone()[0],2)

    def test_failed_enrichment_does_not_lose_conversation(self):
        req = self.request(); req['npc_reply']='Maybe.'
        self.client.post('/api/ai/npc-chat/commit',json=req)
        with patch.object(h.agent,'_call_ai',side_effect=RuntimeError('offline')):
            chat.enrich_one(h.main.DB_FILE)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM npc_chat_logs').fetchone()[0],2)
        self.assertEqual(self.conn.execute('SELECT enrichment FROM chat_operations').fetchone()[0],'pending')

    def test_pc_mislabel_rejected_and_migrated_without_merging_names(self):
        pc = self.char('Same','PC'); npc = self.char('Same','NPC')
        with atomic(self.conn):
            self.conn.execute("UPDATE world_entities SET entity_type='npc' WHERE uid=?",(pc['entity_uid'],))
        r=self.client.post('/api/ai/npc-chat/commit',json=dict(entity_uid=pc['entity_uid'],player_message='Hi',npc_reply='Hi',operation_key='pc'))
        self.assertEqual(r.status_code,422)
        with atomic(self.conn): chat.init(self.conn)
        self.assertEqual(self.conn.execute('SELECT entity_type FROM world_entities WHERE uid=?',(pc['entity_uid'],)).fetchone()[0],'pc')
        self.assertEqual(self.conn.execute('SELECT entity_type FROM world_entities WHERE uid=?',(npc['entity_uid'],)).fetchone()[0],'npc')

    def test_archive_revisions_export_and_scope(self):
        req=self.request(); req['npc_reply']='I heard that too.'
        self.client.post('/api/ai/npc-chat/commit',json=req)
        memory_archive.refresh(h.main.DB_FILE)
        page=self.conn.execute("SELECT * FROM knowledge_sources WHERE source_key LIKE 'memory_archive/%' AND visibility LIKE 'entity:%'").fetchone()
        self.assertIsNotNone(page)
        self.assertEqual(page['visibility'],'entity:'+req['entity_uid'])
        self.assertIsNone(knowledge.page_allowed(self.conn,page['source_key'],'public'))
        exported=self.client.get('/api/wiki/export',params={'key':page['source_key']})
        self.assertEqual(exported.status_code,200)
        self.assertIn('chat:',exported.text)
        revision=page['revision_uid']
        memory_archive.refresh(h.main.DB_FILE)
        self.assertEqual(self.conn.execute('SELECT revision_uid FROM knowledge_sources WHERE source_key=?',(page['source_key'],)).fetchone()[0],revision)
        req.update(operation_key='two',player_message='Thanks')
        self.client.post('/api/ai/npc-chat/commit',json=req)
        memory_archive.refresh(h.main.DB_FILE)
        self.assertNotEqual(self.conn.execute('SELECT revision_uid FROM knowledge_sources WHERE source_key=?',(page['source_key'],)).fetchone()[0],revision)

    def test_epoch_fences_interpretation_and_history_pages(self):
        req=self.request(); req['npc_reply']='Hello'
        self.client.post('/api/ai/npc-chat/commit',json=req)
        page=self.client.get('/api/ai/npc-chat/history',params={'entity_uid':req['entity_uid'],'limit':1}).json()
        self.assertIsNotNone(page['next_cursor'])
        older=self.client.get('/api/ai/npc-chat/history',params={'entity_uid':req['entity_uid'],'limit':1,'before_id':page['next_cursor']}).json()
        self.assertEqual(older['logs'][0]['sender'],'player')
        def reset(*args,**kwargs):
            with atomic(self.conn): h.world.restore(self.conn,h.BASE)
            return '{"memory":"stale","trust_delta":5}'
        with patch.object(h.agent,'_call_ai',side_effect=reset): chat.enrich_one(h.main.DB_FILE)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM entity_memories').fetchone()[0],0)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM chat_operations').fetchone()[0],0)

    def test_background_deferred_while_foreground_active(self):
        import background_generation as bg
        bg.enter_foreground()
        try:
            with self.assertRaises(bg.Deferred): bg.request('http://unused','',{})
        finally:
            bg.leave_foreground()


    def test_foreground_cancels_inflight_background_transport(self):
        import asyncio
        import threading
        import background_generation as bg
        started=threading.Event(); cancelled=threading.Event(); errors=[]
        class Client:
            def __init__(self,**kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            async def post(self,*args,**kwargs):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
        def run():
            try: bg.request('http://unused','',{'messages':[]})
            except Exception as exc: errors.append(exc)
        with patch.object(bg.httpx,'AsyncClient',Client):
            thread=threading.Thread(target=run)
            thread.start()
            self.assertTrue(started.wait(3))
            bg.enter_foreground()
            try:
                self.assertTrue(cancelled.wait(3))
                thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertIsInstance(errors[0],bg.Deferred)
            finally:
                bg.leave_foreground()


if __name__=='__main__':
    unittest.main()
