"""Save destination survives browser/server refresh without becoming a world fact."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import test_world as h
from campaigns import export_save
from database import atomic, connect_db


class CampaignSessionTests(unittest.TestCase):
    setUp = h.WorldTests.setUp
    tearDown = h.WorldTests.tearDown
    node = h.WorldTests.node

    def destination(self):
        return self.client.get('/api/game/state').json()['current_save_folder']

    def test_recorded_save_time_survives_reload_restart_and_rollback(self):
        node=self.node()
        self.client.post('/api/game/checkpoint',json={'from_node_id':node})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            export_save(h.main.DB_FILE,root/'campaigns','带时间的存档')
            saved=self.client.get('/api/game/state').json()['saved_at']
            self.assertIsNotNone(datetime.fromisoformat(saved).tzinfo)
            payload=json.loads((root/'campaigns'/'带时间的存档'/'campaign.json').read_text(encoding='utf-8'))
            self.assertEqual(saved,payload['saved_at'])
            self.client.post('/api/game/rollback')
            h.main.init_db()
            self.assertEqual(saved,self.client.get('/api/game/state').json()['saved_at'])
            with patch.object(h.main,'BASE_DIR',str(root)),patch.object(h.main,'CAMPAIGNS_DIR',str(root/'campaigns')):
                result=self.client.post('/api/game/load',json={'filename':'campaigns/带时间的存档'})
                self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(saved,self.client.get('/api/game/state').json()['saved_at'])

    def test_old_session_table_migrates_without_inventing_a_save_time(self):
        conn=connect_db(h.main.DB_FILE)
        with atomic(conn):
            conn.execute('DROP TABLE campaign_session')
            conn.execute("CREATE TABLE campaign_session(id INTEGER PRIMARY KEY,save_folder TEXT NOT NULL DEFAULT '')")
            conn.execute("INSERT INTO campaign_session VALUES(1,'旧存档')")
        conn.close()
        h.main.init_db()
        state=self.client.get('/api/game/state').json()
        self.assertEqual(state['current_save_folder'],'旧存档')
        self.assertEqual(state['saved_at'],'')

    def test_old_campaign_clears_time_and_failed_export_keeps_previous_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            export_save(h.main.DB_FILE,root/'campaigns','存档')
            saved=self.client.get('/api/game/state').json()['saved_at']
            with patch.object(Path,'replace',side_effect=OSError('write failed')):
                with self.assertRaises(OSError):export_save(h.main.DB_FILE,root/'campaigns','失败')
            self.assertEqual(saved,self.client.get('/api/game/state').json()['saved_at'])
            (root/'legacy.json').write_text('{"nodes":[]}',encoding='utf-8')
            with patch.object(h.main,'BASE_DIR',str(root)),patch.object(h.main,'CAMPAIGNS_DIR',str(root/'campaigns')):
                self.client.post('/api/game/load',json={'filename':'legacy.json'})
            self.assertEqual(self.client.get('/api/game/state').json()['saved_at'],'')

    def test_load_and_export_restore_destination_after_reinitialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            campaigns = root / 'campaigns'
            source = campaigns / '测试剧本'
            source.mkdir(parents=True)
            (source / 'campaign.json').write_text(json.dumps({'nodes':[]}), encoding='utf-8')
            with patch.object(h.main,'BASE_DIR',str(root)), patch.object(h.main,'CAMPAIGNS_DIR',str(campaigns)):
                response = self.client.post('/api/game/load',json={'filename':'campaigns/测试剧本'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(self.destination(),'测试剧本')
                response = self.client.post('/api/game/export',json={'save_name':'新存档'})
                self.assertEqual(response.status_code,200,response.text)
                h.main.init_db()
                self.assertEqual(self.destination(),'新存档')
                # Loading a copied save uses the selected folder, not its source identity.
                renamed = campaigns / '副本'
                renamed.mkdir()
                (renamed / 'campaign.json').write_text((campaigns / '新存档' / 'campaign.json').read_text(encoding='utf-8'),encoding='utf-8')
                self.client.post('/api/game/load',json={'filename':'campaigns/副本'})
                self.assertEqual(self.destination(),'副本')

    def test_standalone_campaign_clears_previous_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            export_save(h.main.DB_FILE,root/'campaigns','已有存档')
            (root/'legacy.json').write_text('{"nodes":[]}',encoding='utf-8')
            with patch.object(h.main,'BASE_DIR',str(root)),patch.object(h.main,'CAMPAIGNS_DIR',str(root/'campaigns')):
                self.client.post('/api/game/load',json={'filename':'legacy.json'})
            self.assertEqual(self.destination(),'')

    def test_checkpoint_rollback_keeps_the_latest_save_destination(self):
        node=self.node()
        self.client.post('/api/game/checkpoint',json={'from_node_id':node})
        with tempfile.TemporaryDirectory() as directory:
            export_save(h.main.DB_FILE,directory,'回溯前的新存档')
            response=self.client.post('/api/game/rollback')
            self.assertEqual(response.json()['status'],'success')
            self.assertEqual(self.destination(),'回溯前的新存档')

    def test_failed_file_write_does_not_change_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            export_save(h.main.DB_FILE,directory,'成功存档')
            with patch.object(Path,'replace',side_effect=OSError('write failed')):
                with self.assertRaises(OSError):
                    export_save(h.main.DB_FILE,directory,'失败存档')
            self.assertEqual(self.destination(),'成功存档')

    def test_late_export_cannot_reassociate_a_different_world(self):
        replace=Path.replace
        def switch_world(source,target):
            result=replace(source,target)
            conn=connect_db(h.main.DB_FILE)
            try:
                with atomic(conn):
                    conn.execute("UPDATE system_state SET value='different-world' WHERE key='world_epoch'")
                    conn.execute("UPDATE campaign_session SET save_folder='另一个世界' WHERE id=1")
            finally:
                conn.close()
            return result
        with tempfile.TemporaryDirectory() as directory,patch.object(Path,'replace',switch_world):
            export_save(h.main.DB_FILE,directory,'较晚完成的存档')
        self.assertEqual(self.destination(),'另一个世界')


if __name__=='__main__':
    unittest.main()
