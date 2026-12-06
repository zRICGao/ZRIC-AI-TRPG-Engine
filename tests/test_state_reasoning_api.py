"""ASGI route/dependency checks; models are stubbed and databases are isolated."""
import json
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import test_state_reasoning as harness
from database import atomic


class StateReasoningApiTests(unittest.TestCase):
    judge = harness.StateReasoningTests.judge
    proposal_for = harness.StateReasoningTests.proposal_for

    def setUp(self):
        harness.StateReasoningTests.setUp(self)
        self.client = TestClient(harness.main.app, client=('127.0.0.1', 50000))
        self.addCleanup(self.client.close)

    def analyze(self):
        with atomic(self.conn):
            event = harness.world.record_event(self.conn, 'source', self.text)
        uid = self.conn.execute('SELECT event_uid FROM world_events WHERE id=?', (event,)).fetchone()[0]
        with patch.object(harness.reasoning.generation, 'generate', return_value=json.dumps(self.proposal_for('event:'+uid))), \
                patch.object(harness.reasoning, 'decide', side_effect=self.judge):
            response = self.client.post('/api/world/reasoning/analyze', json={'event_id': event, 'operation_key': 'api', 'current_write': True})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_routes_commit_query_audit_and_idempotence(self):
        report = self.analyze()
        payload = dict(run_id=report['run_id'], operation_key='api', expected_token=report['state_token'])
        response = self.client.post('/api/world/reasoning/commit', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        response = self.client.post('/api/world/reasoning/commit', json=payload)
        self.assertEqual(response.json()['status'], 'already_applied')
        response = self.client.post('/api/world/reasoning/query', json={'query': {'entity_uid': self.uid, 'state_key': 'wet'},
                                                                      'expression': {'op': 'rule', 'key': 'wet_torch'}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()['state']['current']['value'])
        self.assertTrue(response.json()['logic']['value'])
        self.assertEqual(self.client.get('/api/world/reasoning/runs/'+report['run_id']).json()['status'], 'committed')
        self.assertIn('wet_torch', self.client.get('/api/world/reasoning/rules').json()['rules'])

    def test_stale_commit_returns_conflict_without_writing_an_event(self):
        report = self.analyze()
        with atomic(self.conn): self.conn.execute("INSERT INTO game_flags VALUES('concurrent','yes')")
        count = self.conn.execute('SELECT COUNT(*) FROM world_events').fetchone()[0]
        response = self.client.post('/api/world/reasoning/commit', json={'run_id': report['run_id'], 'operation_key': 'api', 'expected_token': report['state_token']})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM world_events').fetchone()[0], count)

    def test_nonlocal_client_cannot_read_reasoning_records(self):
        with TestClient(harness.main.app, client=('203.0.113.1', 50000)) as client:
            for path in ('rules', 'runs/missing', 'jobs'):
                self.assertEqual(client.get('/api/world/reasoning/'+path).status_code, 403)

    def test_malformed_logic_returns_validation_error(self):
        for expression in ({'op': []}, {'op': 'rule', 'key': []}, {'op': 'not', 'args': []}):
            response = self.client.post('/api/world/reasoning/query', json={'expression': expression})
            self.assertEqual(response.status_code, 422, response.text)


if __name__ == '__main__': unittest.main()
