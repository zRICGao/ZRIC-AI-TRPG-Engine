"""HTTP contracts with lightweight doubles; actual weight validation is separate."""
import base64
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import providers

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('local_helper_server', ROOT / 'helpers' / 'serve.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class LocalHelperTests(unittest.TestCase):
    def test_embedding_contract_and_errors(self):
        fake = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(tolist=lambda: [[0.5, -0.25]]))
        with patch.object(server, 'ROLE', 'embedding'), patch.object(server, 'model', fake):
            client = TestClient(server.app)
            payload = {'model': 'BAAI/bge-m3', 'input': ['test'], 'encoding_format': 'base64'}
            response = client.post('/v1/embeddings', json=payload)
            self.assertEqual(response.status_code, 200)
            values = struct.unpack('<ff', base64.b64decode(response.json()['data'][0]['embedding']))
            self.assertEqual(values, (0.5, -0.25))
            payload['encoding_format'] = 'float'
            self.assertEqual(client.post('/v1/embeddings', json=payload).json()['data'][0]['embedding'], [0.5, -0.25])
            payload['model'] = 'wrong'
            self.assertEqual(client.post('/v1/embeddings', json=payload).status_code, 404)
            client.close()

    def test_rerank_preserves_input_indices(self):
        fake = SimpleNamespace(predict=lambda *args, **kwargs: SimpleNamespace(reshape=lambda _: SimpleNamespace(tolist=lambda: [0.1, 0.9])))
        with patch.object(server, 'ROLE', 'reranker'), patch.object(server, 'model', fake):
            client = TestClient(server.app)
            result = client.post('/rerank', json={'model': 'mixedbread-ai/mxbai-rerank-base-v2',
                'query': 'library', 'documents': ['sea', 'library']})
            self.assertEqual(result.status_code, 200)
            self.assertEqual([row['index'] for row in result.json()['results']], [1, 0])
            client.close()

    def test_kev_calls_systemone_without_a_cloud_key(self):
        settings = replace(providers.generation.settings, decision_provider='kev', jev_key='',
                           jev_url='http://kev:8008/v1/systemone', jev_model='kev-latest')
        from io import BytesIO
        reply = BytesIO(json.dumps({'answers': {'q': {'type': 'choice', 'choice': 'a',
                        'confidence': .9, 'probabilities': {'a': .9, 'b': .1}}}}).encode())
        question = {'q': {'type': 'choice', 'criteria': {'a': 'yes', 'b': 'no'}}}
        with patch.object(providers.generation, 'settings', settings), patch('urllib.request.urlopen', return_value=reply) as call:
            result = providers.evaluate({'test': 'state'}, question)['q']
        self.assertEqual((result.provider, result.value, result.fallback), ('kev', 'a', False))
        self.assertNotIn('Authorization', call.call_args.args[0].headers)

    def test_kev_failure_falls_back_directly_to_main_apertus(self):
        settings = replace(providers.generation.settings, decision_provider='kev')
        with patch.object(providers.generation, 'settings', settings), \
             patch.object(providers.KevDecisionProvider, 'evaluate', side_effect=TimeoutError), \
             patch.object(providers.ApertusDecisionProvider, 'evaluate', return_value={
                 'q': providers.DecisionResult(value='a', status='ok')}) as fallback:
            result = providers.evaluate({}, {'q': {'type': 'choice', 'criteria': {'a': 'yes'}}})['q']
        self.assertEqual(fallback.call_count, 1)
        self.assertEqual((result.provider, result.value, result.fallback), ('apertus', 'a', True))


if __name__ == '__main__':
    unittest.main()
