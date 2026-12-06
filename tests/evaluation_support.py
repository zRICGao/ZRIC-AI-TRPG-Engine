"""Isolated, process-scoped harness for the ROOT Chinese application only."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def fingerprints():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob('*.py'))}


class Sandbox:
    def __enter__(self):
        self.stack = ExitStack()
        try:
            scratch = ROOT / '.test-tmp'
            scratch.mkdir(exist_ok=True)
            self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory(
                prefix='reusable_evaluation_', dir=scratch)))
            self.stack.enter_context(patch.dict(os.environ, {
                'RPG_DB_FILE': str(self.folder / 'world.db'),
                'RPG_CAMPAIGNS_DIR': str(self.folder / 'campaigns'),
                'RPG_CONFIG_FILE': str(self.folder / 'settings.env'),
                'RPG_REPORTS_DIR': str(self.folder / 'reports'),
                'WIKI_AUTO_SYNTHESIS': 'false', 'EMBEDDING_ENABLED': 'false',
                'RERANK_ENABLED': 'false', 'LOG_LEVEL': 'ERROR',
            }))
            sys.path.insert(0, str(ROOT))
            # Never silently reuse a different application's global module graph.
            if 'main' in sys.modules:
                raise RuntimeError('Run this evaluation in a fresh Python process.')
            self.main = importlib.import_module('main')
            self.agent = importlib.import_module('agent')
            self.world = importlib.import_module('world')
            self.memory = importlib.import_module('memory_service')
            self.providers = importlib.import_module('providers')
            for name in ('main', 'agent', 'world', 'memory_service', 'knowledge', 'rag'):
                module = importlib.import_module(name)
                if Path(module.__file__).resolve() != ROOT / (name + '.py'):
                    raise RuntimeError(f'Wrong source tree: {name}')
            self.stack.enter_context(patch('wiki_jobs.start_worker'))
            self.main._startup_wire_agent()
            self.stack.enter_context(patch('memory_service.maintain_memory'))
            self.stack.enter_context(patch('trigger._batch_judge_ai', return_value={}))
            self.stack.enter_context(patch.object(self.providers.generation, 'settings',
                replace(self.providers.generation.settings, embedding_enabled=False,
                        rerank_enabled=False, timeout=45)))
            from fastapi.testclient import TestClient
            self.client = TestClient(self.main.app)
            self.stack.callback(self.client.close)
            self.conn = self.main.get_db_connection()
            self.stack.callback(self.conn.close)
            self.baseline = self.world.snapshot(self.conn)
            self.conn.commit()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def reset(self):
        from database import atomic
        with atomic(self.conn):
            self.world.restore(self.conn, self.baseline)

    def snapshot(self, tables=None):
        # Read-only and includes audit/lease tables: unlike world.snapshot(), no sync.
        tables = tables or [r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return {table: sorted((dict(r) for r in self.conn.execute(f'SELECT * FROM "{table}"')),
                              key=lambda row: json.dumps(row, sort_keys=True)) for table in tables}

    def post(self, url, **body):
        response = self.client.post(url, json=body)
        if response.status_code != 200 or response.json().get('status') not in {'success', 'already_applied'}:
            raise AssertionError(f'{url}: {response.status_code} {response.text}')
        return response.json()
