"""Configuration precedence, public model aliases and persisted UI settings."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from providers import Settings, generation
from runtime_config import load_environment, validate_container_settings


class RuntimeConfigTests(unittest.TestCase):
    def test_source_launcher_inherits_root_config_with_local_and_process_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'track_2b' / 'src'
            source.mkdir(parents=True)
            (root / 'main.py').touch()
            (root / '.env').write_text(
                'APERTUS_BASE_URL=https://remote.test/v1\nAPERTUS_API_KEY=root-key\n', encoding='utf-8')
            env = load_environment(source, {})
            self.assertEqual(env['LLM_BASE_URL'], 'https://remote.test/v1')
            self.assertEqual(env['LLM_API_KEY'], 'root-key')
            (source / '.env').write_text('LLM_BASE_URL=http://local.test/v1\n', encoding='utf-8')
            self.assertEqual(load_environment(source, {})['LLM_BASE_URL'], 'http://local.test/v1')
            self.assertEqual(load_environment(source, {'LLM_BASE_URL': 'http://llm:8000/v1'})[
                'LLM_BASE_URL'], 'http://llm:8000/v1')

    def test_packaged_source_does_not_inherit_unrelated_parent_env(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'track_2b' / 'src'
            source.mkdir(parents=True)
            (root / '.env').write_text('LLM_API_KEY=unrelated-key\n', encoding='utf-8')
            self.assertNotIn('LLM_API_KEY', load_environment(source, {}))

    def test_aliases_include_an_explicit_empty_key(self):
        with patch.dict(os.environ, {'LLM_NAME': 'test-model', 'LLM_BASE_URL': 'http://model:8000/v1',
                                    'LLM_API_KEY': '', 'APERTUS_API_KEY': 'must-not-win'}, clear=True):
            settings = Settings.from_env()
        self.assertEqual((settings.model, settings.base_url, settings.api_key),
                         ('test-model', 'http://model:8000/v1', ''))

    def test_layer_precedence_is_stronger_than_alias_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / '.env').write_text('LLM_NAME=project\nLLM_API_KEY=project-secret\n', encoding='utf-8')
            saved = root / 'saved.env'
            saved.write_text('APERTUS_MODEL=persisted\nAPERTUS_API_KEY=persisted-secret\n', encoding='utf-8')
            env = load_environment(root, {'RPG_CONFIG_FILE': str(saved), 'APERTUS_MODEL': 'process'})
            self.assertEqual(env['LLM_NAME'], 'process')
            self.assertEqual(env['LLM_API_KEY'], 'persisted-secret')
            self.assertEqual(env['APERTUS_MODEL'], 'process')
            self.assertEqual(load_environment(root, {'RPG_CONFIG_FILE': str(saved), 'LLM_API_KEY': ''})['APERTUS_API_KEY'], '')

    def test_legacy_environment_still_works(self):
        with patch.dict(os.environ, {'APERTUS_MODEL': 'legacy', 'APERTUS_BASE_URL': 'http://host/v1'}, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.model, 'legacy')
        validate_container_settings(settings)

    def test_invalid_startup_configuration_has_no_secret_in_error(self):
        for model, address in [('', 'http://host/v1'), ('name', ''), ('name', 'https://user:secret@host/v1'),
                               ('name', 'http://host:bad/v1')]:
            with self.subTest(model=model, address=address):
                with self.assertRaises(ValueError) as failure:
                    validate_container_settings(Settings(model=model, base_url=address))
                self.assertNotIn('secret', str(failure.exception))

    def test_ui_settings_survive_a_fresh_environment(self):
        import config_api
        old_base, old_reload = config_api._base_dir, config_api._reload_rag
        old_settings = generation.settings
        self.addCleanup(config_api.configure_settings_api, old_base, old_reload)
        self.addCleanup(generation.configure, old_settings)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            file = Path(folder) / 'persistent' / 'settings.env'
            os.environ['RPG_CONFIG_FILE'] = str(file)
            config_api.configure_settings_api(folder, None)
            app = FastAPI()
            app.include_router(config_api.config_router)
            with TestClient(app) as client:
                response = client.post('/api/config', json={'apertus_model': 'saved-model',
                    'apertus_base_url': 'http://model/v1', 'apertus_api_key': 'private-key', 'rerank_enabled': False})
                self.assertEqual(response.status_code, 200)
                self.assertNotIn('private-key', response.text)
            resolved = load_environment(folder, {'RPG_CONFIG_FILE': str(file)})
            with patch.dict(os.environ, resolved, clear=True):
                restored = Settings.from_env()
            self.assertEqual((restored.model, restored.api_key), ('saved-model', 'private-key'))
            self.assertFalse((Path(folder) / '.env').exists())


if __name__ == '__main__':
    unittest.main()
