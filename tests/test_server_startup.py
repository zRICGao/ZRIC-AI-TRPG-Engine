"""A loopback service must never shadow the browser's workbench address."""
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from server_startup import reserve_listener, open_when_ready


class ServerStartupTests(unittest.TestCase):
    def test_existing_loopback_listener_forces_another_port(self):
        with socket.socket() as other:
            other.bind(('127.0.0.1', 0))
            other.listen()
            port = other.getsockname()[1]
            if port == 65535:
                self.skipTest('No subsequent port available')
            with reserve_listener(port, attempts=2) as listener:
                self.assertEqual(listener.getsockname()[1], port + 1)

    def test_no_free_port_reports_failure(self):
        with socket.socket() as other:
            other.bind(('127.0.0.1', 0))
            other.listen()
            with self.assertRaisesRegex(OSError, '端口'):
                reserve_listener(other.getsockname()[1], attempts=1)

    def test_browser_waits_for_successful_startup(self):
        server = SimpleNamespace(started=False, should_exit=False)
        with patch('server_startup.webbrowser.open') as browser, \
                patch('server_startup.time.sleep', side_effect=lambda _: setattr(server, 'started', True)):
            open_when_ready(server, 'http://127.0.0.1:8001/connect')
        browser.assert_called_once_with('http://127.0.0.1:8001/connect')

    def test_failed_startup_never_opens_browser(self):
        with patch('server_startup.webbrowser.open') as browser:
            open_when_ready(SimpleNamespace(started=False, should_exit=True), 'http://localhost:8000')
        browser.assert_not_called()
