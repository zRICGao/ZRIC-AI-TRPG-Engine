"""Pairing protects LAN routes, while the host remains usable without a login."""
import unittest
from unittest.mock import patch
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from device_link import DeviceSession, DeviceAccessMiddleware, create_router


class DeviceLinkTests(unittest.TestCase):
    def setUp(self):
        self.session = DeviceSession()
        self.app = FastAPI()
        self.app.add_middleware(DeviceAccessMiddleware, session=self.session)
        self.app.include_router(create_router(self.session, lambda: 7))
        self.app.get('/')(lambda: {'world': 'shared'})
        self.app.post('/api/change')(lambda: {'status': 'success'})
        @self.app.websocket('/ws/echo')
        async def echo(websocket: WebSocket):
            from starlette.websockets import WebSocketDisconnect
            await websocket.accept()
            try:
                while True:
                    await websocket.receive_text()
                    await websocket.send_json({'world':'shared'})
            except WebSocketDisconnect:
                pass
        self.host = TestClient(self.app, client=('127.0.0.1', 41000))
        self.phone = TestClient(self.app, client=('192.168.2.9', 41001))
        self.network = patch('device_link.lan_addresses', return_value=['192.168.2.5'])
        self.network.start()

    def tearDown(self):
        self.host.close()
        self.phone.close()
        self.network.stop()

    def pair(self):
        info = self.host.post('/api/devices/enable').json()
        self.assertIn('192.168.2.5:8000/join?', info['url'])
        from urllib.parse import urlsplit
        url = urlsplit(info['url'])
        response = self.phone.get(url.path+'?'+url.query)
        self.assertEqual(response.status_code, 404)  # The test app has no index.html page.
        self.assertTrue(self.phone.cookies.get('apertus_device'))
        return info

    def test_pair_revocation_and_host_survives(self):
        self.assertEqual(self.phone.get('/').status_code, 403)
        self.assertEqual(self.host.get('/').json(), {'world':'shared'})
        self.pair()
        self.assertEqual(self.phone.get('/').json(), {'world':'shared'})
        self.assertEqual(self.phone.post('/api/devices/disable').status_code, 403)
        self.host.post('/api/devices/disable')
        self.assertEqual(self.phone.get('/').status_code, 403)
        self.assertEqual(self.host.get('/').status_code, 200)

    def test_cannot_enable_from_another_site_or_without_network(self):
        response=self.host.post('/api/devices/enable',headers={'Origin':'https://elsewhere.example'})
        self.assertEqual(response.status_code, 403)
        with patch('device_link.lan_addresses', return_value=[]):
            self.assertEqual(self.host.post('/api/devices/enable').status_code, 409)
        self.assertFalse(self.session.status()['enabled'])

    def test_invalid_and_previous_pairing_links_fail(self):
        self.host.post('/api/devices/enable')
        token=self.session.token
        self.assertEqual(self.phone.get('/join?token=wrong').status_code, 403)
        self.host.post('/api/devices/disable')
        self.host.post('/api/devices/enable')
        self.assertEqual(self.phone.get('/join?token='+token).status_code, 403)

    def test_qr_local_generation_and_network_choice(self):
        self.assertEqual(self.host.get('/api/devices/qr.svg').status_code, 409)
        self.host.post('/api/devices/enable')
        response=self.host.get('/api/devices/qr.svg?view=phone')
        self.assertEqual(response.status_code, 200)
        self.assertIn('image/svg+xml',response.headers['content-type'])
        self.assertIn('<svg',response.text)
        self.assertEqual(response.headers['cache-control'],'no-store')
        self.assertEqual(self.host.get('/api/devices/link?address=8.8.8.8').status_code,400)

    def test_two_clients_share_revision_and_presence(self):
        self.pair()
        a=self.host.get('/api/devices/state?client=host').json()
        b=self.phone.get('/api/devices/state?client=phone').json()
        self.assertEqual(b['connected_devices'],2)
        self.assertEqual(a['revision'],b['revision'])
        self.phone.post('/api/change')
        updated=self.host.get('/api/devices/state').json()
        self.assertNotEqual(a['revision'],updated['revision'])
        self.assertEqual(updated['current_scene_id'],7)
        self.assertEqual(self.host.get('/api/devices/state').json()['revision'],updated['revision'])

    def test_unpaired_websocket_denied(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect):
            with self.phone.websocket_connect('/ws/player'):
                pass

    def test_an_open_socket_cannot_receive_data_after_revocation(self):
        from starlette.websockets import WebSocketDisconnect
        self.pair()
        with self.phone.websocket_connect('/ws/echo') as ws:
            ws.send_text('before')
            self.assertEqual(ws.receive_json(),{'world':'shared'})
            self.host.post('/api/devices/disable')
            ws.send_text('after')
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()
