import asyncio
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import server


def jpeg_frame(token=7, timestamp=1.25):
    return struct.pack('<Id', token, timestamp) + b'\xff\xd8synthetic\xff\xd9'


@pytest.mark.parametrize(
    ('host', 'valid'),
    [
        ('127.0.0.1', True),
        ('127.0.0.1:48291', True),
        ('localhost', True),
        ('localhost:48291', True),
        ('127.0.0.1:', False),
        ('127.0.0.1:0', False),
        ('127.0.0.1:65536', False),
        ('localhost:notaport', False),
        ('example.com:48291', False),
    ],
)
def test_good_host(host, valid):
    assert server.good_host(host) is valid


def test_same_origin_requires_matching_loopback_origin():
    assert server.same_origin('127.0.0.1:48291', 'http://127.0.0.1:48291')
    assert not server.same_origin('127.0.0.1:48291', 'https://127.0.0.1:48291')
    assert not server.same_origin('127.0.0.1:', 'http://127.0.0.1:')
    assert not server.same_origin('example.com:48291', 'http://example.com:48291')


def test_parse_frame_accepts_synthetic_and_rejects_invalid_inputs():
    token, timestamp, jpeg = server.parse_frame(jpeg_frame())
    assert token == 7
    assert timestamp == 1.25
    assert jpeg.startswith(b'\xff\xd8')

    with pytest.raises(ValueError, match='JPEG'):
        server.parse_frame(b'\0' * 12 + b'notjpeg')
    with pytest.raises(ValueError, match='frame time'):
        server.parse_frame(struct.pack('<Id', 9, -1) + b'\xff\xd8synthetic')
    with pytest.raises(ValueError, match='JPEG'):
        server.parse_frame(b'\0' * (server.MAX_IMAGE + 1))


class FakeHud:
    hand = object()


class FakeModels:
    backend = 'synthetic'

    def __init__(self):
        self.hud = FakeHud()


def test_scan_deck_origin_and_loading_error(monkeypatch):
    app = server.make_app()
    executor = ThreadPoolExecutor(max_workers=1)
    app.state.pool = executor

    async def unavailable():
        raise RuntimeError('model unavailable')

    app.state.loading = unavailable()
    client = TestClient(app)
    headers = {'Host': '127.0.0.1:48291', 'Origin': 'http://127.0.0.1:48291'}

    response = client.post('/api/deck', content=b'jpeg', headers=headers)
    assert response.status_code == 503
    assert response.json() == {'error': 'Could not load the local model files.'}

    response = client.post(
        '/api/deck',
        content=b'jpeg',
        headers={'Host': '127.0.0.1:48291', 'Origin': 'https://127.0.0.1:48291'},
    )
    assert response.status_code == 403
    executor.shutdown(wait=True)


def test_scan_deck_success_and_decode_error(monkeypatch):
    app = server.make_app()
    executor = ThreadPoolExecutor(max_workers=1)
    app.state.pool = executor

    async def models():
        return FakeModels()

    app.state.loading = models()
    monkeypatch.setattr(server, 'scan', lambda data, hand: {'cards': ['synthetic']})
    client = TestClient(app)
    headers = {'Host': '127.0.0.1:48291', 'Origin': 'http://127.0.0.1:48291'}

    response = client.post('/api/deck', content=b'jpeg', headers=headers)
    assert response.status_code == 200
    assert response.json() == {'cards': ['synthetic']}

    async def cv2_models():
        return FakeModels()

    app.state.loading = cv2_models()
    monkeypatch.setattr(server, 'scan', lambda data, hand: (_ for _ in ()).throw(cv2.error('bad jpeg')))
    response = client.post('/api/deck', content=b'jpeg', headers=headers)
    assert response.status_code == 422
    assert response.json() == {'error': 'Unreadable screenshot.'}
    executor.shutdown(wait=True)


def test_media_range_and_invalid_host(monkeypatch, tmp_path):
    video = tmp_path / 'practice.mp4'
    video.write_bytes(b'0123456789')
    monkeypatch.setattr(server, 'SAMPLE', video)

    app = server.make_app()
    client = TestClient(app)
    response = client.get(
        '/api/practice.mp4',
        headers={'Host': '127.0.0.1:48291', 'Range': 'bytes=2-5'},
    )
    assert response.status_code == 206
    assert response.headers['content-type'] == 'video/mp4'
    assert response.headers['accept-ranges'] == 'bytes'
    assert response.content == b'2345'

    response = client.get(
        '/api/practice.mp4',
        headers={'Host': '127.0.0.1:', 'Origin': 'http://127.0.0.1:'},
    )
    assert response.status_code == 403


class FakeSession:
    instances = []

    def __init__(self, models, deck=None):
        self.models = models
        self.deck = deck
        self.reset_count = 0
        self.__class__.instances.append(self)

    def reset(self):
        self.reset_count += 1

    def jpeg(self, data, timestamp):
        return {'active': True, 't': timestamp}


def test_websocket_reset_valid_frame_and_invalid_frame(monkeypatch):
    app = server.make_app()
    executor = ThreadPoolExecutor(max_workers=1)
    app.state.pool = executor

    async def models():
        return FakeModels()

    app.state.loading = models()
    monkeypatch.setattr(server, 'Session', FakeSession)
    FakeSession.instances.clear()

    client = TestClient(app)
    headers = {'Host': '127.0.0.1:48291', 'Origin': 'http://127.0.0.1:48291'}
    with client.websocket_connect('/read', headers=headers) as websocket:
        ready = websocket.receive_json()
        assert ready == {'type': 'ready', 'backend': 'synthetic'}

        websocket.send_json({'type': 'reset'})
        assert websocket.receive_json() == {'type': 'reset'}

        websocket.send_bytes(jpeg_frame(token=42, timestamp=2.5))
        assert websocket.receive_json() == {'type': 'read', 'token': 42, 'active': True, 't': 2.5}

        bad = struct.pack('<Id', 99, -1) + b'\xff\xd8synthetic'
        websocket.send_bytes(bad)
        error = websocket.receive_json()
        assert error['type'] == 'error'
        assert error['token'] == 99
        assert error['message'] == 'Invalid frame time.'

    executor.shutdown(wait=True)


def test_websocket_rejects_wrong_origin():
    app = server.make_app()
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(
            '/read',
            headers={'Host': '127.0.0.1:48291', 'Origin': 'https://127.0.0.1:48291'},
        ):
            pass
    assert exc.value.code == 1008
