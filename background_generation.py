"""Preemptible background model calls; foreground calls never wait for this worker."""
import asyncio
import threading
from contextlib import contextmanager
import httpx

_local = threading.local()
_lock = threading.Lock()
_foreground = 0
_cancel = None


class Deferred(RuntimeError):
    pass


@contextmanager
def background():
    previous = getattr(_local, 'background', False)
    _local.background = True
    try:
        yield
    finally:
        _local.background = previous


def is_background():
    return getattr(_local, 'background', False)


def enter_foreground():
    global _foreground
    with _lock:
        _foreground += 1
        if _cancel is not None:
            _cancel.set()


def leave_foreground():
    global _foreground
    with _lock:
        _foreground -= 1


class ForegroundRequests:
    """Cancel background IO before a user request can wait for a database writer."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        foreground = scope['type']=='http' and scope.get('path','').startswith('/api/')
        if foreground:
            enter_foreground()
        try:
            await self.app(scope, receive, send)
        finally:
            if foreground:
                leave_foreground()


def request(base, key, kwargs):
    """Async transport permits cancellation even while waiting for response headers."""
    global _cancel
    from openai.types.chat import ChatCompletion
    cancel = threading.Event()
    with _lock:
        if _foreground or _cancel is not None:
            raise Deferred('Foreground generation has priority')
        _cancel = cancel
    payload = dict(kwargs)
    timeout = payload.pop('timeout', 120)
    if payload.get('stream'):
        raise ValueError('Background generation must be non-streaming')

    async def run():
        async with httpx.AsyncClient(timeout=timeout) as client:
            task = asyncio.create_task(client.post(base.rstrip('/')+'/chat/completions',
                headers={'Authorization': 'Bearer '+(key or 'local')}, json=payload))
            try:
                while not task.done():
                    if cancel.is_set():
                        raise Deferred('Preempted by foreground generation')
                    await asyncio.wait({task}, timeout=.025)
                if cancel.is_set():
                    raise Deferred('Preempted by foreground generation')
                response = await task
                response.raise_for_status()
                return ChatCompletion.model_validate(response.json())
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    try:
        return asyncio.run(run())
    finally:
        with _lock:
            if _cancel is cancel:
                _cancel = None
