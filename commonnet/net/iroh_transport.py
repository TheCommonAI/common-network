"""Common RPC over authenticated Iroh QUIC streams (iroh==1.2.0).

A process shares an endpoint and cached connections. Each RPC gets its own
bidirectional stream; inference, session semantics and gossip are unchanged.
Only endpoint public keys are accepted as destinations, not arbitrary URLs.
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import re
import threading

from commonnet.net import auth, protocol

ALPN = b"commonnet/rpc/1"
MAX_FRAME = protocol.MAX_REQUEST_BYTES + 4096
MAX_CONNECTIONS = 64
MAX_INBOUND = 32
URL_RE = re.compile(r"iroh://[0-9a-f]{64}\Z")


def is_url(value):
    return isinstance(value, str) and URL_RE.fullmatch(value) is not None


def encode(value):
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_FRAME:
        raise ValueError("Iroh RPC exceeds the frame limit")
    return raw


def dispatch(server, request):
    """Same authorization and public discovery endpoints as the HTTP server."""
    def error(status, message):
        return {"status": status, "body": {"error": message}, "server_ms": None}

    if not isinstance(request, dict):
        return error(400, "invalid RPC")
    method, path = request.get("method"), request.get("path")
    if method not in ("GET", "POST") or not isinstance(path, str) or len(path) > 128:
        return error(400, "invalid method or path")
    if server is None:
        return error(503, "peer is loading")
    body = request.get("body")
    if len(encode(body)) > server.max_request_bytes:
        return error(413, "request exceeds the size limit")
    handler = server.extra_handlers.get((method, path.partition("?")[0]))
    if handler is not None and path != "/rtc/offer":
        status, reply = handler(body)
        return {"status": status, "body": reply, "server_ms": None}
    token = request.get("token")
    if server.token is not None and (not isinstance(token, str) or
            not auth.token_matches(server.token, "Bearer " + token)):
        return error(401, "missing or wrong bearer token")
    return server.rpc(method, path, body)


class Runtime:
    def __init__(self, seed=None):
        try:
            import iroh
        except ImportError as exc:
            raise OSError("Iroh is unavailable; install iroh==1.2.0 in Common's runtime") from exc
        self.iroh = iroh
        self.seed = seed
        self.server = None
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="common-iroh")
        self.thread.start()
        try:
            self.url = self.submit(self._start(), 30)
        except Exception:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=2)
            raise

    def submit(self, coro, timeout):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise OSError("Iroh operation timed out") from exc

    async def _start(self):
        iroh = self.iroh
        iroh.iroh_ffi.uniffi_set_event_loop(asyncio.get_running_loop())
        options = {"preset": iroh.preset_n0(), "alpns": [ALPN]}
        if self.seed is not None:
            options["secret_key"] = self.seed
        self.endpoint = await iroh.Endpoint.bind(iroh.EndpointOptions(**options))
        self.connections = {}
        self.dial_lock = asyncio.Lock()
        self.inbound = asyncio.Semaphore(MAX_INBOUND)
        self.tasks = set()
        url = "iroh://" + str(self.endpoint.id()).lower()
        if not is_url(url):
            await self.endpoint.close()
            raise OSError("unexpected Iroh endpoint ID format")
        self.accept_task = asyncio.create_task(self._accept())
        # Discovery and relay registration happen before advertising an endpoint.
        try:
            await asyncio.wait_for(self.endpoint.online(), 20)
        except BaseException:
            self.accept_task.cancel()
            await self.endpoint.close()
            raise
        return url

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _accept(self):
        while True:
            incoming = await self.endpoint.accept_next()
            if incoming is None:
                return
            if len(self.tasks) >= MAX_CONNECTIONS + MAX_INBOUND:
                continue
            self._spawn(self._connection(incoming))

    async def _connection(self, incoming):
        try:
            accepting = await asyncio.wait_for(incoming.accept(), 15)
            conn = await asyncio.wait_for(accepting.connect(), 15)
            while True:
                stream = await conn.accept_bi()
                if self.inbound.locked():
                    # A bounded overload reply; no model work is queued.
                    await asyncio.wait_for(stream.send().write_all(encode({"status": 503, "body": {"error": "peer busy"}, "server_ms": None})), 5)
                    await stream.send().finish()
                    continue
                await self.inbound.acquire()
                self._spawn(self._serve(stream))
        except Exception:
            pass

    async def _serve(self, stream):
        try:
            raw = await asyncio.wait_for(stream.recv().read_to_end(MAX_FRAME), 15)
            request = json.loads(raw)
            reply = await asyncio.to_thread(dispatch, self.server, request)
            await asyncio.wait_for(stream.send().write_all(encode(reply)), 60)
            await stream.send().finish()
        except Exception:
            pass
        finally:
            self.inbound.release()

    async def _request(self, url, request):
        async with self.dial_lock:
            conn = self.connections.get(url)
            if conn is None:
                addr = self.iroh.EndpointAddr(self.iroh.EndpointId.from_string(url[7:]), None, [])
                conn = await self.endpoint.connect(addr, ALPN)
                if len(self.connections) >= MAX_CONNECTIONS:
                    self.connections.pop(next(iter(self.connections)))
                self.connections[url] = conn
        try:
            stream = await conn.open_bi()
            await stream.send().write_all(encode(request))
            await stream.send().finish()
            reply = json.loads(await stream.recv().read_to_end(MAX_FRAME))
            if (not isinstance(reply, dict) or type(reply.get("status")) is not int or
                    not 100 <= reply["status"] <= 599 or not isinstance(reply.get("body"), dict)):
                raise ValueError("invalid Iroh response")
            return reply
        except BaseException:
            if self.connections.get(url) is conn:
                self.connections.pop(url, None)
            raise

    def request(self, url, method, path, body, token, timeout):
        if not is_url(url):
            raise ValueError("invalid Iroh endpoint URL")
        try:
            return self.submit(self._request(url, {"method": method, "path": path,
                                                  "body": body, "token": token}), timeout)
        except Exception as exc:
            raise OSError(f"Iroh request failed ({type(exc).__name__})") from exc

    async def _close(self):
        self.accept_task.cancel()
        for task in tuple(self.tasks):
            task.cancel()
        await self.endpoint.close()

    def close(self):
        if self.loop.is_running():
            try:
                self.submit(self._close(), 5)
            except Exception:
                pass
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=2)


_lock = threading.Lock()
_runtime = None


def runtime(seed=None):
    global _runtime
    with _lock:
        if _runtime is not None and seed is not None and _runtime.seed != seed:
            _runtime.close()
            _runtime = None
        if _runtime is None:
            _runtime = Runtime(seed)
        return _runtime


def shutdown():
    global _runtime
    with _lock:
        if _runtime is not None:
            _runtime.close()
            _runtime = None


atexit.register(shutdown)
