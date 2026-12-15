"""A minimal Chrome DevTools Protocol client: stdlib WebSocket (RFC 6455) + CDP request/response.

The compute nodes have no extra packages, so this implements the small part of RFC 6455 that CDP needs (a text
client with masking, fragmentation and ping/pong) instead of depending on ``websocket-client``. Only one Chrome
process per episode is driven, so a synchronous client is enough.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import socket
import struct
import time
import urllib.parse

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class BrowserError(RuntimeError):
    """Chrome could not be started, or a CDP command failed."""


class WebSocket:
    def __init__(self, url: str, timeout: float = 30.0):
        u = urllib.parse.urlparse(url)
        if u.scheme != "ws":
            raise BrowserError(f"not a ws:// URL: {url}")
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or 80
        self.path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        self.timeout = float(timeout)
        try:
            self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        except OSError as exc:
            raise BrowserError(f"cannot connect to {url}: {exc}") from exc
        self.sock.settimeout(self.timeout)
        self._buf = b""
        self._closed = False
        self._handshake()

    # ---- handshake ---------------------------------------------------------------------
    def _handshake(self) -> None:
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET {self.path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\n"
               "Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise BrowserError("websocket handshake closed the connection")
            resp += chunk
            if len(resp) > 65536:
                raise BrowserError("websocket handshake response too large")
        head, _, rest = resp.partition(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0]
        if b" 101" not in status:
            raise BrowserError(f"websocket handshake failed: {status.decode(errors='replace')!r}")
        accept = base64.b64encode(hashlib.sha1((key + _GUID).encode()).digest())
        if accept not in head:
            raise BrowserError("websocket handshake: bad Sec-WebSocket-Accept")
        self._buf = rest

    # ---- framing -----------------------------------------------------------------------
    def send(self, text: str) -> None:
        data = text.encode()
        header = bytearray([0x81])  # FIN + text
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack("!H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack("!Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        try:
            self.sock.sendall(bytes(header) + masked)
        except OSError as exc:
            raise BrowserError(f"websocket send failed: {exc}") from exc

    def _read(self, n: int) -> bytes:
        while len(self._buf) < n:
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                raise BrowserError("websocket read timed out") from None
            except OSError as exc:
                raise BrowserError(f"websocket read failed: {exc}") from exc
            if not chunk:
                raise BrowserError("websocket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _frame(self) -> tuple[int, bytes]:
        b0, b1 = self._read(2)
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read(8))[0]
        mask = self._read(4) if masked else b""
        payload = self._read(length) if length else b""
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return (opcode | (0x80 if fin else 0)), payload

    def recv(self, timeout: float | None = None) -> str | None:
        """The next text message, or None when the peer closes."""
        if timeout is not None:
            self.sock.settimeout(timeout)
        chunks: list[bytes] = []
        try:
            while True:
                op, payload = self._frame()
                fin = bool(op & 0x80)
                base = op & 0x0F
                if base == 0x8:  # close
                    self._closed = True
                    return None
                if base == 0x9:  # ping -> pong
                    self._pong(payload)
                    continue
                if base == 0xA:  # pong
                    continue
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode(errors="replace")
        finally:
            if timeout is not None:
                self.sock.settimeout(self.timeout)

    def _pong(self, payload: bytes) -> None:
        header = bytearray([0x8A])
        n = len(payload)
        header.append(0x80 | n)
        mask = os.urandom(4)
        header += mask
        self.sock.sendall(bytes(header) + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sock.sendall(bytes([0x88, 0x80]) + os.urandom(4))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class CDP:
    """JSON-RPC over one CDP websocket; events are collected for the caller."""

    def __init__(self, ws_url: str, timeout: float = 30.0):
        self.ws = WebSocket(ws_url, timeout=timeout)
        self.timeout = timeout
        self._id = 0
        self.events: collections.deque = collections.deque(maxlen=200)

    def send(self, method: str, params: dict | None = None, session: str | None = None,
             timeout: float | None = None) -> dict:
        self._id += 1
        rid = self._id
        msg: dict = {"id": rid, "method": method, "params": dict(params or {})}
        if session:
            msg["sessionId"] = session
        self.ws.send(json.dumps(msg))
        limit = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            raw = self.ws.recv(timeout=max(0.05, deadline - time.monotonic()))
            if raw is None:
                raise BrowserError(f"CDP closed during {method}")
            try:
                reply = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if reply.get("id") != rid:
                if "method" in reply:
                    self.events.append(reply)
                continue
            if "error" in reply:
                err = reply["error"] or {}
                raise BrowserError(f"CDP {method} failed: {err.get('message') or err}")
            return reply.get("result") or {}
        raise BrowserError(f"CDP {method} timed out after {limit:.0f}s")

    def close(self) -> None:
        self.ws.close()
