"""A TCP proxy that sits on a link and makes it behave badly on purpose.

It forwards bytes without reading them (TLS passes straight through), so a link between two real processes
can be slowed, hung or cut while both ends run unchanged:

- `delay`: every byte arrives that many seconds later than it was sent, in order. It adds latency without
  adding bandwidth limits, so two chunks sent together still arrive together.
- `hang`: connections are accepted and everything sent is swallowed; nothing ever comes back.
- `down`: new connections are refused and open ones are cut.

The mode can be changed while traffic flows.
"""

import queue
import socket
import threading
import time
from enum import StrEnum

CHUNK = 64 * 1024


class Mode(StrEnum):
    PASS = "pass"
    HANG = "hang"
    DOWN = "down"


class Pipe(threading.Thread):
    """Copies one direction of one connection, releasing each chunk `delay` seconds after it arrived."""

    def __init__(self, source: socket.socket, sink: socket.socket, proxy: "TcpProxy") -> None:
        super().__init__(daemon=True)
        self.source, self.sink, self.proxy = source, sink, proxy
        self.pending: queue.Queue[tuple[float, bytes] | None] = queue.Queue()
        self.writer = threading.Thread(target=self.write, daemon=True)

    def run(self) -> None:
        self.writer.start()
        try:
            while data := self.source.recv(CHUNK):
                if self.proxy.mode is Mode.PASS:
                    self.pending.put((time.monotonic() + self.proxy.delay, data))
        except OSError:
            pass
        finally:
            self.pending.put(None)

    def write(self) -> None:
        try:
            while (item := self.pending.get()) is not None:
                due, data = item
                time.sleep(max(0.0, due - time.monotonic()))
                if self.proxy.mode is not Mode.PASS:
                    continue
                self.sink.sendall(data)
        except OSError:
            pass
        finally:
            for end in (self.source, self.sink):
                try:
                    end.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                end.close()


class TcpProxy:
    def __init__(self, target: str, delay: float = 0.0, listen_host: str = "127.0.0.1") -> None:
        host, _, port = target.rpartition(":")
        self.target = (host, int(port))
        self.delay = delay
        self.mode = Mode.PASS
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((listen_host, 0))
        self.listener.listen(128)
        self.port = self.listener.getsockname()[1]
        self.address = f"{listen_host}:{self.port}"
        self.open: list[socket.socket] = []
        self.lock = threading.Lock()
        self.closed = False
        threading.Thread(target=self.accept, daemon=True).start()

    def set(self, *, delay: float | None = None, mode: Mode | None = None) -> None:
        if delay is not None:
            self.delay = delay
        if mode is not None:
            self.mode = mode
            if mode is Mode.DOWN:
                self.cut()

    def cut(self) -> None:
        with self.lock:
            victims, self.open = self.open, []
        for connection in victims:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()

    def accept(self) -> None:
        while not self.closed:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            if self.mode is Mode.DOWN:
                client.close()
                continue
            threading.Thread(target=self.serve, args=(client,), daemon=True).start()

    def serve(self, client: socket.socket) -> None:
        try:
            # Windows retries refused loopback connections for about two seconds.
            # A dead local worker must fail fast enough for the neighbour to answer.
            timeout = 0.2 if self.target[0] == "127.0.0.1" else 5
            upstream = socket.create_connection(self.target, timeout=timeout)
        except OSError:
            client.close()
            return
        upstream.settimeout(None)
        for connection in (client, upstream):
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self.lock:
            self.open += [client, upstream]
        Pipe(client, upstream, self).start()
        Pipe(upstream, client, self).start()

    def close(self) -> None:
        self.closed = True
        self.listener.close()
        self.cut()
