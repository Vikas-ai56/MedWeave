"""The fault-injecting proxy, in front of a plain echo server."""

import socket
import threading
import time

import pytest

from serving.harness import Mode, TcpProxy


@pytest.fixture
def echo():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)

    def serve():
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            threading.Thread(target=bounce, args=(connection,), daemon=True).start()

    def bounce(connection):
        with connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while data := connection.recv(4096):
                connection.sendall(data)

    threading.Thread(target=serve, daemon=True).start()
    yield f"127.0.0.1:{server.getsockname()[1]}"
    server.close()


def talk(address, payload=b"ping", wait=2.0):
    host, _, port = address.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=wait) as connection:
        started = time.monotonic()
        connection.sendall(payload)
        got = connection.recv(4096)
        return got, time.monotonic() - started


def test_bytes_pass_through_unchanged(echo):
    proxy = TcpProxy(echo)
    assert talk(proxy.address)[0] == b"ping"
    proxy.close()


def test_a_delay_is_added_in_each_direction(echo):
    proxy = TcpProxy(echo, delay=0.1)
    _, took = talk(proxy.address)
    proxy.close()
    assert 0.2 <= took < 0.5


def test_the_delay_can_be_changed_while_connections_are_open(echo):
    proxy = TcpProxy(echo)
    host, _, port = proxy.address.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=2) as connection:
        connection.sendall(b"a")
        connection.recv(10)
        proxy.set(delay=0.1)
        started = time.monotonic()
        connection.sendall(b"b")
        connection.recv(10)
        assert time.monotonic() - started >= 0.2
    proxy.close()


def test_chunks_sent_together_are_delayed_together_not_one_after_another(echo):
    proxy = TcpProxy(echo, delay=0.1)
    host, _, port = proxy.address.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=2) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        started = time.monotonic()
        for _ in range(5):
            connection.sendall(b"x" * 1000)
            time.sleep(0.01)  # far enough apart to arrive as separate chunks
        received = 0
        while received < 5000:
            received += len(connection.recv(8192))
        assert time.monotonic() - started < 0.4
    proxy.close()


def test_a_hung_link_swallows_everything(echo):
    proxy = TcpProxy(echo)
    proxy.set(mode=Mode.HANG)
    with pytest.raises(TimeoutError):
        talk(proxy.address, wait=0.4)
    proxy.close()


def test_a_cut_link_refuses_new_connections_and_ends_open_ones(echo):
    proxy = TcpProxy(echo)
    host, _, port = proxy.address.rpartition(":")
    open_connection = socket.create_connection((host, int(port)), timeout=2)
    open_connection.sendall(b"hi")
    assert open_connection.recv(10) == b"hi"
    proxy.set(mode=Mode.DOWN)
    assert open_connection.recv(10) == b""
    open_connection.close()
    try:
        assert talk(proxy.address, wait=0.5)[0] == b""
    except OSError:
        pass
    proxy.close()


def test_a_link_works_again_after_it_is_healed(echo):
    proxy = TcpProxy(echo)
    proxy.set(mode=Mode.DOWN)
    proxy.set(mode=Mode.PASS)
    assert talk(proxy.address)[0] == b"ping"
    proxy.close()
