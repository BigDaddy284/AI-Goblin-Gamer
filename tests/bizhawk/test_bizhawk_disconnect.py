from __future__ import annotations

import socket
import time
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.core import AdapterError, Frame

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def test_emuhawk_vanishes_then_fast_failures() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        assert adapter.current_frame() == Frame(0)
        emuhawk.vanish()
        with pytest.raises(AdapterError, match=r"closed|failed"):
            adapter.current_frame()
        started = time.monotonic()
        for _ in range(5):
            with pytest.raises(AdapterError, match="lost"):
                adapter.screen()
        assert time.monotonic() - started < 0.5
        adapter.disconnect()
        assert not adapter.is_connected
    finally:
        adapter.close()
        emuhawk.stop()


def test_silent_bridge_times_out_then_fast_failures(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(silent={"FRAME"}))
    with pytest.raises(AdapterError, match="timed out"):
        adapter.current_frame()
    started = time.monotonic()
    with pytest.raises(AdapterError, match="lost"):
        adapter.game_id()
    assert time.monotonic() - started < 0.2
    adapter.disconnect()
    assert not adapter.is_connected


def test_protocol_error_drops_the_link(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(wrong_id={"FRAME"}))
    with pytest.raises(AdapterError, match="protocol error"):
        adapter.current_frame()
    with pytest.raises(AdapterError, match="lost"):
        adapter.game_id()


def test_can_wait_again_after_loss(make_pair: MakePair) -> None:
    adapter, bridge = make_pair(Behaviour(hang_up={"FRAME"}))
    with pytest.raises(AdapterError):
        adapter.current_frame()
    adapter.disconnect()
    bridge.behaviour.hang_up = set()
    adapter.connect()
    assert adapter.current_frame() == Frame(0)


def test_waiting_keeps_port_and_polls() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=0.1)
    port = adapter.start_listening()
    try:
        assert adapter.poll_bridge() is False
        with pytest.raises(AdapterError, match="did not connect"):
            adapter.connect()
        assert adapter.port == port
        assert adapter.poll_bridge() is False
        with socket.create_connection(("127.0.0.1", port), timeout=1) as emuhawk:
            deadline = time.monotonic() + 2
            while not adapter.dialled_in and time.monotonic() < deadline:
                adapter.poll_bridge()
                time.sleep(0.01)
            # T-625a: dialled in is not yet ready; connect would still wait for the greeting.
            assert adapter.dialled_in
            assert adapter.poll_bridge() is False
            emuhawk.sendall(b"anything\n")
            deadline = time.monotonic() + 2
            while not adapter.poll_bridge() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert adapter.poll_bridge() is True
    finally:
        adapter.close()


def test_poll_without_listening_is_false() -> None:
    assert BizHawkAdapter(port=0).poll_bridge() is False
