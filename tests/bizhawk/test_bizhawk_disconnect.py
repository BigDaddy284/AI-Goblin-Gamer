from __future__ import annotations

import socket
import time
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.core import AdapterError, Frame, InvalidValueError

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


# --- T-628b: EmuHawk held up for a while (a menu left open, its window being moved) ----------


def test_a_reply_that_comes_late_is_waited_for_when_there_is_patience(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, _ = make_pair(Behaviour(held_up={"FRAME": 1.3}))  # the usual wait is 0.5 s
    adapter.patience = 5
    began = time.monotonic()
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        assert adapter.current_frame() == Frame(0)
    assert 1.2 < time.monotonic() - began < 3
    assert adapter.game_id().system == "PRACTICE"  # the link is whole: the next request works
    lines = [r.getMessage() for r in caplog.records if "EmuHawk" in r.getMessage()]
    assert lines[0] == (
        "EmuHawk has not answered for 0.5 s; waiting up to 5 s more (a menu left open in "
        "EmuHawk, or its window being moved, holds the game up until it is let go). The "
        "request (FRAME) has been sent again, in case it was lost on the way"
    )
    assert caplog.records[0].levelname == "WARNING"
    # Asked again when the wait so far had doubled (T-631), said as information.
    assert lines[1] == "EmuHawk still has not answered FRAME after 1 s; sent it again"
    assert lines[2].startswith("EmuHawk answered again after 1.")
    assert lines[2].endswith(" s (asked 3 times)")
    assert len(lines) == 3
    assert [r.levelname for r in caplog.records if "EmuHawk" in r.getMessage()] == [
        "WARNING",
        "INFO",
        "INFO",
    ]


def test_patience_runs_out_and_the_reason_says_how_long(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(silent={"FRAME"}))
    adapter.patience = 0.6
    began = time.monotonic()
    with pytest.raises(AdapterError, match=r"EmuHawk stopped answering \(nothing for 1\.\d s\)"):
        adapter.current_frame()
    assert 1.0 < time.monotonic() - began < 2.5  # the usual 0.5 s and the patience
    with pytest.raises(AdapterError, match="lost"):
        adapter.game_id()


def test_without_patience_a_late_reply_is_asked_for_once_more_and_no_longer(
    make_pair: MakePair,
) -> None:
    adapter, _ = make_pair(Behaviour(held_up={"FRAME": 1.6}))
    assert adapter.patience == 0  # as the window's own reads use it
    began = time.monotonic()
    with pytest.raises(AdapterError, match=r"EmuHawk stopped answering \(timed out\)"):
        adapter.current_frame()
    # The usual wait of 0.5 s, the request sent again (T-631), the usual wait once more.
    assert 0.9 < time.monotonic() - began < 1.4


def test_emuhawk_closing_during_the_wait_is_noticed_at_once(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(hang_up_after={"FRAME": 0.8}))
    adapter.patience = 30
    began = time.monotonic()
    with pytest.raises(AdapterError, match="closed the connection"):
        adapter.current_frame()
    assert time.monotonic() - began < 3  # not the 30 s


def test_after_a_loss_everything_says_the_link_was_lost_and_why(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    kept = adapter.save_state()
    other = adapter.save_state()
    bridge.behaviour.silent = {"FRAME"}
    with pytest.raises(AdapterError, match="timed out"):
        adapter.current_frame()
    why = r"the link to EmuHawk was lost: EmuHawk stopped answering \(timed out\)"
    with pytest.raises(AdapterError, match=why):
        adapter.game_id()
    with pytest.raises(AdapterError, match=why):  # not "no save state ..."
        adapter.load_state(kept)
    with pytest.raises(AdapterError, match=why):
        adapter.release_state(other)
    adapter.disconnect()
    bridge.behaviour.silent = set()
    adapter.connect()  # a new connection: the old loss is forgotten
    assert adapter.current_frame() == Frame(0)
    with pytest.raises(InvalidValueError, match="was not made during this connection"):
        adapter.load_state(kept)  # that state belonged to the connection that was lost


def test_one_wait_running_out_is_enough_whatever_the_clock_says(
    make_pair: MakePair, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seen on Windows in CI: a wait of 0.5 s ran out, a clock said 0.4999 s had passed, and the
    # adapter waited once too often. The waits that ran out are what count, not a clock.
    adapter, _ = make_pair(Behaviour(silent={"FRAME"}))
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() * 0.9)  # a clock that runs slow
    began = real()
    with pytest.raises(AdapterError, match="timed out"):
        adapter.current_frame()
    # The wait of 0.5 s, then one more after the request is sent again (T-631): not a third.
    assert 0.9 < real() - began < 1.4
