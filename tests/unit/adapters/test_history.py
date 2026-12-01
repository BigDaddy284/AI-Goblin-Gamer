"""Clean-history tracking for the session and every save state (T-205)."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import History, StateHandle, WriteRecord
from ai_goblin_gamer.core import AdapterError, Frame, InvalidValueError, NotConnectedError
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(4)
    a.connect()
    return a


def poke(adapter: PracticeAdapter, source: str = "cheat-test") -> WriteRecord:
    region = next(r for r in adapter.capabilities.regions if r.writable)
    value = adapter.read_memory(region.name, 0, 1)
    return adapter.write_memory(region.name, 0, value, source=source)


def test_fresh_connection_is_clean_but_not_a_clean_start(adapter: PracticeAdapter) -> None:
    history = adapter.history
    assert history.clean
    assert history.writes == ()
    assert not history.from_power_on  # the past before connecting is unknown
    assert not history.clean_start
    assert adapter.write_log.is_clean


def test_write_taints_timeline_and_session(adapter: PracticeAdapter) -> None:
    record = poke(adapter)
    assert adapter.history.writes == (record,)
    assert not adapter.history.clean
    assert not adapter.write_log.is_clean


def test_states_remember_their_history(adapter: PracticeAdapter) -> None:
    clean = adapter.save_state()
    adapter.advance_frames(3)
    first = poke(adapter, "first")
    dirty = adapter.save_state()
    second = poke(adapter, "second")
    assert adapter.state_history(clean).clean
    assert adapter.state_history(dirty).writes == (first,)  # later writes don't leak back
    assert adapter.history.writes == (first, second)

    adapter.load_state(clean)
    assert adapter.history.clean  # the game really is back in an unwritten state
    assert not adapter.write_log.is_clean  # but the session never becomes clean again
    assert len(adapter.write_log) == 2

    adapter.load_state(dirty)
    after_load: tuple[WriteRecord, ...] = adapter.history.writes
    assert after_load == (first,)


def test_chains_of_states(adapter: PracticeAdapter) -> None:
    a = adapter.save_state()
    poke(adapter)
    b = adapter.save_state()
    adapter.load_state(a)
    adapter.advance_frames(10)
    c = adapter.save_state()
    assert adapter.state_history(c).clean
    adapter.load_state(b)
    adapter.advance_frames(10)
    d = adapter.save_state()
    assert not adapter.state_history(d).clean  # descends from a written state


def test_failed_write_still_taints(adapter: PracticeAdapter) -> None:
    adapter.inject("write_memory")
    with pytest.raises(AdapterError):
        poke(adapter)
    assert not adapter.history.clean
    assert not adapter.write_log.is_clean
    assert not adapter.state_history(adapter.save_state()).clean


def test_failed_load_carries_both_histories(adapter: PracticeAdapter) -> None:
    first = poke(adapter, "first")
    target = adapter.save_state()
    second = poke(adapter, "second")
    adapter.inject("load_state")
    with pytest.raises(AdapterError):
        adapter.load_state(target)
    assert adapter.history.writes == (first, second)  # no duplicates
    assert not adapter.history.from_power_on


def test_failed_load_of_clean_state_keeps_live_writes(adapter: PracticeAdapter) -> None:
    clean = adapter.save_state()
    record = poke(adapter)
    adapter.inject("load_state")
    with pytest.raises(AdapterError):
        adapter.load_state(clean)
    assert adapter.history.writes == (record,)


def test_unknown_states_refused_before_the_emulator(adapter: PracticeAdapter) -> None:
    adapter.inject("load_state", times=None)  # would raise AdapterError if reached
    for handle in (StateHandle("never-made"),):
        with pytest.raises(InvalidValueError, match="history is unknown"):
            adapter.load_state(handle)
        with pytest.raises(InvalidValueError):
            adapter.state_history(handle)
    with pytest.raises(InvalidValueError):
        adapter.state_history("state")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        adapter.load_state("state")  # type: ignore[arg-type]


def test_reconnect_forgets_states_and_history(adapter: PracticeAdapter) -> None:
    poke(adapter)
    handle = adapter.save_state()
    adapter.disconnect()
    with pytest.raises(NotConnectedError):
        _ = adapter.history
    with pytest.raises(NotConnectedError):
        adapter.state_history(handle)
    adapter.connect()
    assert adapter.history.clean
    assert not adapter.write_log.is_clean  # the session remembers
    with pytest.raises(InvalidValueError):
        adapter.load_state(handle)
    with pytest.raises(InvalidValueError):
        adapter.state_history(handle)


def test_history_needs_connection() -> None:
    with pytest.raises(NotConnectedError):
        _ = PracticeAdapter().history


def test_history_value_rules() -> None:
    record = WriteRecord(Frame(0), "RAM", 0, b"\x01", "cheat")
    assert History(True).clean_start
    assert not History(True, (record,)).clean_start
    assert not History(False).clean_start
    assert History(False).clean
    grown = History(True).with_write(record)
    assert grown.writes == (record,)
    assert grown.from_power_on
    with pytest.raises(InvalidValueError):
        History(1)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        History(False, [record])  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        History(False, ("write",))  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        History(False).from_power_on = True  # type: ignore[misc]
