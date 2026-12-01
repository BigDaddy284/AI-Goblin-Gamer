"""Counting save-state loads (T-510b): the record a "no thinking ahead" rule is judged from."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import AdapterError
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(4)
    a.connect()
    return a


def test_only_successful_loads_count(adapter: PracticeAdapter) -> None:
    assert adapter.state_loads == 0
    handle = adapter.save_state()
    other = adapter.save_state()
    assert adapter.state_loads == 0  # saving isn't loading
    adapter.load_state(handle)
    adapter.load_state(handle)
    assert adapter.state_loads == 2
    adapter.inject("load_state", "raise", times=1)
    with pytest.raises(AdapterError):
        adapter.load_state(handle)
    assert adapter.state_loads == 2  # a failed load doesn't count
    adapter.release_state(other)
    adapter.advance_frames(3)
    adapter.power_on()
    assert adapter.state_loads == 2


def test_a_new_connection_counts_from_zero(adapter: PracticeAdapter) -> None:
    adapter.load_state(adapter.save_state())
    adapter.disconnect()
    adapter.connect()
    assert adapter.state_loads == 0
