"""Releasing save states (T-510a): what the base adapter promises around freeing a state."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import AdapterError, Capability, CapabilityError, InvalidValueError
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(4)
    a.connect()
    return a


def test_a_failed_release_still_forgets_the_state(adapter: PracticeAdapter) -> None:
    handle = adapter.save_state()
    adapter.inject("release_state", "raise", times=1)
    with pytest.raises(AdapterError):
        adapter.release_state(handle)
    with pytest.raises(InvalidValueError):
        adapter.load_state(handle)  # the lab no longer trusts it
    with pytest.raises(InvalidValueError):
        adapter.release_state(handle)


def test_releasing_many_keeps_the_rest(adapter: PracticeAdapter) -> None:
    handles = []
    for _ in range(5):
        adapter.advance_frames(2)
        handles.append(adapter.save_state())
    for handle in handles[::2]:
        adapter.release_state(handle)
    for handle in handles[1::2]:
        adapter.load_state(handle)
    assert len(adapter._states) == 2  # the emulator holds only what is still needed


def test_release_needs_save_states() -> None:
    adapter = PracticeAdapter(4, capabilities=frozenset(Capability) - {Capability.SAVE_STATES})
    adapter.connect()
    with pytest.raises(CapabilityError):
        adapter.release_state(StateHandle("x"))


def test_release_refuses_a_non_handle(adapter: PracticeAdapter) -> None:
    with pytest.raises(InvalidValueError):
        adapter.release_state("s1")  # type: ignore[arg-type]
