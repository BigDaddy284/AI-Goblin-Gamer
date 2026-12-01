"""Runs the adapter contract on the practice adapter at several capability levels."""

from __future__ import annotations

from pathlib import Path

import pytest
from adapter_contract import AdapterContract

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Capability
from practice_adapter import PracticeAdapter


class TestFullPracticeAdapter(AdapterContract):
    def make_adapter(self) -> EmulatorAdapter:
        return PracticeAdapter(seed=11)


class TestReadOnlyPracticeAdapter(AdapterContract):
    def make_adapter(self) -> EmulatorAdapter:
        return PracticeAdapter(
            seed=12, capabilities=frozenset(Capability) - {Capability.WRITE_MEMORY}
        )


class TestMinimalPracticeAdapter(AdapterContract):
    def make_adapter(self) -> EmulatorAdapter:
        return PracticeAdapter(seed=13, capabilities=frozenset())


def test_contract_is_game_and_emulator_neutral() -> None:
    text = (Path(__file__).parent / "adapter_contract.py").read_text()
    assert "pytest.skip" not in text
    assert "practice_" not in text


# The contract must catch broken adapters, not only pass good ones.


class _SkipsFrames(PracticeAdapter):
    def _do_advance_frames(self, count: int) -> None:
        super()._do_advance_frames(count + 1)


class _ForgetfulStates(PracticeAdapter):
    def _do_load_state(self, handle: StateHandle) -> None:
        pass


class _WritesNothing(PracticeAdapter):
    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass


class _PowerOnDoesNothing(PracticeAdapter):
    def _do_power_on(self) -> None:
        pass


class _KeepsReleasedStates(PracticeAdapter):
    def _do_release_state(self, handle: StateHandle) -> None:
        pass


class _Broken(AdapterContract):
    def __init__(self, factory: type[PracticeAdapter]) -> None:
        self.factory = factory

    def make_adapter(self) -> EmulatorAdapter:
        return self.factory()


@pytest.mark.parametrize(
    ("factory", "check"),
    [
        (_SkipsFrames, "test_advance_frames_moves_exactly"),
        (_ForgetfulStates, "test_save_and_load_restore"),
        (_WritesNothing, "test_write_reads_back_and_is_logged"),
        (_PowerOnDoesNothing, "test_power_on_gives_a_clean_start"),
        (_KeepsReleasedStates, "test_release_frees_only_that_state"),
    ],
)
def test_contract_catches_broken_adapters(factory: type[PracticeAdapter], check: str) -> None:
    contract = _Broken(factory)
    adapter = contract.make_adapter()
    adapter.connect()
    if check == "test_save_and_load_restore":
        adapter.advance_frames(3)  # make sure loading back has something to undo
    with pytest.raises(AssertionError):
        getattr(contract, check)(adapter)
