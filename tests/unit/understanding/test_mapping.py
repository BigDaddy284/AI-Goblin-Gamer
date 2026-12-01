from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Confidence,
    MappingSettings,
    Notebook,
    lab_inputs,
    map_game,
)
from practice_adapter import PracticeAdapter

QUICK = MappingSettings(probe_frames=60, play_frames=300, plays=2, control_frames=15)


@pytest.fixture
def practice() -> PracticeAdapter:
    adapter = PracticeAdapter(11)
    adapter.connect()
    return adapter


def test_practice_game_mapped_into_notebook(practice: PracticeAdapter, tmp_path: Path) -> None:
    frame = practice.current_frame()
    memory = {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    }
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK)

    assert report.watched
    assert report.candidates
    assert report.controls
    assert not report.with_cheats
    assert report.frames_played == 60 + 2 * 300
    assert set(report.recorded) == {f.subject for f in notebook}
    assert len(notebook) == len(report.recorded)
    controls = [f for f in notebook if f.subject.startswith("button ")]
    assert len(controls) == 2 * len(practice.capabilities.buttons)
    assert all(f.confidence is Confidence.CONFIRMED for f in controls)
    assert all(not f.found_with_cheats for f in notebook)

    assert practice.current_frame() == frame  # put back
    assert {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    } == memory
    assert practice.write_log.is_clean

    with GameStore(tmp_path, practice.game_id()) as store:
        notebook.save(store)
        assert list(Notebook.load(store)) == list(notebook)


def test_deterministic(practice: PracticeAdapter) -> None:
    first, second = Notebook(practice.game_id()), Notebook(practice.game_id())
    map_game(practice, first, QUICK)
    map_game(practice, second, QUICK)

    def stable(notebook: Notebook) -> list[tuple[str, str, Confidence]]:
        return [(f.subject, f.claim, f.confidence) for f in notebook]

    assert stable(first) == stable(second)


def test_other_games_notebook_refused(practice: PracticeAdapter) -> None:
    with pytest.raises(InvalidValueError, match="another game"):
        map_game(practice, Notebook(GameId("NES", "crc32", "deadbeef")), QUICK)
    with pytest.raises(InvalidValueError):
        map_game(practice, "notebook", QUICK)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        map_game(practice, Notebook(practice.game_id()), {"plays": 2})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "missing",
    [Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY, Capability.SAVE_STATES],
)
def test_needs_capabilities(missing: Capability) -> None:
    adapter = PracticeAdapter(1, frozenset(Capability) - {missing})
    adapter.connect()
    with pytest.raises(CapabilityError):
        map_game(adapter, Notebook(adapter.game_id()), QUICK)


@pytest.mark.parametrize(
    "change",
    [
        {"probe_frames": 0},
        {"play_frames": 1},
        {"plays": 0},
        {"block": 0},
        {"screen_every": 0},
        {"control_frames": -1},
        {"control_repeats": 1},
        {"seed": 1.5},
        {"plays": True},
    ],
)
def test_invalid_settings(change: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        dataclasses.replace(MappingSettings(), **change)  # type: ignore[arg-type]


def test_lab_inputs() -> None:
    buttons = (Button("A"), Button("B"), Button("C"))
    steps = lab_inputs(buttons, 95, 10, 3)
    assert len(steps) == 95
    assert steps == lab_inputs(buttons, 95, 10, 3)
    assert steps != lab_inputs(buttons, 95, 10, 4)
    assert all(len(s) <= 2 and set(s) <= set(buttons) for s in steps)
    assert all(steps[i] == steps[i - i % 10] for i in range(95))
    assert lab_inputs((Button("A"),), 5, 2, 0)[0] in ([], [Button("A")])


class StillGame(EmulatorAdapter):
    """Nothing in it ever changes, whatever is pressed; a second region is never touched."""

    def __init__(self) -> None:
        super().__init__()
        self.frame = 0
        self.states: dict[str, int] = {}
        self.fail_on_load: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 4, writable=True), MemoryRegion("ROM", 64)),
            (Button("A"),),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0000abcd")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = self.frame
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load == self.loads:
            raise RuntimeError("emulator went quiet")
        self.frame = self.states[handle.id]


def test_nothing_found_is_said_plainly() -> None:
    game = StillGame()
    game.connect()
    notebook = Notebook(game.game_id())
    report = map_game(game, notebook, QUICK)
    assert report.watched == ()
    assert report.skipped == ("RAM", "ROM")
    for subject in ("candidate values", "events", "relationships", "finish: end of level"):
        finding = notebook.get(subject)
        assert finding is not None
        assert finding.confidence is Confidence.UNKNOWN
        assert finding.claim.startswith("not found")
        assert finding.evidence[0].summary
    assert notebook.get("button A held, from frame 0").claim == (  # type: ignore[union-attr]
        "it made no difference within 15 frames"
    )


def test_probe_skips_regions_that_never_change(practice: PracticeAdapter) -> None:
    report = map_game(practice, Notebook(practice.game_id()), QUICK)
    regions = [r.name for r in practice.capabilities.regions]
    assert set(report.watched) | set(report.skipped) == set(regions)
    assert not set(report.watched) & set(report.skipped)


def test_earlier_writes_mark_everything_found_with_cheats(practice: PracticeAdapter) -> None:
    region = next(r for r in practice.capabilities.regions if r.writable)
    value = practice.read_memory(region.name, 0, 1)
    practice.write_memory(region.name, 0, value, source="test cheat")
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK)
    assert report.with_cheats
    # "Not found" findings have no supporting evidence, so "found with cheats" is about the
    # rest; every piece of evidence of every finding is marked either way.
    assert all(f.found_with_cheats for f in notebook if f.confidence > Confidence.UNKNOWN)
    assert all(e.with_cheats for f in notebook for e in f.evidence)


def test_failure_restores_and_reraises() -> None:
    game = StillGame()
    game.connect()
    game.advance_frames(7)
    game.fail_on_load = 3
    with pytest.raises(AdapterError, match="went quiet"):
        map_game(game, Notebook(game.game_id()), QUICK)
    assert game.frame == 7
