"""The end-of-game signal, against a scripted game defined here.

The game: three levels, each a fixed number of frames long, the screen changing colour with
the level. The buttons move a position. After the last level the credits roll: memory and
screen keep changing, but every button is ignored. A game-over pause (entered only by the
test) also ignores the buttons, at a lower level.
"""

from __future__ import annotations

import random

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    Confidence,
    EndingOutcome,
    EvidenceKind,
    MappingSettings,
    Notebook,
    end_of_level,
    find_candidates,
    find_progress,
    look_for_ending,
    map_game,
)

LEVEL, POS, CREDIT, MODE, TIMER = range(5)
PLAY, CREDITS, GAME_OVER = range(3)
LENGTHS = {1: 60, 2: 85, 3: 70}
LEFT, RIGHT, START = Button("Left"), Button("Right"), Button("Start")


class Scripted(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.ram[LEVEL] = 1
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.noisy = False
        self.noise = random.Random(3)

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 16, writable=True), MemoryRegion("ROM", 64, writable=False)),
            (LEFT, RIGHT, START),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000408")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if ram[MODE] == PLAY:
                ram[TIMER] += 1
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[TIMER] >= LENGTHS[ram[LEVEL]]:
                    ram[TIMER] = 0
                    if ram[LEVEL] < 3:
                        ram[LEVEL] += 1
                    else:
                        ram[MODE] = CREDITS
            elif ram[MODE] == CREDITS:
                ram[CREDIT] = (ram[CREDIT] + 1) % 256
                if self.noisy and self.noise.random() < 0.5:
                    ram[CREDIT] = (ram[CREDIT] + 1) % 256
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        data = self.ram if region == "RAM" else bytes(64)
        return bytes(data[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        if self.ram[MODE] == CREDITS:
            shade = 128 + self.ram[CREDIT] % 64  # the credits scroll on their own
        else:
            shade = 40 * self.ram[LEVEL] + 40 * (self.ram[MODE] == GAME_OVER)
        return ScreenImage(2, 2, bytes([shade]) * 12)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram


def watched_through() -> tuple[Scripted, Notebook]:
    """A game watched from power-on into the credits; the lab knows the end-of-level signal."""
    game = Scripted()
    game.connect()
    recorder = Recorder(game, ["RAM"], screen=True)
    recorder.start()
    for _ in range(300):
        recorder.step([])
    recording = recorder.recording
    progress = find_progress([recording], find_candidates(recording, "RAM"))
    level = end_of_level(progress)
    assert level is not None
    assert level.claim.startswith("a level ends when RAM 0x0000 goes up")
    notebook = Notebook(game.game_id())
    notebook.record(level)
    return game, notebook


def snapshot(game: Scripted) -> tuple[bytes, int, object]:
    return bytes(game.ram), game.frame, game.history


def test_the_credits_are_the_ending() -> None:
    game, notebook = watched_through()
    assert game.ram[MODE] == CREDITS
    before = snapshot(game)
    result = look_for_ending(game, notebook, frames=60)
    assert result.outcome is EndingOutcome.ENDING
    assert result.finding is not None
    assert notebook.get(END_OF_GAME) == result.finding
    assert result.finding.confidence is Confidence.MEDIUM
    assert result.finding.claim == (
        "the game ends once RAM 0x0000 reaches 3: the game then ignores every button "
        "(seen at 1 moment)"
    )
    (evidence,) = result.finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.supports
    assert not evidence.with_cheats
    assert evidence.trials == 4
    assert evidence.frames == (Frame(300),)
    assert evidence.details["value"] == 3
    assert evidence.details["frames"] == 60
    assert snapshot(game) == before
    assert game.write_log.is_clean


def test_seen_at_a_second_moment_is_high_never_confirmed() -> None:
    game, notebook = watched_through()
    look_for_ending(game, notebook, frames=60)
    game.advance_frames(50)
    again = look_for_ending(game, notebook, frames=60)
    assert again.finding is not None
    assert again.finding.confidence is Confidence.HIGH
    assert again.finding.claim.endswith("(seen at 2 moments)")
    assert len(again.finding.evidence) == 2
    # The same moment looked at twice is still one moment.
    third = look_for_ending(game, notebook, frames=60)
    assert third.finding is not None
    assert third.finding.claim.endswith("(seen at 2 moments)")
    assert third.finding.confidence is Confidence.HIGH


def test_normal_play_at_the_furthest_level_is_not_the_ending() -> None:
    _, notebook = watched_through()
    fresh = Scripted()
    fresh.connect()
    fresh.advance_frames(150)  # level 3, still playing
    assert fresh.ram[LEVEL] == 3
    result = look_for_ending(fresh, notebook, frames=40)
    assert result.outcome is EndingOutcome.NOT_ENDING
    assert result.reason == "the game still answers the lab's buttons here"
    assert notebook.get(END_OF_GAME) is None


def test_a_pause_below_the_furthest_level_is_not_the_ending() -> None:
    _, notebook = watched_through()
    game = Scripted()
    game.connect()
    game.advance_frames(70)
    game.ram[MODE] = GAME_OVER  # the scripted game's own state, not a lab write
    frame = game.frame
    result = look_for_ending(game, notebook, frames=60)
    assert result.outcome is EndingOutcome.NOT_ENDING
    assert result.reason == (
        "RAM 0x0000 is at 2, below the 3 it has reached before, so this isn't the furthest "
        "point of the game"
    )
    assert game.frame == frame  # nothing was played
    assert game.states == {}


def test_cant_tell_without_a_level_end() -> None:
    game = Scripted()
    game.connect()
    result = look_for_ending(game, Notebook(game.game_id()), frames=60)
    assert result.outcome is EndingOutcome.CANT_TELL
    assert "hasn't seen a level end" in result.reason
    assert game.frame == 0


def test_cant_tell_when_the_game_does_not_repeat_itself() -> None:
    game, notebook = watched_through()
    game.noisy = True
    result = look_for_ending(game, notebook, frames=60)
    assert result.outcome is EndingOutcome.CANT_TELL
    assert "two plays with no buttons" in result.reason
    assert notebook.get(END_OF_GAME) is None


def test_after_writes_the_ending_is_marked_found_with_cheats() -> None:
    game, notebook = watched_through()
    game.write_memory("RAM", 15, b"\x01", source="test cheat")
    result = look_for_ending(game, notebook, frames=60)
    assert result.finding is not None
    assert result.finding.evidence[0].with_cheats
    assert result.finding.found_with_cheats
    assert len(game.write_log) == 1  # the look itself wrote nothing


def test_bad_settings_refused() -> None:
    game, notebook = watched_through()
    for kwargs in ({"frames": 0}, {"variants": 0}, {"frames": True}, {"seed": "x"}):
        with pytest.raises(InvalidValueError):
            look_for_ending(game, notebook, **kwargs)
    with pytest.raises(InvalidValueError):
        look_for_ending(game, "notebook")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="another game"):
        look_for_ending(game, Notebook(GameId("TEST", "crc32", "99999999")))


def test_mapping_never_replaces_a_seen_ending_with_not_seen() -> None:
    game, notebook = watched_through()
    seen = look_for_ending(game, notebook, frames=60).finding
    assert seen is not None
    quick = MappingSettings(probe_frames=40, play_frames=100, plays=2, control_frames=10)
    map_game(game, notebook, quick)
    assert notebook.get(END_OF_GAME) == seen

    other = Scripted()
    other.connect()
    fresh = Notebook(other.game_id())
    map_game(other, fresh, quick)
    not_seen = fresh.get(END_OF_GAME)
    assert not_seen is not None
    assert not_seen.confidence is Confidence.UNKNOWN
    assert not_seen.claim.startswith("not seen yet")
    assert not not_seen.evidence[0].supports
    assert fresh.get(END_OF_LEVEL) is not None
