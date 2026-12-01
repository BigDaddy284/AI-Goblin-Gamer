"""Judging the end of a level again on further play (T-512c2)."""

from __future__ import annotations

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
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    MappingSettings,
    Notebook,
    end_of_level,
    find_candidates,
    find_progress,
    map_game,
    rejudge_end_of_level,
)

GAME = GameId("TEST", "crc32", "512c2000")
COINCIDE, JITTER, LEVEL, TWIN, DROPPER, SLIDER = 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D
NAME = {a: f"RAM 0x{a:04X}" for a in (COINCIDE, JITTER, LEVEL, TWIN, DROPPER, SLIDER)}
FIRST_END, SECOND_END, LATER = 50, 150, 120


class Levels(EmulatorAdapter):
    """Two levels end, at frames 50 and 150, each with a scene change. At the first end six
    values go up; only the level count (and a twin of it) goes up at the second. Of the
    others, one just holds, one goes up mid-level, one drops back and comes up again, and one
    drops to somewhere that isn't its start."""

    def __init__(self, *, twin: bool = False) -> None:
        super().__init__()
        self.frame = 0
        self.twin = twin
        self.states: dict[str, int] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        pass

    def ram(self) -> bytes:
        f = self.frame
        level = (f >= FIRST_END) + (f >= SECOND_END)
        ram = bytearray(16)
        ram[LEVEL] = level
        ram[COINCIDE] = int(f >= FIRST_END)
        ram[JITTER] = (f >= FIRST_END) + (f >= LATER)
        ram[DROPPER] = int(FIRST_END <= f < LATER or f >= SECOND_END)
        ram[SLIDER] = 0 if f < FIRST_END else (2 if f < LATER else 1)
        if self.twin:
            ram[TWIN] = level
            ram[COINCIDE] = ram[JITTER] = ram[DROPPER] = ram[SLIDER] = 0
        return bytes(ram)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return self.ram()[address : address + length]

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        raise AssertionError("nothing here writes")

    def _do_screen(self) -> ScreenImage:
        level = (self.frame >= FIRST_END) + (self.frame >= SECOND_END)
        return ScreenImage(4, 4, bytes([80 * level, 40 * level, 200 - 60 * level]) * 16)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = self.frame
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.frame = self.states[handle.id]

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.frame = 0


def play(game: Levels, start: int, end: int, *, screen: bool = True) -> Recording:
    game.frame = start
    recorder = Recorder(game, ["RAM"], screen=screen)
    recorder.start()
    for _ in range(end - start):
        recorder.step([])
    return recorder.recording


def watched(game: Levels) -> Notebook:
    """What watching up to just after the first level end gave: several values look like
    progress, and they tie."""
    first = play(game, 0, 100)
    book = Notebook(GAME)
    candidates = find_candidates(first, "RAM")
    for candidate in candidates:
        book.record(candidate.to_finding())
    progress = find_progress([first], candidates)
    for found in progress:
        book.record(found.to_finding())
    level = end_of_level(progress)
    assert level is not None
    book.record(level)
    return book


def connected(**kwargs: bool) -> Levels:
    game = Levels(**kwargs)
    game.connect()
    return game


def test_watching_alone_picks_by_address() -> None:
    # The problem this task fixes: on the first level end alone, they tie.
    game = connected()
    level = watched(game).get(END_OF_LEVEL)
    assert level is not None
    assert level.claim.startswith(f"a level ends when {NAME[COINCIDE]} goes up")


def test_further_play_names_the_level_count() -> None:
    game = connected()
    book = watched(game)
    result = rejudge_end_of_level(book, [play(game, 100, 200)], with_cheats=False)
    assert result.level_ends == ((SECOND_END, NAME[LEVEL]),)
    assert (NAME[COINCIDE], SECOND_END) in result.missed
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert (
        level.claim == f"a level ends when {NAME[LEVEL]} goes up with a scene change (seen 2 times)"
    )
    assert level.confidence is Confidence.HIGH
    assert not level.found_with_cheats
    assert all(e.details["value_subject"] == NAME[LEVEL] for e in level.evidence)
    coincide = book.get(f"progress: {NAME[COINCIDE]}")
    assert coincide is not None
    assert coincide.contradicted
    assert any("didn't go up" in e.summary for e in coincide.evidence if not e.supports)
    count = book.get(f"progress: {NAME[LEVEL]}")
    assert count is not None
    assert not count.contradicted
    assert result.end_of_level == level
    assert END_OF_LEVEL in result.recorded


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (JITTER, "went up without the scene changing"),
        (DROPPER, "dropped back without the scene changing"),
        (SLIDER, "dropped to 1, not to its start (0)"),
    ],
)
def test_values_that_fail_the_test_again_say_why(value: int, why: str) -> None:
    game = connected()
    book = watched(game)
    result = rejudge_end_of_level(book, [play(game, 100, 200)], with_cheats=False)
    reasons = dict(result.failed)
    assert why in reasons[NAME[value]]
    finding = book.get(f"progress: {NAME[value]}")
    assert finding is not None
    assert finding.contradicted
    assert any(why in e.summary for e in finding.evidence if not e.supports)


def test_with_cheats_the_choice_is_marked_until_seen_without() -> None:
    game = connected()
    book = watched(game)
    further = play(game, 100, 200)
    rejudge_end_of_level(book, [further], with_cheats=True)
    marked = book.get(END_OF_LEVEL)
    assert marked is not None
    assert marked.claim.startswith(f"a level ends when {NAME[LEVEL]}")
    assert marked.found_with_cheats
    against = book.get(f"progress: {NAME[COINCIDE]}")
    assert against is not None
    assert all(e.with_cheats for e in against.evidence if not e.supports)
    rejudge_end_of_level(book, [further], with_cheats=False)  # the same seen without cheats
    clean = book.get(END_OF_LEVEL)
    assert clean is not None
    assert clean.claim.startswith(f"a level ends when {NAME[LEVEL]}")
    assert not clean.found_with_cheats


def test_no_level_end_or_no_screens_changes_nothing() -> None:
    game = connected()
    book = watched(game)
    before = {f.subject: f for f in book}
    quiet = rejudge_end_of_level(book, [play(game, 60, 110)], with_cheats=False)
    assert quiet.level_ends == ()
    assert quiet.end_of_level is None
    blind = rejudge_end_of_level(book, [play(game, 100, 200, screen=False)], with_cheats=False)
    assert blind.level_ends == ()
    assert {f.subject: f for f in book} == before


def test_two_values_that_always_agree_give_not_sure() -> None:
    game = connected(twin=True)
    book = watched(game)
    held = book.get(END_OF_LEVEL)
    assert held is not None
    assert held.confidence > Confidence.UNKNOWN
    rejudge_end_of_level(book, [play(game, 100, 200)], with_cheats=False)
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert level.confidence is Confidence.UNKNOWN
    assert level.claim == f"not sure: a level ends when {NAME[LEVEL]} or {NAME[TWIN]} goes up"
    assert level.evidence[0].details["candidates"] == (NAME[LEVEL], NAME[TWIN])


def test_mapping_again_keeps_what_further_play_ruled_out() -> None:
    game = connected()
    book = watched(game)
    rejudge_end_of_level(book, [play(game, 100, 200)], with_cheats=False)
    game.frame = 0
    map_game(game, book, MappingSettings(probe_frames=20, play_frames=100, plays=2))
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert not level.claim.startswith(f"a level ends when {NAME[COINCIDE]}")
    coincide = book.get(f"progress: {NAME[COINCIDE]}")
    assert coincide is not None
    assert coincide.contradicted


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("notebook", []), {"with_cheats": False}),
        ((None, []), {"with_cheats": "no"}),
        ((None, []), {"with_cheats": False}),
        ((None, ["recording"]), {"with_cheats": False}),
    ],
)
def test_bad_arguments_refused(args: tuple[object, object], kwargs: dict[str, object]) -> None:
    book = Notebook(GAME)
    notebook = book if args[0] is None else args[0]
    with pytest.raises(InvalidValueError):
        rejudge_end_of_level(notebook, args[1], **kwargs)  # type: ignore[arg-type]
