"""Stages that end on their own, and skips (T-508d1), on a scripted three-stage course.

Stage 0: walk right 30 to reach stage 1. With ``bonus``, stage 1 lasts 300 frames whatever
the player does (walking collects coins), and with ``skip`` a tap of Start ends it at once;
without, stage 1 is walked like stage 0. Stage 2 is walked again, to stage 3. The level end
is named by a hand-made finding, as other understanding tests do.
"""

from __future__ import annotations

from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    STAGE,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    find_stages,
)

GAME = GameId("TEST", "crc32", "0508d100")
PROGRESS, PX, TIMER, COINS, NOISE = range(5)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start"))
LEFT, RIGHT, JUMP, START = BUTTONS
WALK, BONUS = 30, 300


class Course(EmulatorAdapter):
    def __init__(
        self,
        *,
        bonus: bool = True,
        skip: bool = True,
        jitter: bool = False,
        length: int = BONUS,
        loop: bool = False,
    ) -> None:
        super().__init__()
        self.bonus, self.skip, self.length = bonus, skip, length
        self.loop = loop  # after stage 2, back to stage 0 (as a game over might)
        self.jitter = jitter  # the bonus ends early by a count that carries over state loads
        self.loads = 0
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.before: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
        self.made = 0
        self.supported = frozenset(Capability)

    def _do_connect(self) -> Capabilities:
        return Capabilities(self.supported, (MemoryRegion("RAM", 16, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _next(self) -> None:
        self.ram[PROGRESS] += 1
        self.ram[PX] = 0
        if self.ram[PROGRESS] == 3 and self.loop:
            self.ram[PROGRESS] = 0
        if self.ram[PROGRESS] == 1 and self.bonus:
            self.ram[TIMER] = self.length & 0xFF
            self.ram[TIMER + 8] = self.length >> 8

    def _tick(self) -> None:
        ram = self.ram
        ram[NOISE] = (ram[NOISE] * 77 + 13 + self.frame) % 256
        pressed = self.held - self.before
        self.before = self.held
        if ram[PROGRESS] >= 3:
            return
        step = (RIGHT in self.held) - (LEFT in self.held)
        ram[PX] = min(250, max(0, ram[PX] + step))
        if ram[PROGRESS] == 1 and self.bonus:
            if ram[PX] % 8 == 0 and step:
                ram[COINS] += 1
            left = ram[TIMER] + (ram[TIMER + 8] << 8) - 1
            ram[TIMER], ram[TIMER + 8] = left & 0xFF, left >> 8
            early = self.loads * 7 if self.jitter else 0
            if left <= early or (self.skip and START in pressed):
                self._next()
        elif ram[PX] >= WALK:
            self._next()

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.before)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        ram, self.frame, self.before = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame, self.before = 0, frozenset()


def level_end(*, level: bool = True) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = {"region": "RAM", "address": PROGRESS, "size": 1, "order": None}
        details |= {"value_subject": "RAM 0x0000", "after": 1}
        seen = tuple(
            Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
            for n in (1, 2)
        )
        book.record(
            Finding(END_OF_LEVEL, "a level ends when RAM 0x0000 goes up", Confidence.HIGH, seen)
        )
    return book


def course(**options: Any) -> Course:
    adapter = Course(**options)
    adapter.connect()
    return adapter


WALKING = [[RIGHT]] * 420  # through stage 0, the bonus (if any) and stage 2


def by_value(found: tuple[Finding, ...]) -> dict[int, dict[str, object]]:
    return {
        int(e.details["value"]): dict(e.details)
        for f in found
        if f.subject.startswith(STAGE)
        for e in f.evidence
    }


# --- normal use ------------------------------------------------------------------------------


def test_the_bonus_stage_is_found_with_its_length_and_its_skip() -> None:
    found = find_stages(course(), level_end(), WALKING, wait=600)
    stages = by_value(found)
    assert set(stages) == {1}  # the walked stages don't end on their own and can't be skipped
    bonus = stages[1]
    assert bonus["ends_after"] == BONUS
    assert tuple(bonus["skips"]) == ("Start",)  # type: ignore[arg-type]
    (finding,) = (f for f in found if f.subject.startswith(STAGE))
    assert finding.subject == f"{STAGE}RAM 0x0000 at 1"
    assert finding.confidence is Confidence.HIGH
    assert "ends on its own after 300 frames" in finding.claim
    assert "Start, tapped once, skips it" in finding.claim
    summary = found[-1]
    assert summary.subject == STAGES
    assert summary.confidence is Confidence.HIGH
    assert summary.evidence[0].details["values"] == (0, 1, 2, 3)


def test_a_bonus_stage_without_a_skip_still_ends_on_its_own() -> None:
    stages = by_value(find_stages(course(skip=False), level_end(), WALKING, wait=600))
    assert set(stages) == {1}
    assert stages[1]["skips"] == ()


def test_a_stage_that_doesnt_end_the_same_way_twice_isnt_said_to_end_on_its_own() -> None:
    stages = by_value(find_stages(course(jitter=True), level_end(), WALKING, wait=600))
    assert stages[1]["ends_after"] is None
    assert tuple(stages[1]["skips"]) == ("Start",)  # type: ignore[arg-type]


def test_a_short_bonus_doesnt_make_every_button_a_skip() -> None:
    stages = by_value(find_stages(course(length=50), level_end(), WALKING, wait=600))
    assert stages[1]["ends_after"] == 50
    assert tuple(stages[1]["skips"]) == ("Start",)  # type: ignore[arg-type]


def test_a_stage_met_again_is_looked_at_once() -> None:
    found = find_stages(course(loop=True), level_end(), [[RIGHT]] * 900, wait=600)
    subjects = [f.subject for f in found]
    assert len(subjects) == len(set(subjects))
    assert found[-1].evidence[0].details["values"] == (0, 1, 2)


def test_a_bonus_longer_than_the_wait_is_not_seen_to_end() -> None:
    found = find_stages(course(skip=False), level_end(), WALKING, wait=200, short=50)
    assert [f.subject for f in found] == [STAGES]
    assert found[0].claim.startswith("not found")


def test_a_skip_is_found_even_where_the_stage_would_end_anyway_later() -> None:
    found = find_stages(course(), level_end(), WALKING, wait=200, short=50)
    stages = by_value(found)
    assert stages[1]["ends_after"] is None  # not within 200 frames
    assert tuple(stages[1]["skips"]) == ("Start",)  # type: ignore[arg-type]
    (finding,) = (f for f in found if f.subject.startswith(STAGE))
    assert finding.confidence is Confidence.MEDIUM


def test_from_a_clean_save_state() -> None:
    adapter = course()
    adapter.power_on()
    start = adapter.save_state()
    stages = by_value(find_stages(adapter, level_end(), WALKING, start=start, wait=600))
    assert set(stages) == {1}
    assert start.id in adapter.states  # the caller's state is the caller's to let go


# --- not found --------------------------------------------------------------------------------


def test_a_course_with_no_bonus_stage_is_not_found() -> None:
    found = find_stages(course(bonus=False), level_end(), WALKING, wait=600)
    assert [f.subject for f in found] == [STAGES]
    assert found[0].confidence is Confidence.UNKNOWN
    assert not found[0].evidence[0].supports
    assert "from the start of 4 stage(s)" in found[0].evidence[0].summary
    assert found[0].evidence[0].details["values"] == (0, 1, 2, 3)  # what was looked at


def test_without_a_level_end_it_says_why() -> None:
    (found,) = find_stages(course(), level_end(level=False), WALKING)
    assert found.subject == STAGES
    assert "doesn't know its progress value" in found.evidence[0].summary


# --- honesty and data integrity ---------------------------------------------------------------


def test_only_buttons_are_pressed_and_the_game_is_put_back() -> None:
    adapter = course()
    adapter.power_on()
    adapter.set_buttons([RIGHT])
    adapter.advance_frames(12)
    before, frame = bytes(adapter.ram), adapter.frame
    find_stages(adapter, level_end(), WALKING, wait=600)
    assert len(adapter.write_log) == 0
    assert adapter.history.clean
    assert adapter.states == {}
    assert bytes(adapter.ram) == before
    assert adapter.frame == frame


# --- invalid input ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"wait": 0},
        {"wait": True},
        {"short": 0},
        {"short": 600, "wait": 600},
        {"start": "power-on"},
    ],
)
def test_bad_arguments_refused(bad: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        find_stages(course(), level_end(), WALKING, **bad)  # type: ignore[arg-type]


def test_bad_inputs_and_notebook_refused() -> None:
    with pytest.raises(InvalidValueError):
        find_stages(course(), level_end(), [["Right"]])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_stages(course(), "book", WALKING)  # type: ignore[arg-type]


def test_a_start_that_isnt_clean_is_refused() -> None:
    adapter = course()
    adapter.power_on()
    adapter.write_memory("RAM", PX, b"\x05", source="cheat: test")
    dirty = adapter.save_state()
    with pytest.raises(InvalidValueError, match="clean"):
        find_stages(adapter, level_end(), WALKING, start=dirty)


def test_an_emulator_without_save_states_is_refused() -> None:
    adapter = Course()
    adapter.supported = frozenset(Capability) - {Capability.SAVE_STATES}
    adapter.connect()
    with pytest.raises(CapabilityError):
        find_stages(adapter, level_end(), WALKING)
