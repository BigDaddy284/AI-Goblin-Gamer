"""Finding how play starts (T-512a), on a scripted game with opening screens."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from scroller_game import Scroller
from way_replay import spy_on_ways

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
from ai_goblin_gamer.observation.memory_changes import ByteChange
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import demonstrate
from ai_goblin_gamer.understanding import (
    Confidence,
    ControlEffect,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Notebook,
    Press,
    Verdict,
    learn_controls,
    starting,
)
from ai_goblin_gamer.understanding.starting import (
    PLAY_START,
    PlayStart,
    StartPress,
    reach_play,
    retrace_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000512a")


@pytest.fixture(autouse=True)
def _every_way_replays(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """T-748a plan change 3: every moment the further search judges is reached by its way."""
    seen = spy_on_ways(monkeypatch)
    yield
    assert seen.wrong == []


SCREEN, POS, AIR, NOISE, WAIT, PREVIOUS, CHOICE = range(7)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start", "Select"))
LEFT, RIGHT, JUMP, START, SELECT = BUTTONS


class Opening(EmulatorAdapter):
    """Opening screens, each left by a newly pressed button; then play, where three move."""

    def __init__(
        self,
        screens: tuple[Button, ...],
        *,
        dead: bool = False,
        menu: bool = False,
        boot: int = 0,
        fade: int = 10,
        every_menu: bool = False,
    ) -> None:
        super().__init__()
        self.every_menu = every_menu  # every opening screen is such a menu, not only the first
        self.unsteady: random.Random | None = None  # set: the last byte changes on its own
        self.boot = boot  # frames from power-on during which no input is taken
        self.fade = fade  # frames after an opening screen is left before input is taken
        self.screens = screens
        self.dead = dead  # nothing ever responds
        self.menu = menu  # on the first screen, Left and Right change a choice once per press
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), BUTTONS)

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

    def _tick(self) -> None:
        ram = self.ram
        ram[NOISE] = (ram[NOISE] * 5 + 3) % 256
        if self.unsteady is not None:
            ram[7] = self.unsteady.randrange(256)  # not part of a saved state: never repeats
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PREVIOUS]
        ram[PREVIOUS] = mask
        if self.dead or self.frame < self.boot:
            return
        if ram[WAIT]:
            ram[WAIT] -= 1
            return
        if ram[SCREEN] < len(self.screens):
            if self.menu and (ram[SCREEN] == 0 or self.every_menu):
                for button, step in ((LEFT, 255), (RIGHT, 1), (SELECT, 2)):
                    if new & (1 << BUTTONS.index(button)):
                        ram[CHOICE] = (ram[CHOICE] + step) % 256
            if new & (1 << BUTTONS.index(self.screens[ram[SCREEN]])):
                ram[SCREEN] += 1
                ram[WAIT] = self.fade  # a fade before the next screen takes input
            return
        ram[POS] = (ram[POS] + 2 * ((RIGHT in self.held) - (LEFT in self.held))) % 256
        if ram[AIR]:
            ram[AIR] -= 1
        elif JUMP in self.held:
            ram[AIR] = 12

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
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(8)
        self.frame = 0


def game(
    *screens: Button,
    dead: bool = False,
    menu: bool = False,
    boot: int = 0,
    fade: int = 10,
    every_menu: bool = False,
) -> Opening:
    adapter = Opening(screens, dead=dead, menu=menu, boot=boot, fade=fade, every_menu=every_menu)
    adapter.connect()
    return adapter


def test_one_opening_screen_is_left_and_play_found() -> None:
    adapter = game(START)
    start = reach_play(adapter)
    assert [(p.button, p.press) for p in start.presses] == [(START, Press.TAP)]
    assert start.responsive_before == ()  # Start acts once: holding it does no more
    assert start.responsive == ("Jump", "Left", "Right")
    assert start.found
    assert adapter.ram[SCREEN] == 1  # the game was left in play
    assert start.reached == adapter.current_frame()
    assert start.reached.number == start.frames + start.settle
    finding = start.to_finding()
    assert finding.subject == PLAY_START
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim.startswith("Start tapped: afterwards 3 buttons steer the game")
    (evidence,) = finding.evidence
    (press,) = evidence.details["presses"]
    assert dict(press) == {
        "button": "Start",
        "press": "tapped",
        "responsive_after": ("Jump", "Left", "Right"),
    }
    assert tuple(evidence.details["responsive_before"]) == ()


def test_two_screens_in_a_row_take_two_presses_in_order() -> None:
    adapter = game(START, SELECT)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START, SELECT]
    assert start.presses[0].responsive_after == ()  # another opening screen
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[SCREEN] == 2


def test_presses_that_lead_nowhere_better_are_taken_back() -> None:
    # One press is allowed: Start leads to another opening screen, where no more buttons
    # respond than before, so the search would put the game back where it started.
    #
    # Updated on purpose by T-724 (AC 6, the planner's accepted exception): that moment doesn't
    # show play, so the lab looks further, and from the screen after Start, Select and 300
    # frames of nothing lead to play. Was: no presses, frame 0, screen 0. Now: Start tapped,
    # then Select tapped (rested 270), frame 370, in play.
    adapter = game(START, SELECT)
    start = reach_play(adapter, steps=1)
    assert [(p.button, p.press, p.rested) for p in start.presses] == [
        (START, Press.TAP, 0),
        (SELECT, Press.TAP, 270),
    ]
    assert adapter.ram[SCREEN] == 2
    assert start.reached == Frame(370)
    assert start.opposed == (("RAM", POS, "Right", "Left"),)
    assert adapter.states == {}
    # Without looking further, as before T-724: the game is put back where it started.
    plain = game(START, SELECT)
    before = reach_play(plain, steps=1, extra=0)
    assert before.presses == ()
    assert plain.ram[SCREEN] == 0
    assert before.reached == Frame(0)
    assert plain.states == {}


def test_a_menu_whose_buttons_act_once_is_not_play() -> None:
    # The first screen is a menu where Left and Right change a choice and Start begins:
    # every button there acts once, so more buttons are active on the menu than in play,
    # but none steers. Play is where holding a direction keeps moving.
    adapter = game(START, menu=True)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START]
    assert adapter.ram[SCREEN] == 1
    assert start.responsive == ("Jump", "Left", "Right")


def test_already_in_play_nothing_is_pressed() -> None:
    adapter = game()
    start = reach_play(adapter)
    assert start.presses == ()
    assert not start.found
    assert start.responsive == ("Jump", "Left", "Right")
    assert start.reached == Frame(0)
    assert start.describe().startswith("no press made more buttons steer; 3 already")
    assert start.to_finding().confidence is Confidence.UNKNOWN


def test_when_nothing_responds_play_is_not_found() -> None:
    adapter = game(START, dead=True)
    start = reach_play(adapter)
    assert start.presses == ()
    assert start.responsive == ()
    assert start.describe().startswith("not found:")
    finding = start.to_finding()
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.claim.startswith("not found")


def test_only_buttons_are_pressed_and_nothing_is_left_behind() -> None:
    adapter = game(START, SELECT)
    reach_play(adapter)
    assert len(adapter.write_log) == 0
    assert adapter.history.clean
    assert adapter.states == {}  # every save state it made was let go


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_play_is_reached_from_power_on(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    start = reach_play(adapter)
    assert start.found
    assert len(start.responsive) > len(start.responsive_before)
    assert adapter.history.clean
    assert len(adapter.write_log) == 0


@pytest.mark.parametrize(
    "bad", [{"frames": 0}, {"frames": True}, {"settle": -1}, {"steps": 0}, {"steps": 1.5}]
)
def test_bad_arguments_refused(bad: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        reach_play(game(START), **bad)  # type: ignore[arg-type]


# --- T-624c: moments that take no input, presses that lead to the same place, the log -------


def replayed(adapter: Opening, start: PlayStart) -> tuple[bytes, int]:
    """Power on and play the way in: the memory and frame it ends at."""
    adapter.power_on()
    for held in start.steps():
        adapter.set_buttons(held)
        adapter.advance_frames(1)
    adapter.set_buttons([])
    return bytes(adapter.ram), adapter.frame


def test_a_game_that_takes_no_input_at_first_is_waited_for() -> None:
    adapter = game(START, boot=300)
    start = reach_play(adapter)
    assert start.waited == 360  # three waits of 120: input is taken from frame 300
    assert [(p.button, p.press, p.rested) for p in start.presses] == [(START, Press.TAP, 0)]
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[SCREEN] == 1
    assert start.reached.number == 360 + start.frames + start.settle
    reached = (bytes(adapter.ram), adapter.frame)
    path = start.press_steps()
    assert len(path) == 2  # the wait, then the press
    assert path[0] == ((),) * 360
    assert replayed(adapter, start) == reached
    assert start.describe().startswith(
        "360 frames of nothing, then Start tapped: afterwards 3 buttons steer the game"
    )
    finding = start.to_finding()
    assert finding.evidence[0].details["waited"] == 360
    assert PlayStart.from_finding(finding) == start


def test_a_fade_longer_than_the_settle_is_rested_through() -> None:
    adapter = game(START, fade=200)
    start = reach_play(adapter)
    (press,) = start.presses
    assert (press.button, press.rested) == (START, 240)  # input again 200 frames after the tap
    assert start.waited == 0
    assert start.responsive == ("Jump", "Left", "Right")
    reached = (bytes(adapter.ram), adapter.frame)
    assert adapter.frame == start.frames + start.settle + 240
    assert replayed(adapter, start) == reached
    finding = start.to_finding()
    assert finding.evidence[0].details["presses"][0]["rested"] == 240
    assert PlayStart.from_finding(finding) == start


def test_when_nothing_ever_answers_the_game_is_put_back(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = game(START, dead=True)
    adapter.advance_frames(7)
    learned = count_learning(monkeypatch)
    start = reach_play(adapter, wait=100, patience=450)
    assert not start.found
    assert (start.waited, start.presses) == (0, ())
    assert adapter.frame == 7 == start.reached.number
    # At once, then after 100, 200, 300 and 400 frames: 500 is too long. Updated on purpose by
    # T-724 (AC 6, the planner's accepted exception): nothing shows play, so the lab looks
    # further, from frame 7, and judges two more moments: a press followed by 300 frames of
    # nothing (frame 327; every other press leads to the same moment) and 300 frames of nothing
    # (frame 307; 600 is past the patience). Was: [7, 107, 207, 307, 407]. The way in is as before.
    # Updated on purpose by T-748a (AC 7, plan change 1): every press leads where doing nothing
    # does after 20 + 30 frames, so none is followed (no 327); at frame 307 no button steers,
    # so it is waited through at once: 300 more frames (frame 607; 600 is past the patience),
    # and that moment is looked from, by presses only (it was reached by waiting). Was (T-724):
    # [7, 107, 207, 307, 407, 327, 307].
    assert len(learned) == 7
    assert learned == [7, 107, 207, 307, 407, 307, 607]
    assert adapter.states == {}
    assert "waited" not in start.to_finding().evidence[0].details


def count_learning(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The frame of every time the controls are learned from now on."""
    learned: list[int] = []

    def counted(adapter: EmulatorAdapter, *, frames: int) -> tuple[ControlEffect, ...]:
        learned.append(adapter.current_frame().number)
        return learn_controls(adapter, frames=frames)

    monkeypatch.setattr(starting, "learn_controls", counted)
    return learned


def test_presses_that_lead_to_the_same_moment_are_not_learned_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every button changes the game's copy of the pad, so each "did something"; only Start
    # leads anywhere doing nothing doesn't. Tapping and holding Start lead to the same moment.
    adapter = game(START)
    learned = count_learning(monkeypatch)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START]
    # At the start; after Start (tap and hold are one moment); then in play only the presses
    # that end somewhere of their own. Before this task: 21 times.
    assert learned == [0, 50, 100, 100, 100, 100]


def test_an_older_finding_without_waits_reads_back(monkeypatch: pytest.MonkeyPatch) -> None:
    start = reach_play(game(START))
    finding = start.to_finding()
    details = finding.evidence[0].details
    assert "waited" not in details
    assert "rested" not in details["presses"][0]
    assert PlayStart.from_finding(finding) == start
    assert (start.waited, start.presses[0].rested) == (0, 0)


def test_progress_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    adapter = game(START, boot=100)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        reach_play(adapter)
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == (
        "Reaching play: no button does anything at frame 0; playing 120 frames of nothing"
    )
    assert lines[1] == (
        "Reaching play: at frame 120, after 120 frames of nothing, these buttons do "
        "something: Start; these steer: none"
    )
    assert (
        "Reaching play: tried Start (tapped): after 0 more frames of nothing, these do "
        "something: Jump, Left, Right; these steer: Jump, Left, Right"
    ) in lines
    assert (
        "Reaching play: pressed Start (tapped), then 30 frames of nothing; now at frame 170 "
        "these steer: Jump, Left, Right"
    ) in lines


@pytest.mark.parametrize("bad", [{"wait": 0}, {"wait": True}, {"patience": -1}, {"patience": 1.5}])
def test_bad_waits_refused(bad: dict[str, object]) -> None:
    adapter = game(START)
    with pytest.raises(InvalidValueError):
        reach_play(adapter, **bad)  # type: ignore[arg-type]
    assert adapter.frame == 0


def test_what_changes_on_its_own_doesnt_make_moments_look_different(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = game(START)
    adapter.unsteady = random.Random(3)
    learned = count_learning(monkeypatch)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START]
    assert learned == [0, 50, 100, 100, 100, 100]  # as without the unsteady byte


def test_patience_is_the_most_frames_waited(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = game(START, dead=True)
    learned = count_learning(monkeypatch)
    reach_play(adapter, wait=100, patience=400)
    # 400 frames of waiting is still within it. Updated on purpose by T-724 (AC 6, the
    # planner's accepted exception): looking further judges a press and its 300 frames of
    # nothing (frame 320) and 300 frames of nothing (frame 300). Was: [0, 100, 200, 300, 400].
    # Updated on purpose by T-748a (AC 7, plan change 1; see the test above). Was (T-724):
    # [0, 100, 200, 300, 400, 320, 300]. The patience still bounds every wait: one wait of
    # 300 frames from the start and one through the moment where nothing steers.
    assert learned == [0, 100, 200, 300, 400, 300, 600]


class WithCartridge(Opening):
    """The opening game with a read-only region beside its RAM."""

    def __init__(self) -> None:
        super().__init__((START,))
        self.reads: list[str] = []

    def _do_connect(self) -> Capabilities:
        regions = (MemoryRegion("RAM", 8, True), MemoryRegion("ROM", 4, False))
        return Capabilities(frozenset(Capability), regions, BUTTONS)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append(region)
        return bytes(4) if region == "ROM" else super()._do_read_memory(region, address, length)


def test_a_moment_is_told_by_the_memory_the_game_can_change() -> None:
    adapter = WithCartridge()
    adapter.connect()
    none: frozenset[tuple[str, int]] = frozenset()
    first = starting._moment(adapter, none)
    assert adapter.reads == ["RAM"]  # what can't change isn't read
    assert starting._moment(adapter, none) == first
    adapter.ram[7] = 9
    assert starting._moment(adapter, none) != first
    assert starting._moment(adapter, frozenset({("RAM", 7)})) == first  # set aside
    assert starting._moment(adapter, frozenset({("ROM", 7), ("RAM", 6)})) != first
    adapter.ram[7] = 0
    adapter.ram[POS] = 1
    assert starting._moment(adapter, frozenset({("RAM", 7)})) != first


# --- T-628a: opening screens in a row that the same button answers --------------------------


@pytest.mark.parametrize("count", [2, 3, 4])
def test_screens_in_a_row_left_by_the_same_button_are_all_passed(count: int) -> None:
    # On each of them only Start does anything, and nothing steers: by which buttons answer,
    # the second looks like the first. It is another moment all the same.
    adapter = game(*[START] * count)
    start = reach_play(adapter)
    assert [(p.button, p.press) for p in start.presses] == [(START, Press.TAP)] * count
    assert [p.responsive_after for p in start.presses[:-1]] == [()] * (count - 1)
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[SCREEN] == count
    assert adapter.states == {}
    assert adapter.history.clean
    reached = bytes(adapter.ram), adapter.frame
    assert replayed(adapter, start) == reached  # the recorded way in leads there again
    assert PlayStart.from_finding(start.to_finding()) == start


def test_the_press_that_leaves_a_screen_is_followed_not_one_that_changes_a_choice() -> None:
    # Every opening screen is a menu: Left, Right and Select change a choice (and can again,
    # for ever), Start leaves. The same four buttons answer on each, and none steers. Start
    # changes the most, so it is the one followed.
    adapter = game(START, START, START, menu=True, every_menu=True)
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START, START, START]
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[SCREEN] == 3
    assert adapter.ram[CHOICE] == 0  # no choice was changed on the way


def test_more_screens_than_presses_allowed_and_the_game_is_put_back() -> None:
    adapter = game(*[START] * 7)
    # Updated on purpose by T-748a (AC 7, plan change 3): the first search's six presses are
    # checked without looking further (extra=0), as this test meant; was reach_play(adapter).
    # Looking further now goes on from the sixth press into play (below).
    start = reach_play(adapter, extra=0)  # six presses at most
    assert start.presses == ()
    assert start.responsive == ()
    assert adapter.ram[SCREEN] == 0
    assert start.reached == Frame(0)
    assert adapter.states == {}
    assert start.describe().startswith("not found:")
    further = reach_play(adapter, steps=8)
    assert [p.button for p in further.presses] == [START] * 7
    assert adapter.ram[SCREEN] == 7
    # T-748a: with six presses at most, looking further presses Start from the sixth screen.
    adapter.power_on()
    looked = reach_play(adapter)
    assert looked.shows_play
    assert [(p.button, p.rested) for p in looked.presses] == [(START, 0)] * 6 + [(START, 270)]
    assert (looked.reached, adapter.ram[SCREEN]) == (Frame(620), 7)
    assert adapter.states == {}


def test_in_play_a_press_to_the_same_buttons_is_still_not_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Once buttons steer, a press that leads to another moment with the same buttons answering
    # is ordinary play, not another screen: nothing is pressed, as before.
    adapter = game()
    learned = count_learning(monkeypatch)
    start = reach_play(adapter)
    assert start.presses == ()
    assert adapter.frame == 0
    assert len(learned) <= 7  # the start, and once for each press that ends somewhere new


def test_it_says_when_no_moment_was_found_where_a_button_steers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = game(*[START] * 7)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        reach_play(adapter, steps=2)
    lines = [r.getMessage() for r in caplog.records]
    assert lines[-1] == (
        "Reaching play: no moment was found where a button steers the game, after 2 presses "
        "(Start tapped, Start tapped); back at frame 0, where these buttons do something: Start"
    )
    found = game(START)
    caplog.clear()
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        reach_play(found)
    assert not any("no moment was found" in r.getMessage() for r in caplog.records)


class WithOptions(Opening):
    """From the first screen Select opens an options screen, where four buttons each act once
    and nothing leaves; Start begins play."""

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PREVIOUS]
        opening = ram[SCREEN] == 0 and ram[CHOICE] == 0 and new & (1 << BUTTONS.index(SELECT))
        if not opening and ram[CHOICE] < 128:
            super()._tick()
            return
        ram[NOISE] = (ram[NOISE] * 5 + 3) % 256
        ram[PREVIOUS] = mask
        if opening:
            ram[CHOICE] = 128
            return
        for place, button in enumerate((LEFT, RIGHT, JUMP, SELECT)):
            if new & (1 << BUTTONS.index(button)):
                ram[CHOICE] = 128 | ((ram[CHOICE] + (1 << place)) % 128)


def test_a_press_into_play_is_taken_before_one_to_a_screen_with_more_buttons() -> None:
    # Select leads to a screen where four buttons answer (more than the three that steer in
    # play) and none steers; Start leads to play. Steering is what is looked for.
    adapter = WithOptions((START,))
    adapter.connect()
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START]
    assert start.responsive == ("Jump", "Left", "Right")
    assert adapter.ram[CHOICE] == 0


class Scrambling(Opening):
    """On the first screen (a menu) Select also changes two more bytes, every time, and leaves
    nothing: the biggest change there, and it leads nowhere."""

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        if ram[SCREEN] == 0 and mask & ~ram[PREVIOUS] & (1 << BUTTONS.index(SELECT)):
            ram[POS] = (ram[POS] + 7) % 256
            ram[AIR] = (ram[AIR] + 3) % 256
        super()._tick()


def test_a_screen_other_buttons_answer_is_followed_before_a_bigger_change_on_this_one() -> None:
    # Start leads to a screen that only Select answers: buttons not seen answering before, so
    # somewhere else for sure. On the first screen Select changes more than Start does, but
    # the same buttons answer afterwards.
    adapter = Scrambling((START, SELECT), menu=True)
    adapter.connect()
    start = reach_play(adapter)
    assert [p.button for p in start.presses] == [START, SELECT]
    assert start.presses[0].responsive_after == ()
    assert start.responsive == ("Jump", "Left", "Right")
    assert (adapter.ram[POS], adapter.ram[AIR]) == (0, 0)  # Select never pressed on the menu


def test_one_press_is_said_as_one_press(caplog: pytest.LogCaptureFixture) -> None:
    # Updated on purpose by T-724 (AC 6, the planner's accepted exception): with steps=1 the
    # lab now looks further and reaches play (Start, then Start and 300 frames of nothing,
    # frame 370), so the line about one press is said without looking further (extra=0), as
    # before. Was: reach_play(game(START, START), steps=1), ending at frame 0.
    adapter = game(START, START)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        reach_play(adapter, steps=1, extra=0)
    assert caplog.records[-1].getMessage() == (
        "Reaching play: no moment was found where a button steers the game, after 1 press "
        "(Start tapped); back at frame 0, where these buttons do something: Start"
    )
    looked = game(START, START)
    start = reach_play(looked, steps=1)
    assert [(p.button, p.rested) for p in start.presses] == [(START, 0), (START, 270)]
    assert (start.reached, looked.ram[SCREEN]) == (Frame(370), 2)


# --- T-628e: following a way into play found before -------------------------------------------


def found_way(*screens: Button, boot: int = 0, fade: int = 10) -> tuple[Opening, PlayStart]:
    adapter = game(*screens, boot=boot, fade=fade)
    way = reach_play(adapter)
    assert way.found
    return adapter, way


def as_left(adapter: Opening) -> tuple[bytes, int, frozenset[Button], dict[str, object]]:
    return bytes(adapter.ram), adapter.frame, adapter.held, dict(adapter.states)


@pytest.mark.parametrize(
    ("screens", "boot", "fade"),
    [((START,), 0, 10), ((START, START, SELECT), 0, 10), ((START,), 300, 10), ((START,), 0, 45)],
)
def test_a_way_found_before_is_followed_and_checks_out(
    monkeypatch: pytest.MonkeyPatch, screens: tuple[Button, ...], boot: int, fade: int
) -> None:
    adapter, way = found_way(*screens, boot=boot, fade=fade)
    there = as_left(adapter)  # where the search left the game: in play
    adapter.power_on()
    learned: list[tuple[int, int]] = []

    def counted(adapter: EmulatorAdapter, *, frames: int) -> tuple[ControlEffect, ...]:
        learned.append((adapter.current_frame().number, frames))
        return learn_controls(adapter, frames=frames)

    monkeypatch.setattr(starting, "learn_controls", counted)
    assert retrace_play(adapter, way)
    assert as_left(adapter) == there  # the same moment, nothing held, no save state left
    assert adapter.states == {}
    # The controls learned once, where the way led, with presses as long as the search's.
    assert learned == [(way.reached.number, way.frames)]


def test_a_way_that_leads_somewhere_else_now_is_not_followed() -> None:
    _, way = found_way(START)  # found on a game with one opening screen
    other = game(START, SELECT)  # here another screen comes after it
    other.set_buttons([JUMP])
    before = as_left(other)
    assert not retrace_play(other, way)
    assert as_left(other) == (before[0], before[1], frozenset(), {})  # put back, nothing held


@pytest.mark.parametrize("wrong", ["the frame it ends at", "the buttons that steer there"])
def test_a_way_whose_record_isnt_what_happens_is_not_followed(wrong: str) -> None:
    adapter, way = found_way(START)
    if wrong == "the frame it ends at":
        altered = replace(way, reached=Frame(way.reached.number + 1))
    else:
        last = replace(way.presses[-1], responsive_after=("Jump", "Left"))
        altered = replace(way, presses=(*way.presses[:-1], last))
    adapter.power_on()
    assert not retrace_play(adapter, altered)
    assert as_left(adapter) == (bytes(8), 0, frozenset(), {})
    assert retrace_play(adapter, way)  # the true record still checks out from there


def test_a_way_with_no_presses_is_nothing_to_follow(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = game(START, dead=True)
    way = reach_play(adapter, patience=0)
    assert not way.found
    adapter.power_on()
    learned = count_learning(monkeypatch)
    assert not retrace_play(adapter, way)
    assert as_left(adapter) == (bytes(8), 0, frozenset(), {})
    assert learned == []  # nothing was tried


def test_a_way_is_followed_only_from_the_frame_it_was_found_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, way = found_way(START)
    adapter.power_on()
    adapter.advance_frames(5)
    before = as_left(adapter)
    made = adapter.made
    learned = count_learning(monkeypatch)
    assert not retrace_play(adapter, way)
    assert as_left(adapter) == before
    assert learned == []
    assert adapter.made == made  # not tried at all: not even a save state to come back to


def test_only_a_way_can_be_retraced() -> None:
    adapter, way = found_way(START)
    with pytest.raises(InvalidValueError, match="expected a PlayStart"):
        retrace_play(adapter, way.to_finding())  # type: ignore[arg-type]


def test_a_way_followed_again_keeps_its_evidence_and_adds_the_retrace() -> None:
    _, way = found_way(START, START)
    kept = way.to_finding()
    once = way.again(kept)
    assert (once.subject, once.claim, once.confidence) == (PLAY_START, kept.claim, kept.confidence)
    assert once.evidence[:-1] == kept.evidence
    retrace = once.evidence[-1]
    assert retrace.kind is EvidenceKind.EXPERIMENT
    assert retrace.supports
    assert retrace.trials == 2
    assert retrace.frames == (way.start, way.reached)
    assert dict(retrace.details) == {"retraced": True}
    assert retrace.summary == (
        f"followed again from frame 0 in a later session: it ends at frame "
        f"{way.reached.number} as before, and the same 3 buttons steer the game there "
        "(Jump, Left, Right), each from repeated trials against doing nothing"
    )
    assert PlayStart.from_finding(once) == way  # still read back as the same way
    twice = way.again(once)
    assert twice == once  # an earlier retrace is replaced: the trail doesn't grow each start
    judged = Finding(
        PLAY_START,
        kept.claim,
        kept.confidence,
        kept.evidence,
        (Judgement(Verdict.AGREE, "looks right"),),
    )
    assert way.again(judged).judgements == judged.judgements  # what was said of it stays


def test_a_retrace_is_only_added_to_the_finding_of_that_very_way() -> None:
    _, way = found_way(START)
    _, other = found_way(START, START)
    with pytest.raises(InvalidValueError, match="another way into play"):
        way.again(other.to_finding())
    elsewhere = Finding("somewhere", "changes", Confidence.MEDIUM, way.to_finding().evidence)
    with pytest.raises(InvalidValueError, match="expected the 'how play starts' finding"):
        way.again(elsewhere)
    with pytest.raises(InvalidValueError):
        way.again("a finding")  # type: ignore[arg-type]
    unfound = replace(way, presses=())
    seen = Evidence(EvidenceKind.MEMORY_CHANGE, "nothing answered")
    with pytest.raises(InvalidValueError, match="another way into play"):
        way.again(Finding(PLAY_START, unfound.describe(), Confidence.UNKNOWN, (seen,)))


# --- T-724: the way into play doesn't stop on a menu ------------------------------------------

MODE, CURSOR, OPTION, COUNT, PLACE, PAD = range(6)
TITLE_BUTTONS = (LEFT, RIGHT, SELECT, START)


class Title(EmulatorAdapter):
    """A title menu (written for T-724, no game's facts): holding Right keeps moving a cursor
    up, so Right steers there, and no button lowers it; Select changes an option; Start begins
    a countdown of ``delay`` frames to play (pressed again, the countdown begins again). In
    play Left and Right move a place down and up; with ``mirror`` Left moves it up too. With
    ``upper``, tapping Select in play leads to a mode where every button held keeps moving a
    byte of its own up (four steer, none lowers anything)."""

    def __init__(
        self,
        *,
        delay: int = 200,
        mirror: bool = False,
        in_play: bool = False,
        upper: bool = False,
    ) -> None:
        super().__init__()
        self.delay, self.mirror, self.in_play, self.upper = delay, mirror, in_play, upper
        self.ram = bytearray(8)
        self.frame = 0
        self.advanced = 0  # every frame played, whatever played it
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self._do_power_on()

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), TITLE_BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000724")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1
            self.advanced += 1

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << TITLE_BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask  # the game's copy of the pad: every button changes it
        if ram[MODE] == 0:
            if ram[COUNT]:
                ram[COUNT] -= 1
                if ram[COUNT] == 0:
                    ram[MODE], ram[PLACE] = 1, 128
                    return
            if RIGHT in self.held:
                ram[CURSOR] = (ram[CURSOR] + 1) % 256
            if new & (1 << TITLE_BUTTONS.index(SELECT)):
                ram[OPTION] ^= 1
            if new & (1 << TITLE_BUTTONS.index(START)):
                ram[COUNT] = self.delay
            return
        if ram[MODE] == 2:
            for address, button in zip((6, 7, CURSOR, OPTION), TITLE_BUTTONS, strict=True):
                if button in self.held:
                    ram[address] = (ram[address] + 1) % 256
            return
        if self.upper and new & (1 << TITLE_BUTTONS.index(SELECT)):
            ram[MODE] = 2
            return
        if RIGHT in self.held:
            ram[PLACE] = (ram[PLACE] + 1) % 256
        if LEFT in self.held:
            ram[PLACE] = (ram[PLACE] + (1 if self.mirror else 255)) % 256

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
        handle = StateHandle(f"t{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(8)
        if self.in_play:
            self.ram[MODE], self.ram[PLACE] = 1, 128
        self.frame = 0


def title(**options: Any) -> Title:
    adapter = Title(**options)
    adapter.connect()
    return adapter


def effect(
    button: Button,
    press: Press,
    *changes: tuple[int, int, int],
    repeatable: bool = True,
    set_aside: tuple[tuple[str, int], ...] = (),
) -> ControlEffect:
    """A control effect written out by hand: each change is (address, idle, pressed) in RAM."""
    memory = tuple(ByteChange("RAM", address, idle, pressed) for address, idle, pressed in changes)
    touched = tuple(sorted({("RAM", address) for address, _, _ in changes}))
    return ControlEffect(
        button,
        press,
        Frame(0),
        "s0",
        20,
        2,
        repeatable,
        memory,
        touched,
        0.0,
        0 if changes else None,
        set_aside,
    )


A = Button("A")
B = Button("B")


def test_t1_t724_a_byte_one_held_button_raises_and_another_lowers_counts() -> None:
    effects = (
        effect(RIGHT, Press.TAP, (4, 128, 129)),
        effect(RIGHT, Press.HOLD, (4, 128, 148)),
        effect(LEFT, Press.TAP, (4, 128, 127)),
        effect(LEFT, Press.HOLD, (4, 128, 108)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(effects) == (("RAM", 4, "Right", "Left"),)
    # Two buttons raise it: one entry for each pair, sorted.
    more = (*effects, effect(B, Press.HOLD, (4, 128, 140)))
    assert starting.opposed(more) == (("RAM", 4, "B", "Left"), ("RAM", 4, "Right", "Left"))


def test_t1_t724_a_byte_only_raised_doesnt_count() -> None:
    effects = (
        effect(RIGHT, Press.HOLD, (1, 0, 20)),
        effect(A, Press.HOLD, (1, 0, 3)),
        effect(LEFT, Press.HOLD, (2, 0, 1)),
    )
    assert starting.opposed(effects) == ()


def test_t1_t724_a_byte_the_same_button_raises_and_lowers_doesnt_count() -> None:
    # Tapped it raises the byte, held it lowers it: only held presses count, so it is lowered
    # and nothing raises it.
    effects = (
        effect(SELECT, Press.TAP, (2, 5, 6)),
        effect(SELECT, Press.HOLD, (2, 5, 4)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(effects) == ()


def test_t1_t724_common_and_set_aside_bytes_dont_count() -> None:
    # Byte 5 every button changes (a copy of the pad); byte 7 changed on its own.
    effects = (
        effect(RIGHT, Press.HOLD, (5, 0, 2), (7, 9, 10), set_aside=(("RAM", 7),)),
        effect(LEFT, Press.HOLD, (5, 3, 1), (7, 9, 8), set_aside=(("RAM", 7),)),
        effect(A, Press.HOLD, (5, 0, 4), set_aside=(("RAM", 7),)),
    )
    assert starting.opposed(effects) == ()
    # The same moves without the pad copy and with nothing set aside do count.
    plain = (
        effect(RIGHT, Press.HOLD, (7, 9, 10)),
        effect(LEFT, Press.HOLD, (7, 9, 8)),
        effect(A, Press.HOLD, (6, 0, 4)),
    )
    assert starting.opposed(plain) == (("RAM", 7, "Right", "Left"),)


def test_t1_t724_a_byte_that_wraps_is_read_the_right_way() -> None:
    # Held Left takes the byte from 0 to 216: 40 down, not 216 up; held Right from 250 to 14
    # is 20 up. (Amendment of 6 December: signed steps modulo 256.)
    effects = (
        effect(LEFT, Press.TAP, (4, 0, 254)),
        effect(LEFT, Press.HOLD, (4, 0, 216)),
        effect(RIGHT, Press.TAP, (4, 0, 2)),
        effect(RIGHT, Press.HOLD, (4, 0, 40)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(effects) == (("RAM", 4, "Right", "Left"),)
    over = (
        effect(RIGHT, Press.HOLD, (3, 250, 14)),
        effect(LEFT, Press.HOLD, (3, 250, 230)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(over) == (("RAM", 3, "Right", "Left"),)
    # Read without the modulo, 0 to 216 would be "up" and nothing would lower the byte.
    assert starting._step(0, 216) == -40
    assert starting._step(250, 14) == 20
    assert starting._step(5, 5) == 0
    assert starting._step(0, 128) == -128


def test_t1_t724_a_menu_choice_moved_once_per_press_doesnt_count() -> None:
    # Left lowers a choice and Right raises it, once per press: held, each does no more to it
    # than tapped, so neither steers it.
    effects = (
        effect(LEFT, Press.TAP, (2, 3, 2)),
        effect(LEFT, Press.HOLD, (2, 3, 2)),
        effect(RIGHT, Press.TAP, (2, 3, 4)),
        effect(RIGHT, Press.HOLD, (2, 3, 4)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(effects) == ()
    # Only one of the two steers it (Right keeps moving it while held): still not counted.
    one = (
        effect(LEFT, Press.TAP, (2, 3, 2)),
        effect(LEFT, Press.HOLD, (2, 3, 2)),
        effect(RIGHT, Press.TAP, (2, 3, 4)),
        effect(RIGHT, Press.HOLD, (2, 3, 23)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(one) == ()
    # A tap that leaves the byte as doing nothing does, and a hold that moves it, steers it.
    both = (
        effect(LEFT, Press.TAP),
        effect(LEFT, Press.HOLD, (2, 3, 1)),
        effect(RIGHT, Press.TAP),
        effect(RIGHT, Press.HOLD, (2, 3, 5)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(both) == (("RAM", 2, "Right", "Left"),)


def test_t1_t724_a_hold_that_didnt_repeat_doesnt_count() -> None:
    effects = (
        effect(RIGHT, Press.HOLD, (4, 128, 148), repeatable=False),
        effect(LEFT, Press.HOLD, (4, 128, 108)),
        effect(A, Press.HOLD, (6, 0, 1)),
    )
    assert starting.opposed(effects) == ()
    with pytest.raises(InvalidValueError):
        starting.opposed(["a held button"])  # type: ignore[list-item]


TITLE_CLAIM = (
    "Start tapped: afterwards 2 buttons steer the game (Left, Right), where 1 did before; "
    "there a held button raises a value another lowers (Right up, Left down)"
)


def test_t2_t724_past_a_title_menu_into_play(caplog: pytest.LogCaptureFixture) -> None:
    adapter = title()
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        start = reach_play(adapter)
    # Start tapped, then 30 frames of nothing and 270 more: play began 200 frames after the tap.
    assert [(p.button, p.press, p.rested, p.responsive_after) for p in start.presses] == [
        (START, Press.TAP, 270, ("Left", "Right"))
    ]
    assert (start.waited, start.responsive_before) == (0, ("Right",))
    assert start.opposed == (("RAM", 4, "Right", "Left"),)
    assert start.shows_play
    assert start.reached == Frame(320) == adapter.current_frame()
    assert adapter.ram[MODE] == 1
    assert adapter.states == {}
    assert adapter.history.clean
    finding = start.to_finding()
    assert finding.claim == TITLE_CLAIM
    assert finding.confidence is Confidence.CONFIRMED
    assert [list(place) for place in finding.evidence[0].details["opposed"]] == [
        ["RAM", 4, "Right", "Left"]
    ]
    assert PlayStart.from_finding(finding) == start
    there = bytes(adapter.ram), adapter.frame
    adapter.power_on()
    for held in start.steps():
        adapter.set_buttons(held)
        adapter.advance_frames(1)
    assert (bytes(adapter.ram), adapter.frame) == there  # the way recorded leads there
    lines = [r.getMessage() for r in caplog.records]
    assert (
        "Reaching play: no moment so far shows play (a held button that raises a value another "
        "lowers); looking further from 1 moment, with 300 frames of nothing after each press, "
        "for up to 30000 frames"
    ) in lines
    assert lines[-1] == (
        "Reaching play: looked further from frame 0: pressed Start (tapped), then 300 frames of "
        "nothing; at frame 320 these steer: Left, Right; it shows play: RAM 0x0004 (Right up, "
        "Left down)"
    )
    assert (
        "Reaching play: looked further from frame 0: pressed Right (held), then 300 frames of "
        "nothing; at frame 320 these steer: Right; no held button raises a value another lowers "
        "there"
    ) in lines


def test_t2_t724_without_looking_further_it_ends_on_the_menu() -> None:
    # main's rule: no press makes more buttons steer, so the search ends where it began.
    adapter = title()
    start = reach_play(adapter, extra=0)
    assert (start.presses, start.waited, start.reached) == ((), 0, Frame(0))
    assert start.responsive == ("Right",)
    assert start.opposed == ()
    assert adapter.ram[MODE] == 0
    finding = start.to_finding()
    assert finding.claim == (
        "no press made more buttons steer; 1 already steer the game (Right); not sure: no "
        "moment was found where one held button raises a value another lowers; the lab "
        "stopped at the moment where most buttons steer"
    )
    assert finding.confidence is Confidence.UNKNOWN


def test_t2_t724_a_moment_that_shows_play_is_put_before_one_where_more_buttons_steer() -> None:
    # Start leads to play at once: three steer (Left and Right move the place down and up;
    # Select held leads on to a mode that moves a byte). Select there leads to a mode where all
    # four steer and none lowers anything. The search presses both (more steer after Select),
    # and ends where play shows, not where most buttons steer.
    adapter = title(delay=10, upper=True)
    start = reach_play(adapter)
    assert [(p.button, p.press, p.rested) for p in start.presses] == [(START, Press.TAP, 0)]
    assert start.responsive == ("Left", "Right", "Select")
    assert start.opposed == (("RAM", 4, "Right", "Left"),)
    assert start.reached == Frame(50)
    assert adapter.ram[MODE] == 1
    assert adapter.states == {}


def played_further(
    monkeypatch: pytest.MonkeyPatch, adapter: Title, **options: Any
) -> tuple[PlayStart, int]:
    """The way in, and the frames played outside the trials that judge moments."""
    inside: list[int] = []

    def counted(adapter: EmulatorAdapter, *, frames: int) -> tuple[ControlEffect, ...]:
        assert isinstance(adapter, Title)
        before = adapter.advanced
        effects = learn_controls(adapter, frames=frames)
        inside.append(adapter.advanced - before)
        return effects

    monkeypatch.setattr(starting, "learn_controls", counted)
    start = reach_play(adapter, **options)
    return start, adapter.advanced - sum(inside)


NOT_SURE = (
    "; not sure: no moment was found where one held button raises a value another lowers; the "
    "lab stopped at the moment where most buttons steer"
)


@pytest.mark.parametrize(
    ("extra", "further"),
    [
        # Updated on purpose by T-748a (AC 7, plan change 1): a press is first played for
        # 20 + 30 frames (after 50 frames of nothing from the moment) and followed for the
        # other 70 only when it leads somewhere new; each new moment reached where a button
        # steers is looked from in its turn. Was (T-724): (700, 600), five presses of 120;
        # (1000, 960), every press; (30_000, 1260), eight presses and three waits.
        (600, 560),  # Start isn't followed yet
        (700, 680),  # Start followed
        (1000, 930),
        (30_000, 29_990),  # until the next step would pass 30,000
    ],
)
def test_t3_t724_a_game_that_never_shows_play_stops_after_extra_frames(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, extra: int, further: int
) -> None:
    # In "play" Left and Right both move the place up: two buttons steer, none lowers anything.
    options = {"frames": 20, "long_settle": 100, "patience": 300}
    _, plain = played_further(monkeypatch, title(delay=80, mirror=True), extra=0, **options)
    adapter = title(delay=80, mirror=True)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        start, played = played_further(monkeypatch, adapter, extra=extra, **options)
    # Outside the trials, the search before looking further played the same frames both times.
    assert played - plain == further
    assert further <= extra
    assert start.opposed == ()
    finding = start.to_finding()
    assert finding.claim.endswith(NOT_SURE)
    assert finding.confidence in (Confidence.MEDIUM, Confidence.UNKNOWN)
    assert adapter.states == {}
    if extra == 600:  # Start was never followed: the start is where most buttons steer
        assert (start.presses, start.reached, start.responsive) == ((), Frame(0), ("Right",))
        assert finding.confidence is Confidence.UNKNOWN
        back = 0
    else:  # after Start, 100 frames of nothing: two buttons steer there
        assert [(p.button, p.press, p.rested) for p in start.presses] == [(START, Press.TAP, 70)]
        assert start.responsive == ("Left", "Right")
        assert start.reached == Frame(120) == adapter.current_frame()
        assert finding.claim == (
            "Start tapped: afterwards 2 buttons steer the game (Left, Right), where 1 did before"
            + NOT_SURE
        )
        assert finding.confidence is Confidence.MEDIUM
        back = 120
    steering = "Right" if extra == 600 else "Left, Right"
    assert caplog.records[-1].getMessage() == (
        f"Reaching play: no moment was found where a held button raises a value another "
        f"lowers, after {further} frames of looking further; back at frame {back}, where these "
        f"steer: {steering}"
    )


def counted_frames(adapter: EmulatorAdapter) -> list[int]:
    """Counts every frame the adapter plays from now on (a list of one number)."""
    played = [0]
    advance = adapter._do_advance_frames

    def counted(count: int) -> None:
        played[0] += count
        advance(count)

    adapter._do_advance_frames = counted  # type: ignore[method-assign]
    return played


# Updated on purpose by T-736 (Part F, the planner's word of 7 December): the moment the way in
# ends at shows T-724's sign, so its byte is replayed frame by frame under each of its two buttons
# for 20 frames (``starting.moving``): 40 frames more are played, and nothing else changes (the
# same presses, waits, frame reached and sign, measured against main at a87f2a2). The frames
# measured before are kept below; each test adds these.
PART_F_REPLAYS = 2 * 20


@pytest.mark.parametrize(
    ("which", "played", "steering"),
    [
        # Measured on main at cee818c, before T-724 changed anything; T-736 Part F plays
        # PART_F_REPLAYS more (2290 and 2790).
        ("title in play", 2250, ("Left", "Right")),
        ("opening in play", 2750, ("Jump", "Left", "Right")),
    ],
)
def test_t4_t724_already_in_play_nothing_more_is_played(
    monkeypatch: pytest.MonkeyPatch, which: str, played: int, steering: tuple[str, ...]
) -> None:
    adapter: Title | Opening = title(in_play=True) if which == "title in play" else game()
    frames = counted_frames(adapter)
    learned = count_learning(monkeypatch)
    start = reach_play(adapter)
    assert frames == [played + PART_F_REPLAYS]  # T-736 Part F: was [played]
    assert learned == [0, 50, 50, 50, 50]  # as on main
    assert (start.presses, start.reached, start.responsive) == ((), Frame(0), steering)
    assert start.opposed == (("RAM", 4 if which == "title in play" else POS, "Right", "Left"),)
    assert start.to_finding().claim.endswith(
        "; there a held button raises a value another lowers (Right up, Left down)"
    )


def kept_finding(way: PlayStart, *, before_t724: bool = False) -> Finding:
    """The way's finding, as this task writes it or as one written before it (no sign)."""
    finding = way.to_finding()
    if not before_t724:
        return finding
    (evidence,) = finding.evidence
    details = {k: v for k, v in evidence.details.items() if k != "opposed"}
    return replace(finding, evidence=(replace(evidence, details=details),))


def test_t5_t724_a_kept_way_that_still_shows_play_is_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    way = reach_play(title())
    kept = PlayStart.from_finding(kept_finding(way))
    assert kept == way
    assert kept is not None
    assert kept.opposed == (("RAM", 4, "Right", "Left"),)
    adapter = title()
    learned = count_learning(monkeypatch)
    assert retrace_play(adapter, kept)
    assert adapter.current_frame() == Frame(320)
    assert adapter.ram[MODE] == 1
    assert learned == [320]  # the controls learned once, where the way led
    assert adapter.states == {}
    # One written before T-724 holds no sign: followed all the same, since it shows play.
    older = PlayStart.from_finding(kept_finding(way, before_t724=True))
    assert older is not None
    assert older.opposed == ()
    again = title()
    assert retrace_play(again, older)
    assert again.current_frame() == Frame(320)


def test_t5_t724_a_kept_way_that_no_longer_shows_play_is_not_followed() -> None:
    way = reach_play(title())
    # Here, in play, Left moves the place up too: the same buttons steer, none lowers it.
    adapter = title(mirror=True)
    assert not retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame, adapter.held, adapter.states) == (
        bytes(8),
        0,
        frozenset(),
        {},
    )


def test_t5_t724_a_way_kept_before_t724_that_ends_on_the_menu_is_not_followed() -> None:
    # As the user's second game's notebook holds: a way found by main's rule, ending on the
    # title screen (here: Select tapped, then 30 frames of nothing).
    adapter = title()
    adapter.set_buttons([SELECT])
    adapter.advance_frames(1)
    adapter.set_buttons([])
    adapter.advance_frames(49)
    effects = learn_controls(adapter, frames=20)
    menu = PlayStart(
        Frame(0),
        ("Right",),
        (StartPress(SELECT, Press.TAP, starting._responsive(effects)),),
        Frame(50),
        20,
        30,
    )
    assert menu.responsive == ("Right",)
    kept = PlayStart.from_finding(kept_finding(menu, before_t724=True))
    assert kept == menu
    adapter.power_on()
    assert not retrace_play(adapter, kept)
    assert (adapter.frame, adapter.ram[MODE], adapter.states) == (0, 0, {})


# T-724 T6 (AC 6): measured on main at cee818c, before T-724 changed anything: the presses
# (button, press, rested), the frames waited, the frame reached and every frame played.
# Updated on purpose by T-736 (Part F): every frame played is PART_F_REPLAYS more than below
# (4730, 4730, 3770, 3830, 4870, 5510, 5190, 5150 and 9870); the rest is unchanged.
MAIN_WAYS = {
    "practice game, seed 13": (
        (("Start", "tapped", 0), ("Right", "held", 0)),
        0,
        100,
        4690,
    ),
    "practice game, seed 99": (
        (("Start", "tapped", 0), ("Right", "held", 0)),
        0,
        100,
        4690,
    ),
    "scripted side-scroller": ((("Start", "tapped", 0), ("Right", "held", 0)), 0, 100, 3730),
    "opening: Start": ((("Start", "tapped", 0),), 0, 50, 3790),
    "opening: Start, Select": ((("Start", "tapped", 0), ("Select", "tapped", 0)), 0, 100, 4830),
    "opening: Start, boot 300": ((("Start", "tapped", 0),), 360, 410, 5470),
    "opening: Start, fade 200": ((("Start", "tapped", 240),), 0, 290, 5150),
    "opening: Start, a menu": ((("Start", "tapped", 0),), 0, 50, 5110),
    "opening: three menus": ((("Start", "tapped", 0),) * 3, 0, 150, 9830),
}


def main_way_game(which: str) -> EmulatorAdapter:
    if which.startswith("practice game"):
        practice = PracticeAdapter(int(which.rsplit(" ", 1)[1]))
        practice.connect()
        practice.power_on()
        return practice
    if which == "scripted side-scroller":
        scroller = Scroller()
        scroller.connect()
        scroller.power_on()
        return scroller
    return {
        "opening: Start": lambda: game(START),
        "opening: Start, Select": lambda: game(START, SELECT),
        "opening: Start, boot 300": lambda: game(START, boot=300),
        "opening: Start, fade 200": lambda: game(START, fade=200),
        "opening: Start, a menu": lambda: game(START, menu=True),
        "opening: three menus": lambda: game(START, START, START, menu=True, every_menu=True),
    }[which]()


@pytest.mark.parametrize("which", list(MAIN_WAYS))
def test_t6_t724_the_way_in_is_as_on_main(which: str) -> None:
    presses, waited, reached, played = MAIN_WAYS[which]
    adapter = main_way_game(which)
    frames = counted_frames(adapter)
    start = reach_play(adapter)
    assert tuple((p.button.name, p.press.value, p.rested) for p in start.presses) == presses
    assert (start.waited, start.reached.number) == (waited, reached)
    assert frames == [played + PART_F_REPLAYS]  # T-736 Part F: was [played]
    assert start.shows_play  # and now it says so
    assert start.to_finding().confidence is Confidence.CONFIRMED


@pytest.mark.parametrize(
    "bad",
    [
        {"extra": -1},
        {"extra": True},
        {"extra": 1.5},
        {"long_settle": 0},
        {"long_settle": False},
        {"long_settle": 30},  # no longer than the settle
        {"long_settle": 100, "settle": 100},
        {"long_settle": "300"},
    ],
)
def test_t7_t724_bad_extra_and_long_settle_refused(bad: dict[str, object]) -> None:
    adapter = title()
    with pytest.raises(InvalidValueError):
        reach_play(adapter, **bad)  # type: ignore[arg-type]
    assert (adapter.frame, adapter.states) == (0, {})


class StepTwoSaidError(Exception):
    """The test has seen what it came for: step 2 was said."""


def test_t5_t724_the_demonstration_searches_again_past_a_kept_menu_way(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The user's second game's case: the notebook kept a way (found before T-724) that ends
    # on the title screen. It is not followed; the search is made, and it reaches play.
    caplog.set_level("INFO", logger="ai_goblin_gamer")
    adapter = title()
    menu = PlayStart(
        Frame(0), ("Right",), (StartPress(SELECT, Press.TAP, ("Right",)),), Frame(50), 20, 30
    )
    known = Notebook(adapter.game_id())
    known.record(kept_finding(menu, before_t724=True))
    searched: list[int] = []

    def noted(adapter: EmulatorAdapter) -> PlayStart:
        searched.append(adapter.current_frame().number)
        return reach_play(adapter)

    monkeypatch.setattr(demonstration, "reach_play", noted)
    said: list[str] = []
    books: list[Notebook] = []

    def look(book: Notebook) -> None:
        books.append(book)
        if len(said) == 2:
            raise StepTwoSaidError

    with pytest.raises(StepTwoSaidError):
        demonstrate(adapter, known=known, say=said.append, look=look)
    assert searched == [0]  # searched for, from power-on
    assert (
        "Reaching play: the way into play kept from before no longer leads there; searching again"
    ) in caplog.text
    assert "kept from before" not in said[1]
    assert "pressed 1 button(s) to reach play (frame 320)" in said[1]
    start = books[-1].get(PLAY_START)
    assert start is not None
    assert start.claim == TITLE_CLAIM
    assert start.confidence is Confidence.CONFIRMED
    assert books[-1].started_empty  # nothing kept was used
