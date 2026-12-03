"""Finding how play starts (T-512a), on a scripted game with opening screens."""

from __future__ import annotations

import random
from dataclasses import replace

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
from ai_goblin_gamer.understanding import (
    Confidence,
    ControlEffect,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Press,
    Verdict,
    learn_controls,
    starting,
)
from ai_goblin_gamer.understanding.starting import (
    PLAY_START,
    PlayStart,
    reach_play,
    retrace_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000512a")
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
    # respond than before, so the game is put back where it started.
    adapter = game(START, SELECT)
    start = reach_play(adapter, steps=1)
    assert start.presses == ()
    assert adapter.ram[SCREEN] == 0
    assert start.reached == Frame(0)
    assert adapter.states == {}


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
    assert len(learned) == 5  # at once, then after 100, 200, 300 and 400 frames: 500 is too long
    assert learned == [7, 107, 207, 307, 407]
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
    assert learned == [0, 100, 200, 300, 400]  # 400 frames of waiting is still within it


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
    start = reach_play(adapter)  # six presses at most
    assert start.presses == ()
    assert start.responsive == ()
    assert adapter.ram[SCREEN] == 0
    assert start.reached == Frame(0)
    assert adapter.states == {}
    assert start.describe().startswith("not found:")
    further = reach_play(adapter, steps=8)
    assert [p.button for p in further.presses] == [START] * 7
    assert adapter.ram[SCREEN] == 7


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
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        reach_play(game(START, START), steps=1)
    assert caplog.records[-1].getMessage() == (
        "Reaching play: no moment was found where a button steers the game, after 1 press "
        "(Start tapped); back at frame 0, where these buttons do something: Start"
    )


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
