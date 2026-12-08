"""T-748a: the further search looks from every new moment it reaches, not only from the moments
the first search reached.

Every game here is scripted in the test; nothing in it is any real game's. ``Setup`` opens
with a stretch where every held button raises a byte of its own (the game setting itself up:
every button steers, none lowers anything, so the first search ends where it began), then
``screens`` screens each left by a newly pressed Start, each followed by ``gap`` frames that
take no input (a button newly pressed then starts them again), then play, where Right raises
a place and Left lowers it. With ``period`` (T-748a plan change 2), play moves the place by
one only every eighth frame a direction is held, except in a window of ``window`` frames
starting ``opens`` frames into each ``period`` frames of play, where a held direction moves it
every frame (as a character may move only at some moments). The practice game is reached
through its adapter only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from way_replay import spy_on_ways

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import ControlEffect, Press, learn_controls, starting
from ai_goblin_gamer.understanding.starting import (
    EXTRA_FRAMES,
    PlayStart,
    StartPress,
    reach_play,
    retrace_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000748a")


@pytest.fixture(autouse=True)
def _every_way_replays(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """T-748a plan change 3: every moment the further search judges is reached by its way."""
    seen = spy_on_ways(monkeypatch)
    yield
    assert seen.wrong == []


BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Start", "A"))
LEFT, RIGHT, START, A = BUTTONS
# The bytes: what part of the game it is in (0 setting up, 1 to ``screens`` a screen, then
# play), the frames left setting up, the frames left of a gap (two bytes), the pad as last
# read, the place, and one byte for each button while setting up.
PHASE, BOOT, GAP_LOW, GAP_HIGH, PAD, PLACE, SETUP = range(7)
CYCLE_LOW = SETUP + len(BUTTONS)  # frames into the period of play (two bytes)
SIZE = CYCLE_LOW + 2
SEEDS = (1, 2, 3, 4, 5, 6, 7, 13, 99)


class Setup(EmulatorAdapter):
    """See the module's notes. ``advanced`` counts every frame played, whatever played it."""

    def __init__(
        self,
        *,
        screens: int = 2,
        boot: int = 250,
        gap: int = 400,
        period: int = 0,
        opens: int = 0,
        window: int = 0,
    ) -> None:
        super().__init__()
        self.screens, self.boot, self.gap = screens, boot, gap
        self.period, self.opens, self.window = period, opens, window
        self.ram = bytearray(SIZE)
        self.frame = 0
        self.advanced = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self._do_power_on()

    @property
    def in_play(self) -> bool:
        return self.ram[PHASE] > self.screens

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), BUTTONS)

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
            self.advanced += 1

    def _set_gap(self, value: int) -> None:
        self.ram[GAP_LOW], self.ram[GAP_HIGH] = value % 256, value // 256

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask  # the game's copy of the pad: every button changes it
        if ram[PHASE] == 0:
            for i, button in enumerate(BUTTONS):
                if button in self.held:
                    ram[SETUP + i] = (ram[SETUP + i] + 1) % 256
            ram[BOOT] -= 1
            if ram[BOOT] == 0:
                ram[PHASE] = 1
                ram[SETUP:CYCLE_LOW] = bytes(len(BUTTONS))
            return
        if ram[PHASE] <= self.screens:
            left = ram[GAP_LOW] + 256 * ram[GAP_HIGH]
            if left:
                self._set_gap(self.gap if new else left - 1)
                return
            if new & (1 << BUTTONS.index(START)):
                ram[PHASE] += 1
                if ram[PHASE] <= self.screens:
                    self._set_gap(self.gap)
            return
        moving = self.held
        if self.period:
            cycle = ram[CYCLE_LOW] + 256 * ram[CYCLE_LOW + 1]
            if not self.opens <= cycle < self.opens + self.window and cycle % 8:
                moving = frozenset()
            cycle = (cycle + 1) % self.period
            ram[CYCLE_LOW], ram[CYCLE_LOW + 1] = cycle % 256, cycle // 256
        if RIGHT in moving:
            ram[PLACE] = (ram[PLACE] + 1) % 256
        if LEFT in moving:
            ram[PLACE] = (ram[PLACE] - 1) % 256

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
        handle = StateHandle(f"u{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(SIZE)
        self.ram[BOOT] = self.boot
        self.ram[PLACE] = 128
        self.frame = 0


def setup(**options: Any) -> Setup:
    adapter = Setup(**options)
    adapter.connect()
    return adapter


# --- the reference: the further search as on main before T-748a --------------------------------


class MainFurther:
    """``_Further`` as on ``main`` at a85dd1d, before T-748a, word for word but for the names
    it takes from ``starting``, line breaks and this docstring."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        sources: list[tuple[starting._Reached, tuple[ControlEffect, ...]]],
        best: starting._Reached,
        bounds: starting._Bounds,
    ) -> None:
        self.adapter, self.sources, self.best, self.bounds = adapter, sources, best, bounds
        first = sources[0][1]
        self.aside = frozenset(first[0].set_aside) if first else frozenset()
        self.known: set[str] = set()
        self.made: list[StateHandle] = []
        self.played = 0

    def run(self) -> None:
        adapter, bounds = self.adapter, self.bounds
        froms: list[int] = []  # the frame of each source
        for moment, _ in self.sources:
            adapter.load_state(moment.state)
            self.known.add(starting._moment(adapter, self.aside))
            froms.append(adapter.current_frame().number)
        starting.LOG.info(
            "Reaching play: no moment so far shows play (a held button that raises a value "
            "another lowers); looking further from %d moment%s, with %d frames of nothing after "
            "each press, for up to %d frames",
            len(self.sources),
            "" if len(self.sources) == 1 else "s",
            bounds.long_settle,
            bounds.extra,
        )
        for (source, effects), at_source in zip(self.sources, froms, strict=True):
            if self._from(source, effects, at_source):
                return

    def _from(
        self, source: starting._Reached, effects: tuple[ControlEffect, ...], at_source: int
    ) -> bool:
        """Look from one moment: True when a moment shows play or the frames are spent."""
        adapter, bounds = self.adapter, self.bounds
        for effect in effects:
            if not (effect.repeatable and effect.did_something):
                continue
            if self.played + bounds.frames + bounds.long_settle > bounds.extra:
                return True
            adapter.load_state(source.state)
            starting._play(adapter, starting._steps(effect, bounds.frames, bounds.long_settle))
            self.played += bounds.frames + bounds.long_settle
            if self._judge(source, at_source, effect, 0):
                return True
        adapter.load_state(source.state)
        rest = 0
        while rest + bounds.long_settle <= bounds.patience:
            if self.played + bounds.long_settle > bounds.extra:
                return True
            starting._play(adapter, [[] for _ in range(bounds.long_settle)])
            self.played += bounds.long_settle
            rest += bounds.long_settle
            if self._judge(source, at_source, None, rest):
                return True
        return False

    def _judge(
        self, source: starting._Reached, at_source: int, effect: ControlEffect | None, rest: int
    ) -> bool:
        """Judge the moment the game is at, reached from ``source`` (at frame ``at_source``)
        by a press (``effect``) and its wait, or by ``rest`` frames of nothing: does it show
        play? A moment already seen is not judged again."""
        adapter, bounds = self.adapter, self.bounds
        here = starting._moment(adapter, self.aside)
        if here in self.known:
            return False
        self.known.add(here)
        at = adapter.current_frame().number
        effects = learn_controls(adapter, frames=bounds.frames)
        adapter.set_buttons([])  # the trials end with the last button held
        after, signs = (
            starting._responsive(effects),
            starting.moving(adapter, starting.opposed(effects), bounds.frames),
        )
        if effect is not None:
            rested = bounds.long_settle - bounds.settle
            press = StartPress(effect.button, effect.press, after, rested)
            way = (source.waited, source.before, (*source.presses, press))
            how = (
                f"pressed {effect.button.name} ({effect.press.value}), then "
                f"{bounds.long_settle} frames of nothing"
            )
        elif source.presses:
            last = source.presses[-1]
            longer = replace(last, responsive_after=after, rested=last.rested + rest)
            way = (source.waited, source.before, (*source.presses[:-1], longer))
            how = f"{rest} frames of nothing"
        else:
            way = (source.waited + rest, after, ())
            how = f"{rest} frames of nothing"
        starting.LOG.info(
            "Reaching play: looked further from frame %d: %s; at frame %d these steer: %s; %s",
            at_source,
            how,
            at,
            ", ".join(after) or "none",
            f"it shows play: {starting._said(signs)}"
            if signs
            else "no held button raises a value another lowers there",
        )
        candidate = starting._Reached(*way, signs, source.state)
        if candidate.rank > self.best.rank:
            self.best = replace(candidate, state=adapter.save_state())
            self.made.append(self.best.state)
        return bool(signs)


def as_on_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """The further search as on ``main`` before T-748a (``MainFurther``)."""
    monkeypatch.setattr(starting, "_Further", MainFurther)


def further_runs(monkeypatch: pytest.MonkeyPatch) -> list[starting._Further]:
    """Each further search from now on, once it has run."""
    runs: list[starting._Further] = []
    run = starting._Further.run

    def counted(self: starting._Further) -> None:
        try:
            run(self)
        finally:
            runs.append(self)

    monkeypatch.setattr(starting._Further, "run", counted)
    return runs


def further_played(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The frames each further search from now on played to reach the moments it judged."""
    played: list[int] = []
    run = starting._Further.run

    def counted(self: starting._Further) -> None:
        try:
            run(self)
        finally:
            played.append(self.played)

    monkeypatch.setattr(starting._Further, "run", counted)
    return played


def replayed(adapter: Setup, way: PlayStart) -> tuple[bytes, int]:
    """Power on and play the way in, frame by frame: the memory and frame it ends at."""
    adapter.power_on()
    for held in way.steps():
        adapter.set_buttons(held)
        adapter.advance_frames(1)
    adapter.set_buttons([])
    return bytes(adapter.ram), adapter.frame


def pressed(way: PlayStart) -> list[tuple[Button, Press, int]]:
    return [(p.button, p.press, p.rested) for p in way.presses]


# --- AC 1: a press, a wait and a second press after the first screens -------------------------


def test_ac1_on_main_the_way_in_isnt_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """As on main: from power-on every button steers (the game is setting itself up), so the
    first search ends where it began; looking further from there reaches the first screen, but
    nothing is ever pressed there."""
    as_on_main(monkeypatch)
    adapter = setup()
    way = reach_play(adapter)
    assert not way.shows_play
    assert (way.presses, way.waited, way.reached) == ((), 0, Frame(0))
    assert way.responsive == ("A", "Left", "Right", "Start")
    assert adapter.frame == 0
    assert not adapter.in_play
    assert adapter.states == {}


def test_ac1_with_this_change_play_is_reached_and_its_way_replays(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runs = further_runs(monkeypatch)
    adapter = setup()
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        way = reach_play(adapter)
    (further,) = runs
    # Plan change 1: the moments looked from, their frames and whether each was reached by
    # waiting (the second screen: Start's gap, where nothing steers, waited through); the
    # presses cut short after 20 + 30 frames (they led where doing nothing, an earlier press or
    # a moment seen before led) and the frames played.
    assert [(at, waited) for _, _, at, waited in further.queue] == [
        (0, False),
        (320, False),
        (940, True),
    ]
    assert (further.cut, further.played) == (11, 8400)
    assert way.shows_play
    assert way.opposed == (("RAM", PLACE, "Right", "Left"),)
    assert adapter.in_play
    # The first press only passes the setting up (it and the 300 frames after it reach the
    # first screen); Start leaves it; its gap of 400 frames outlasts the 300 after the press, and
    # the 300 frames of nothing looked at next are kept as more rest after that press; then
    # Start again, into play.
    assert pressed(way) == [
        (LEFT, Press.TAP, 270),
        (START, Press.TAP, 570),
        (START, Press.TAP, 270),
    ]
    assert (way.waited, way.responsive_before) == (0, ("A", "Left", "Right", "Start"))
    assert way.responsive == ("Left", "Right")
    assert way.reached == Frame(3 * 20 + 3 * 30 + 270 + 570 + 270) == adapter.current_frame()
    assert adapter.states == {}
    assert adapter.history.clean
    assert len(adapter.write_log) == 0
    # Its way replays from power-on to the same moment, frame by frame and by retrace_play.
    there = bytes(adapter.ram), adapter.frame
    assert replayed(adapter, way) == there
    adapter.power_on()
    assert retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame) == there
    # The finding keeps the whole way.
    finding = way.to_finding()
    assert PlayStart.from_finding(finding) == way
    assert [p["rested"] for p in finding.evidence[0].details["presses"]] == [270, 570, 270]
    lines = [r.getMessage() for r in caplog.records]
    assert "Reaching play: a new moment to look from: frame 320" in lines
    assert (
        "Reaching play: looked further from frame 320: pressed Start (tapped), then 300 frames "
        "of nothing; at frame 640 these steer: none; no held button raises a value another "
        "lowers there"
    ) in lines
    assert (
        "Reaching play: looked further from frame 640: 300 frames of nothing; at frame 940 "
        "these steer: none; no held button raises a value another lowers there"
    ) in lines
    assert "Reaching play: a new moment to look from: frame 940" in lines
    assert lines[-1] == (
        "Reaching play: looked further from frame 940: pressed Start (tapped), then 300 frames "
        "of nothing; at frame 1260 these steer: Left, Right; it shows play: RAM 0x0005 (Right "
        "up, Left down)"
    )
    # A moment that shows play ends the search: it is never a moment to look from.
    assert "Reaching play: a new moment to look from: frame 1260" not in lines


def test_ac1_the_wait_between_two_presses_is_needed() -> None:
    """The rest kept on the second press is what the game needs: without it, the same presses
    don't reach play."""
    adapter = setup()
    way = reach_play(adapter)
    first, second, third = way.presses
    shorter = PlayStart(
        way.start,
        way.responsive_before,
        (first, StartPress(second.button, second.press, second.responsive_after, 270), third),
        way.reached,
        way.frames,
        way.settle,
        way.waited,
        way.opposed,
    )
    replayed(adapter, shorter)
    assert not adapter.in_play


# --- AC 2: three presses after a wait, within ``extra`` and not --------------------------------


def test_ac2_three_presses_after_a_wait_are_reached_within_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = setup(screens=3, gap=60)
    played = further_played(monkeypatch)
    way = reach_play(adapter)
    assert way.shows_play
    assert adapter.in_play
    assert pressed(way) == [
        (LEFT, Press.TAP, 270),
        (START, Press.TAP, 270),
        (START, Press.TAP, 270),
        (START, Press.TAP, 270),
    ]
    assert played[-1] <= EXTRA_FRAMES
    there = bytes(adapter.ram), adapter.frame
    adapter.power_on()
    assert retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame) == there


def test_ac2_with_extra_too_small_play_isnt_reached_and_the_best_moment_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The frames the further search plays before it reaches play, measured with the default
    # bound; one frame fewer than that, the last press into play isn't played.
    played = further_played(monkeypatch)
    reach_play(setup(screens=3, gap=60))
    needed = played[-1]
    adapter = setup(screens=3, gap=60)
    way = reach_play(adapter, extra=needed - 1)
    assert played[-1] <= needed - 1
    assert not way.shows_play
    assert not adapter.in_play
    # The best moment by the order (shows play, then the most buttons steering, then the
    # fewest presses): the start, where all four steer; no screen has a button that steers.
    assert (way.presses, way.waited, way.reached) == ((), 0, Frame(0))
    assert way.responsive == ("A", "Left", "Right", "Start")
    assert adapter.frame == 0
    assert adapter.states == {}


# --- AC 3: the practice game's way in is found by the first search ------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_ac3_the_practice_game_never_looks_further(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """The practice game's way in shows play after the first search, so the further search
    (the only part this task changes) is never made: what the seven steps say and record is
    as on main (the digests, measured, are in the task's report)."""
    made: list[int] = []
    init = starting._Further.__init__

    def counted(self: starting._Further, *args: Any) -> None:
        made.append(seed)
        init(self, *args)

    monkeypatch.setattr(starting._Further, "__init__", counted)
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    assert way.shows_play
    assert way.found
    assert made == []


# --- AC 4: a moment seen twice is not looked from twice --------------------------------------


def test_ac4_a_moment_seen_twice_is_looked_from_and_learned_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = setup()
    looked: list[bytes] = []
    look = starting._Further._from

    def counted(self: starting._Further, source: Any, *args: Any, **options: Any) -> bool:
        adapter.load_state(source.state)
        looked.append(bytes(adapter.ram))
        return look(self, source, *args, **options)

    monkeypatch.setattr(starting._Further, "_from", counted)
    learned: Counter[bytes] = Counter()

    def learning(game: EmulatorAdapter, *, frames: int) -> tuple[ControlEffect, ...]:
        assert game is adapter
        learned[bytes(adapter.ram)] += 1
        return learn_controls(game, frames=frames)

    monkeypatch.setattr(starting, "learn_controls", learning)
    way = reach_play(adapter)
    assert way.shows_play
    # Looked from: the start; the first screen (the first press leads there, and no button
    # steers there: waiting from it leads back to it, so it is queued); the second screen
    # (Start's gap, where no button steers, is waited through to it).
    assert len(looked) == 3
    assert len(set(looked)) == len(looked)
    # Every moment the further search judges is learned once; the moments the first search
    # learned (the start and after each of its trial presses) are none of them.
    further = [moment for moment in learned if moment[PHASE] > 0]
    assert len(further) == 4  # the first screen, the gap, the second screen, play
    assert all(learned[moment] == 1 for moment in further)


# --- AC 8 (plan change 2): a near miss of the sign is looked at again ---------------------------

BURSTS = {"period": 750, "opens": 410, "window": 40}


def without_looking_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The further search as before plan change 2: a near miss is not looked at again."""

    def never(self: starting._Further) -> tuple[int, None]:
        return 0, None

    monkeypatch.setattr(starting._Further, "_again", never)


def test_ac8_without_looking_again_the_way_in_isnt_found(monkeypatch: pytest.MonkeyPatch) -> None:
    without_looking_again(monkeypatch)
    adapter = setup(**BURSTS)
    way = reach_play(adapter)
    assert not way.shows_play
    assert not adapter.in_play  # back at the start: the best moment by the order
    assert (way.presses, way.waited, way.reached) == ((), 0, Frame(0))


def test_ac8_a_near_miss_is_looked_at_again_until_the_sign_answers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runs = further_runs(monkeypatch)
    adapter = setup(**BURSTS)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        way = reach_play(adapter)
    assert way.shows_play
    assert way.opposed == (("RAM", PLACE, "Right", "Left"),)
    assert adapter.in_play
    # Into play as in AC 1 (frame 1260: a near miss, the place moves only every eighth frame
    # of a hold), then looked at again every 50 frames: 100 frames later the window is open
    # for the 20 frames held.
    cycle = adapter.ram[CYCLE_LOW] + 256 * adapter.ram[CYCLE_LOW + 1]
    assert BURSTS["opens"] <= cycle < BURSTS["opens"] + BURSTS["window"]
    assert pressed(way) == [
        (LEFT, Press.TAP, 270),
        (START, Press.TAP, 570),
        (START, Press.TAP, 270 + 100),
    ]
    assert way.reached == Frame(1360) == adapter.current_frame()
    lines = [r.getMessage() for r in caplog.records]
    assert lines[-3:] == [
        "Reaching play: looked further from frame 940: pressed Start (tapped), then 300 frames "
        "of nothing; at frame 1260 these steer: Left, Right; no held button raises a value "
        "another lowers there",
        "Reaching play: looked again 50 frames later (frame 1310): these steer: Left, Right; no "
        "held button raises a value another lowers there",
        "Reaching play: looked again 100 frames later (frame 1360): these steer: Left, Right; it "
        "shows play: RAM 0x0005 (Right up, Left down)",
    ]
    (further,) = runs
    assert further.played == 8400 + 100  # as in AC 1, and the two looks again
    # The way replays from power-on to the same moment.
    there = bytes(adapter.ram), adapter.frame
    assert replayed(adapter, way) == there
    adapter.power_on()
    assert retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame) == there
    assert adapter.states == {}


def test_ac8_with_extra_too_small_it_stops_while_looking_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runs = further_runs(monkeypatch)
    adapter = setup(**BURSTS)
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        way = reach_play(adapter, extra=8400 + 99)  # one look again, not the second
    (further,) = runs
    assert further.played == 8400 + 50
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("Reaching play: looked again 50 frames later") for line in lines)
    assert not any("looked again 100 frames later" in line for line in lines)
    assert not way.shows_play
    # The best moment by the order: the start, where all four steer (two steer in play).
    assert (way.presses, way.waited, way.reached) == ((), 0, Frame(0))
    assert way.responsive == ("A", "Left", "Right", "Start")
    assert adapter.frame == 0
    assert adapter.states == {}


def test_ac8_moments_looked_at_again_are_known(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every moment passed while looking again is a known moment: none of them is judged
    again when another way leads there."""
    runs = further_runs(monkeypatch)
    adapter = setup(**BURSTS)
    looked: list[str] = []
    again = starting._Further._again

    def counted(self: starting._Further) -> Any:
        before = set(self.known)
        result = again(self)
        looked.extend(self.known - before)
        return result

    monkeypatch.setattr(starting._Further, "_again", counted)
    reach_play(adapter)
    (further,) = runs
    assert len(looked) == 2  # frames 1310 and 1360
    assert set(looked) <= further.known


# --- AC 9 (plan change 3): each wait step goes on from where its way says -----------------------


class Dark(EmulatorAdapter):
    """Scripted for plan change 3 (no game's facts), timed by the frame from power-on: until
    ``dark`` A held raises a byte of its own (A steers, nothing lowers anything); from
    ``dark`` nothing answers; from ``near`` a held direction moves the place only every eighth
    frame (a near miss of the sign); from ``play`` every frame (play). Each part has its own
    byte value, so each is its own moment. It opens on a title that a newly pressed Start
    leaves; until then the parts don't begin."""

    PART, HELD_A, PLACE_AT, PAD_AT = range(4)
    TITLE = 4

    def __init__(self, *, dark: int = 300, near: int = 0, play: int = 900) -> None:
        super().__init__()
        self.dark, self.near, self.play = dark, near, play
        self.ram = bytearray(4)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self._do_power_on()

    @property
    def in_play(self) -> bool:
        return self.ram[self.PART] == 3

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 4, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0748a9a9")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram, frame = self.ram, self.frame
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[self.PAD_AT]
        ram[self.PAD_AT] = mask
        if ram[self.PART] == self.TITLE:
            if new & (1 << BUTTONS.index(START)):
                ram[self.PART] = 0
            return
        if frame < self.dark:
            if A in self.held:
                ram[self.HELD_A] = (ram[self.HELD_A] + 1) % 256
            return
        if frame >= self.play:
            ram[self.PART] = 3
        elif self.near and frame >= self.near:
            ram[self.PART] = 2
        else:
            ram[self.PART] = 1
            return
        if ram[self.PART] == 2 and frame % 8:
            return
        if RIGHT in self.held:
            ram[self.PLACE_AT] = (ram[self.PLACE_AT] + 1) % 256
        if LEFT in self.held:
            ram[self.PLACE_AT] = (ram[self.PLACE_AT] - 1) % 256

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
        handle = StateHandle(f"d{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes([self.TITLE, 0, 128, 0])
        self.frame = 0


def dark(**options: Any) -> Dark:
    adapter = Dark(**options)
    adapter.connect()
    return adapter


def test_ac9_play_met_on_a_wait_after_a_wait_through_is_retraced(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """From frame 50 (after Start, where A steers) the waits go on: 300 frames reach the dark
    part, where nothing steers; it is waited through at once (300 more frames, to a moment
    seen before), which moves the game on. The next wait step goes on from 600 frames after
    the source, as its way says, and the one after that meets play."""
    adapter = dark()
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        way = reach_play(adapter)
    lines = [r.getMessage() for r in caplog.records]
    assert (
        "Reaching play: looked further from frame 50: 300 frames of nothing; at frame 350 these "
        "steer: none; no held button raises a value another lowers there"
    ) in lines
    assert lines[-1] == (
        "Reaching play: looked further from frame 50: 900 frames of nothing; at frame 950 these "
        "steer: Left, Right; it shows play: RAM 0x0002 (Right up, Left down)"
    )
    assert way.shows_play
    assert adapter.in_play
    assert pressed(way) == [(START, Press.TAP, 900)]
    assert way.reached == Frame(950) == adapter.current_frame()
    there = bytes(adapter.ram), adapter.frame
    adapter.power_on()
    assert retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame) == there
    assert adapter.states == {}


def test_ac9_play_met_by_a_look_again_in_a_wait_through_is_retraced() -> None:
    """With a near miss before play (from frame 600 a held direction moves the place only
    every eighth frame), a wait-through reaches it and looks again until play: the way keeps
    the waits and the looks."""
    adapter = dark(near=600)
    way = reach_play(adapter)
    assert way.shows_play
    assert pressed(way) == [(START, Press.TAP, 0), (A, Press.TAP, 820)]
    assert way.reached == Frame(920) == adapter.current_frame()
    there = bytes(adapter.ram), adapter.frame
    adapter.power_on()
    assert retrace_play(adapter, way)
    assert (bytes(adapter.ram), adapter.frame) == there
    assert adapter.states == {}
