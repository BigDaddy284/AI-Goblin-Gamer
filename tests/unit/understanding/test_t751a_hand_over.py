"""T-751a, AC 8, 9 and 11: the sign of play at the moment the user handed the game over.

``Stand`` is scripted in the test and holds no fact of any game: Left and Right move a position
one a frame while held (``"position"``), the same but only from a given frame on (``"late"``),
a cursor once per press (``"cursor"``), a cursor at a slow repeat while held (``"slow"``: from
its second frame held, then every 20 frames), or nothing (``"never"``). A clock counts frames and a
copy of the pad changes with every button. The practice game is reached through its adapter
only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from ai_goblin_gamer import understanding
from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    HAND_LOOKS,
    PLAY_START,
    Confidence,
    Finding,
    Notebook,
    Press,
    hand_over,
    learn_controls,
    play_sign,
    starting,
)
from ai_goblin_gamer.understanding.starting import (
    NEAR_STEP,
    PlayStart,
    StartPress,
    moving,
    opposed,
    reach_play,
)
from practice_adapter import PracticeAdapter

LEFT, RIGHT, A = (Button(n) for n in ("Left", "Right", "A"))
BUTTONS = (A, LEFT, RIGHT)
POS, CURSOR, PAD, CLOCK, HELD = range(5)
REPEAT = 20


class Stand(EmulatorAdapter):
    """See the module's docstring. ``fail_after``: the emulator fails every frame advance once
    ``learn_controls`` has been asked that many times (``looked``, counted by the test)."""

    def __init__(self, kind: str = "position", *, moves_from: int = 0) -> None:
        super().__init__()
        self.kind = kind
        self.moves_from = moves_from
        self.ram = bytearray(8)
        self.ram[POS] = 128
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
        self.made = 0
        self.broken = False

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0000751a")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        if self.broken:
            raise OSError("the emulator stopped answering")
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PAD]
        ram[PAD] = mask
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        way = (RIGHT in self.held) - (LEFT in self.held)
        if self.kind == "slow":
            ram[HELD] = min(ram[HELD] + 1, 255) if way else 0
            if way and (ram[HELD] == 2 or (ram[HELD] > 2 and (ram[HELD] - 2) % REPEAT == 0)):
                ram[CURSOR] = (ram[CURSOR] + way) % 256
        elif self.kind == "cursor":
            pressed = (new >> BUTTONS.index(RIGHT) & 1) - (new >> BUTTONS.index(LEFT) & 1)
            ram[CURSOR] = (ram[CURSOR] + pressed) % 256
        elif self.kind == "position" or (self.kind == "late" and self.frame >= self.moves_from):
            ram[POS] = (ram[POS] + way) % 256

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
        self.states[handle.id] = (bytes(self.ram), self.frame, self.held)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, _ = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def stand(kind: str = "position", *, ahead: int = 0, **options: Any) -> Stand:
    """A connected ``Stand`` handed over ``ahead`` frames in (the user played them)."""
    made = Stand(kind, **options)
    made.connect()
    if ahead:
        made.advance_frames(ahead)
    made.take_over()
    return made


@pytest.fixture
def looks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The frame of every look ``hand_over`` makes (each look learns the controls once)."""
    made: list[int] = []
    learn = learn_controls  # the one ``starting`` uses (it is imported there by this name)

    def counted(adapter: EmulatorAdapter, *args: Any, **kwargs: Any) -> Any:
        made.append(adapter.current_frame().number)
        broken = getattr(adapter, "fail_at", None)
        if broken is not None and len(made) >= broken:
            adapter.broken = True  # type: ignore[attr-defined]
        return learn(adapter, *args, **kwargs)

    monkeypatch.setattr(starting, "learn_controls", counted)
    return made


def worked_out(kind: str, frame: int, frames: int = 20, **options: Any) -> tuple[Any, ...]:
    """The sign at ``frame`` and the buttons that steer there, worked out in the open on a twin."""
    twin = stand(kind, ahead=frame, **options)
    here = twin.save_state()
    effects = learn_controls(twin, frames=frames)
    twin.set_buttons([])
    twin.load_state(here)
    sign = moving(twin, opposed(effects), frames)
    return sign, starting._responsive(effects)


# --- AC 8 (a): a sign at the moment -------------------------------------------------------------


def test_a_sign_at_the_moment(looks: list[int]) -> None:
    adapter = stand(ahead=37)
    memory = bytes(adapter.ram)
    sign, steering = worked_out("position", 37)
    assert sign == (("RAM", POS, "Right", "Left"),)
    got = hand_over(adapter)
    assert got == PlayStart(
        start=Frame(37),
        responsive_before=steering,
        presses=(),
        reached=Frame(37),
        frames=20,
        settle=0,
        waited=0,
        opposed=sign,
        handed_over=True,
    )
    assert steering == ("Left", "Right")
    assert not got.found
    assert got.shows_play
    assert got.responsive == steering
    assert adapter.current_frame() == Frame(37)
    assert bytes(adapter.ram) == memory  # the game at the moment, as it was
    assert looks == [37]


def test_the_frames_asked_for_are_the_frames_tried(looks: list[int]) -> None:
    adapter = stand(ahead=3)
    got = hand_over(adapter, frames=12)
    assert got.frames == 12
    assert got.opposed == worked_out("position", 3, frames=12)[0]


# --- AC 8 (b): no sign at first, one after 100 frames of nothing -------------------------------


def test_a_sign_after_100_frames_of_nothing(looks: list[int]) -> None:
    adapter = stand("late", ahead=10, moves_from=110)
    got = hand_over(adapter)
    assert looks == [10, 60, 110]  # 3 looks
    assert got.waited == 100
    assert got.start == Frame(10)
    assert got.reached == Frame(110)
    assert adapter.current_frame() == Frame(110)  # the game left there
    sign, steering = worked_out("late", 110, moves_from=110)
    assert got.opposed == sign == (("RAM", POS, "Right", "Left"),)
    assert got.responsive_before == steering
    assert got.handed_over
    assert got.presses == ()
    assert got.settle == 0


# --- AC 8 (c): never a sign ---------------------------------------------------------------------


@pytest.mark.parametrize(("count", "step"), [(HAND_LOOKS, NEAR_STEP), (3, 25), (1, 50)])
def test_never_a_sign(looks: list[int], count: int, step: int) -> None:
    adapter = stand("never", ahead=20)
    memory = bytes(adapter.ram)
    got = hand_over(adapter, looks=count, step=step)
    assert looks == [20 + i * step for i in range(count)]  # exactly ``looks`` looks
    assert got.opposed == ()
    assert got.reached == got.start == Frame(20)
    assert got.waited == 0
    assert got.responsive_before == ()
    assert adapter.current_frame() == Frame(20)
    assert bytes(adapter.ram) == memory  # back at the frame of the call, with its memory


def test_never_a_sign_keeps_what_steers_at_the_first_look(looks: list[int]) -> None:
    # A cursor: held it ends where a tap does, so it steers nothing and shows no sign.
    adapter = stand("cursor", ahead=5)
    got = hand_over(adapter, looks=2)
    assert got.responsive_before == worked_out("cursor", 5)[1]
    assert got.opposed == ()


# --- AC 8 (d): a cursor that moves once per press is no sign ------------------------------------


def test_a_cursor_that_moves_once_per_press_is_no_sign(looks: list[int]) -> None:
    adapter = stand("cursor")
    effects = learn_controls(adapter, frames=20)
    assert any(c.address == CURSOR for e in effects for c in e.memory)  # it does move
    got = hand_over(adapter)
    assert got.opposed == ()
    assert len(looks) == HAND_LOOKS
    assert adapter.current_frame() == Frame(0)


def test_a_cursor_at_a_slow_repeat_is_opposed_but_no_sign(looks: list[int]) -> None:
    # Held it ends where a tap doesn't, so ``opposed`` takes it; it does not keep moving.
    adapter = stand("slow")
    here = adapter.save_state()
    effects = learn_controls(adapter, frames=20)
    adapter.set_buttons([])
    adapter.load_state(here)
    adapter.release_state(here)
    assert opposed(effects) == (("RAM", CURSOR, "Right", "Left"),)
    got = hand_over(adapter)
    assert got.opposed == ()
    assert len(looks) == HAND_LOOKS
    assert adapter.current_frame() == Frame(0)


# --- AC 8 (e): nothing left behind, on an error too ---------------------------------------------


@pytest.mark.parametrize("kind", ["position", "late", "never"])
def test_nothing_held_no_state_left_nothing_written(kind: str, looks: list[int]) -> None:
    adapter = stand(kind, moves_from=100)
    adapter.set_buttons([RIGHT])  # even a button held at the call is let go
    states = len(adapter.states)
    hand_over(adapter)
    assert adapter.held == frozenset()
    assert len(adapter.states) == states
    assert adapter.write_log.is_clean
    assert adapter.history.clean_start


def test_an_emulator_that_fails_at_the_second_look(looks: list[int]) -> None:
    adapter = stand("never")
    adapter.fail_at = 2  # type: ignore[attr-defined]
    with pytest.raises(AdapterError, match="stopped answering"):
        hand_over(adapter)
    assert len(looks) == 2
    assert adapter.states == {}
    assert adapter.held == frozenset()
    assert adapter.write_log.is_clean


# --- AC 8 (f): bad arguments --------------------------------------------------------------------


@pytest.mark.parametrize("name", ["looks", "step", "frames"])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 2.5, "3", None])
def test_bad_arguments_refused(name: str, value: object, looks: list[int]) -> None:
    adapter = stand()
    with pytest.raises(InvalidValueError, match=name):
        hand_over(adapter, **{name: value})  # type: ignore[arg-type]
    assert looks == []
    assert adapter.states == {}


# --- AC 9: the finding --------------------------------------------------------------------------


def _handed(**fields: Any) -> PlayStart:
    base: dict[str, Any] = {
        "start": Frame(1640),
        "responsive_before": ("Left", "Right"),
        "presses": (),
        "reached": Frame(1640),
        "frames": 20,
        "settle": 0,
        "waited": 0,
        "opposed": (("RAM", 966, "Right", "Left"), ("RAM", 1062, "Down", "Up")),
        "handed_over": True,
    }
    base.update(fields)
    return PlayStart(**base)


def test_the_claim_with_a_sign() -> None:
    way = _handed()
    assert way.describe() == "handed over by the user at frame 1640"
    finding = way.to_finding()
    assert finding.claim == (
        "handed over by the user at frame 1640; there a held button raises a value another "
        "lowers (Right up, Left down)"
    )
    assert finding.confidence is Confidence.CONFIRMED


def test_the_claim_with_a_sign_after_waiting() -> None:
    way = _handed(start=Frame(1740), reached=Frame(1990), waited=250)
    assert way.describe() == "handed over by the user at frame 1740, then 250 frames of nothing"
    finding = way.to_finding()
    assert finding.claim == (
        "handed over by the user at frame 1740, then 250 frames of nothing; there a held "
        "button raises a value another lowers (Right up, Left down)"
    )
    assert finding.confidence is Confidence.CONFIRMED


@pytest.mark.parametrize(
    ("count", "step", "over"), [(HAND_LOOKS, NEAR_STEP, 300), (3, 25, 50), (1, 50, 0)]
)
def test_the_claim_without_a_sign(count: int, step: int, over: int) -> None:
    way = _handed(start=Frame(1740), reached=Frame(1740), opposed=(), responsive_before=())
    finding = way.to_finding(looks=count, step=step)
    assert finding.claim == (
        "handed over by the user at frame 1740; not sure the lab steers anything there: at "
        f"{count} moments over {over} frames no held button raises a value another lowers "
        "and keeps it moving"
    )
    assert finding.confidence is Confidence.UNKNOWN
    (evidence,) = finding.evidence
    assert evidence.details["looks"] == count
    assert evidence.details["step"] == step
    assert evidence.details["handed_over"] is True
    assert f"at up to {count} moments {step} frames of nothing apart" in evidence.summary


@pytest.mark.parametrize(
    "way",
    [
        _handed(),
        _handed(start=Frame(1740), reached=Frame(1990), waited=250),
        _handed(opposed=(), responsive_before=()),
    ],
    ids=["a sign", "a sign after waiting", "none"],
)
def test_the_finding_reads_back_the_same(way: PlayStart) -> None:
    finding = way.to_finding()
    (evidence,) = finding.evidence
    assert finding.subject == PLAY_START
    assert evidence.details["handed_over"] is True
    assert evidence.details["presses"] == ()
    assert evidence.frames == (way.start, way.reached)
    assert "where the user handed the game over" in evidence.summary
    assert "repeated trials against doing nothing" in evidence.summary
    back = PlayStart.from_finding(finding)
    assert back == way
    assert back is not None
    assert back.handed_over
    notebook = Notebook(GameId("TEST", "crc32", "0000751a"))
    notebook.record(finding)
    assert play_sign(notebook) == way.opposed


def test_a_finding_without_handed_over_reads_as_false() -> None:
    way = _handed()
    finding = way.to_finding()
    (evidence,) = finding.evidence
    details = {k: v for k, v in evidence.details.items() if k != "handed_over"}
    old = Finding(
        finding.subject,
        finding.claim,
        finding.confidence,
        (replace(evidence, details=details),),
    )
    back = PlayStart.from_finding(old)
    assert back is not None
    assert not back.handed_over
    assert back == PlayStart(**{**_fields(way), "handed_over": False})


def _fields(way: PlayStart) -> dict[str, Any]:
    return {name: getattr(way, name) for name in PlayStart.__dataclass_fields__}


def test_a_searched_way_s_finding_and_text_are_unchanged() -> None:
    searched = PlayStart(
        Frame(0),
        (),
        (StartPress(Button("Start"), Press.TAP, ("Left", "Right"), 5),),
        Frame(80),
        20,
        30,
        12,
        (("RAM", 3, "Right", "Left"),),
    )
    assert not searched.handed_over
    assert searched.describe() == (
        "12 frames of nothing, then Start tapped: afterwards 2 buttons steer the game "
        "(Left, Right), where 0 did before"
    )
    finding = searched.to_finding()
    assert finding.claim == (
        "12 frames of nothing, then Start tapped: afterwards 2 buttons steer the game "
        "(Left, Right), where 0 did before; there a held button raises a value another "
        "lowers (Right up, Left down)"
    )
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.summary == (
        "from frame 0, tried every press that did something, each followed by 30 frames of "
        "nothing, and counted the buttons that steer the game afterwards: holding one ends "
        "somewhere different from tapping it (each from repeated trials against doing nothing)"
    )
    assert evidence.details == {
        # (details are kept frozen: lists as tuples)
        "presses": (
            {
                "button": "Start",
                "press": "tapped",
                "responsive_after": ("Left", "Right"),
                "rested": 5,
            },
        ),
        "responsive_before": (),
        "frames": 20,
        "settle": 30,
        "waited": 12,
        "opposed": (("RAM", 3, "Right", "Left"),),
    }
    assert PlayStart.from_finding(finding) == searched


# --- AC 11: the practice game, through its adapter ----------------------------------------------


@pytest.mark.parametrize("seed", [0, 13])
def test_the_practice_game_from_the_moment_the_search_reaches(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)  # the test stands in for the user
    assert way.opposed
    moment = adapter.current_frame()
    adapter.take_over()
    got = hand_over(adapter)
    assert got.opposed == way.opposed
    assert got.start == got.reached == moment
    assert got.waited == 0
    assert got.handed_over
    assert adapter.current_frame() == moment
    assert adapter.write_log.is_clean


def test_hand_over_is_exported() -> None:

    assert "hand_over" in understanding.__all__
    assert "HAND_LOOKS" in understanding.__all__
    assert HAND_LOOKS == 7
    found: Callable[..., PlayStart] = understanding.hand_over
    assert found is starting.hand_over
