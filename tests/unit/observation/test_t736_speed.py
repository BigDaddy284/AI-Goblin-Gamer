"""T-736 step 5 (step 3's speed): each shortcut gives exactly what the long way gave.

The recorder's ``hold``, the records made from what the adapter has just checked, the history
built when it is asked for, the screen fractions worked out a run at a time and what a
recording keeps until it grows: each is checked here against the way it was done before. The
emulator is the scripted charger of the tests (no fact of any game).
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from collections.abc import Callable
from types import MappingProxyType

import pytest
from charger_game import FIRE, LEFT, RIGHT, Charger, lab_notebook

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, WriteRecord
from ai_goblin_gamer.adapters.base import History
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Frame,
    GameId,
    InvalidValueError,
    NotConnectedError,
)
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.observation.screen_changes import (
    FRACTIONS_AT_ONCE,
    ScreenChanges,
    diff_screens,
)
from ai_goblin_gamer.player import reaching
from ai_goblin_gamer.understanding import finish

GAME = GameId("TEST", "crc32", "00000736")


class Counting(Charger):
    """The charger, counting what is asked of it."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: Counter[str] = Counter()

    def set_buttons(self, pressed: object) -> None:
        self.asked["set_buttons"] += 1
        super().set_buttons(pressed)  # type: ignore[arg-type]

    def current_frame(self) -> Frame:
        self.asked["current_frame"] += 1
        return super().current_frame()


def counting() -> Counting:
    game = Counting()
    game.connect()
    return game


PLAN = [(RIGHT,), (RIGHT, FIRE), (), (LEFT,), (FIRE,)]


def as_seen(recording: Recording) -> list[tuple[int, frozenset[Button], dict[str, bytes], object]]:
    return [(r.frame.number, r.inputs, dict(r.memory), r.screen) for r in recording.records]


# --- the recorder's hold ------------------------------------------------------------------------


@pytest.mark.parametrize("screen_every", [1, 3, 4])
def test_hold_records_what_stepping_frame_by_frame_records(screen_every: int) -> None:
    stepped, held = counting(), counting()
    by_step = Recorder(stepped, screen=True, screen_every=screen_every)
    by_hold = Recorder(held, screen=True, screen_every=screen_every)
    by_step.start()
    by_hold.start()
    stepped.asked.clear()
    held.asked.clear()
    for buttons in PLAN:
        for _ in range(4):
            by_step.step(buttons)
        last = by_hold.hold(buttons, 4)
        assert last == by_hold.recording.records[-1]
    assert as_seen(by_hold.recording) == as_seen(by_step.recording)
    assert len(by_hold.recording) == 1 + 4 * len(PLAN)
    # the buttons set once an action, not once a frame; the frame checked once an action,
    # against the frame the adapter kept from the last advance, so not asked again (T-736's
    # fourth plan change: was 3 * len(PLAN), when the hold asked it at the start)
    assert held.asked["set_buttons"] == len(PLAN)
    assert stepped.asked["set_buttons"] == 4 * len(PLAN)
    assert stepped.asked["current_frame"] - held.asked["current_frame"] == 4 * len(PLAN)


def test_hold_refuses_bad_frames_and_a_recorder_not_started() -> None:
    game = counting()
    recorder = Recorder(game)
    with pytest.raises(InvalidValueError, match="start"):
        recorder.hold([RIGHT], 4)
    recorder.start()
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(InvalidValueError, match="frames"):
            recorder.hold([RIGHT], bad)  # type: ignore[arg-type]
    assert len(recorder.recording) == 1


def test_hold_sees_the_timeline_jump_behind_its_back() -> None:
    game = counting()
    recorder = Recorder(game)
    recorder.start()
    game.advance_frames(1)  # behind the recorder's back
    with pytest.raises(AdapterError, match="jumped"):
        recorder.hold([RIGHT], 4)
    with pytest.raises(AdapterError, match="jumped"):
        recorder.step([RIGHT])
    assert len(recorder.recording) == 1


def test_a_record_made_from_the_adapter_is_the_record_made_the_long_way() -> None:
    screen = ScreenImage(1, 1, b"\x01\x02\x03")
    memory = {"RAM": b"\x00\x01"}
    quick = FrameRecord._from_adapter(Frame(5), frozenset({RIGHT}), dict(memory), screen)
    slow = FrameRecord(Frame(5), frozenset({RIGHT}), memory, screen)
    assert quick == slow
    assert isinstance(quick.memory, MappingProxyType)
    with pytest.raises(TypeError):
        quick.memory["RAM"] = b""  # type: ignore[index]


# --- the write's record and the history ---------------------------------------------------------


def test_a_writes_record_made_from_what_was_checked_is_the_record_made_the_long_way() -> None:
    quick = WriteRecord._checked(Frame(3), "RAM", 2, b"\x03", "cheat:x")
    assert quick == WriteRecord(Frame(3), "RAM", 2, b"\x03", "cheat:x")
    for bad in ("", "  ", None):
        with pytest.raises(InvalidValueError, match="source"):
            WriteRecord._checked(Frame(3), "RAM", 2, b"\x03", bad)  # type: ignore[arg-type]


def test_write_memory_still_checks_everything_it_is_given() -> None:
    game = counting()
    with pytest.raises(InvalidValueError):
        game.write_memory("RAM", 4096, b"\x01", source="cheat:x")  # out of range
    with pytest.raises(InvalidValueError):
        game.write_memory("Nowhere", 0, b"\x01", source="cheat:x")
    with pytest.raises(InvalidValueError):
        game.write_memory("RAM", 0, b"", source="cheat:x")
    with pytest.raises(InvalidValueError):
        game.write_memory("RAM", 0, b"\x01", source="")
    assert len(game.write_log) == 0
    assert game.history.clean


def test_the_history_holds_every_write_in_order_however_it_is_asked_for() -> None:
    game = counting()
    rng = random.Random(736)
    made: list[WriteRecord] = []
    states = []
    for k in range(300):
        made.append(game.write_memory("RAM", rng.randrange(8), bytes([k % 256]), source="cheat:x"))
        game.advance_frames(1)
        if k % 97 == 0:
            states.append((game.save_state(), tuple(made)))
    assert game.history.writes == tuple(made)
    assert tuple(game.write_log.records) == tuple(made)
    for handle, then in states:  # each save state carries the writes made up to it
        assert game.state_history(handle).writes == then
        game.load_state(handle)
        assert game.history.writes == then
    game.power_on()
    assert game.history == History(from_power_on=True)


def test_history_with_writes_checks_the_new_records_only_and_keeps_them_in_order() -> None:
    first = WriteRecord(Frame(1), "RAM", 0, b"\x01", "cheat:a")
    second = WriteRecord(Frame(2), "RAM", 1, b"\x02", "cheat:b")
    history = History(True).with_writes([first]).with_writes([second])
    assert history == History(True, (first, second))
    assert History(False).with_writes([]) == History(False)
    with pytest.raises(InvalidValueError):
        History(True).with_writes([first, "a write"])  # type: ignore[list-item]


def test_a_write_doesnt_rebuild_the_history_each_time() -> None:
    """The quadratic cost T-736 took away: the writes wait in a list until the history is
    asked for, and are added to it in one go."""
    game: EmulatorAdapter = counting()
    for k in range(50):
        game.write_memory("RAM", 0, bytes([k]), source="cheat:x")
    assert len(game._new_writes) == 50
    assert game._history_base.writes == ()
    assert len(game.history.writes) == 50
    assert game._new_writes == []


# --- the screen fractions -----------------------------------------------------------------------


def screens(sizes: list[tuple[int, int]], seed: int) -> list[ScreenImage]:
    rng = random.Random(seed)
    made: list[ScreenImage] = []
    for width, height in sizes:
        if made and rng.random() < 0.3 and (made[-1].width, made[-1].height) == (width, height):
            made.append(made[-1])  # the same screen again
            continue
        pixels = bytearray(rng.randrange(256) for _ in range(width * height * 3))
        made.append(ScreenImage(width, height, bytes(pixels)))
    return made


def recording_of(images: list[ScreenImage]) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for k, image in enumerate(images):
        recording._append(FrameRecord(Frame(2 * k), frozenset(), {"RAM": b"\x00"}, image))
        recording._append(FrameRecord(Frame(2 * k + 1), frozenset(), {"RAM": b"\x00"}, None))
    return recording


@pytest.mark.parametrize("tolerance", [0, 1, 30, 200])
@pytest.mark.parametrize(
    "sizes",
    [
        [(3, 2)] * 2,
        [(3, 2)] * (FRACTIONS_AT_ONCE + 1),
        [(3, 2)] * (2 * FRACTIONS_AT_ONCE + 7),
        [(3, 2)] * 10 + [(4, 4)] * 5 + [(3, 2)] + [(1, 1)] * 3 + [(3, 2)] * 70,
        [(2, 2), (3, 3), (2, 2), (3, 3)],
    ],
)
def test_the_fractions_are_each_pairs_diff_fraction(
    sizes: list[tuple[int, int]], tolerance: int
) -> None:
    images = screens(sizes, len(sizes) + tolerance)
    changes = ScreenChanges(recording_of(images), tolerance)
    expected = tuple(
        1.0
        if (a.width, a.height) != (b.width, b.height)
        else diff_screens(a, b, tolerance=tolerance).fraction
        for a, b in itertools.pairwise(images)
    )
    assert changes.fractions() == expected
    assert changes.indices == tuple(range(0, 2 * len(images), 2))


def test_no_screens_or_one_screen_has_no_fractions() -> None:
    assert ScreenChanges(recording_of(screens([(2, 2)], 1))).fractions() == ()
    recording = Recording(GAME, ("RAM",))
    recording._append(FrameRecord(Frame(0), frozenset(), {"RAM": b"\x00"}))
    assert ScreenChanges(recording).fractions() == ()


# --- what a recording keeps until it grows ------------------------------------------------------


def test_a_recording_keeps_what_was_worked_out_until_it_grows() -> None:
    recording = recording_of(screens([(2, 2)] * 3, 2))
    made: list[int] = []

    def make() -> int:
        made.append(len(recording))
        return len(recording)

    assert recording.kept(("test", "length"), make) == 6
    assert recording.kept(("test", "length"), make) == 6
    assert made == [6]  # worked out once
    recording._append(FrameRecord(Frame(6), frozenset(), {"RAM": b"\x00"}))
    assert recording.kept(("test", "length"), make) == 7
    assert made == [6, 7]  # again once it grew


def test_the_progress_search_after_each_stretch_finds_what_it_found_before() -> None:
    """Step 3's search, looking again at recordings it already looked through, finds what it
    found when nothing was kept (each recording's cuts and candidates worked out afresh)."""
    game = Charger(rises_per_level=2, charge_frames=4)
    game.connect()
    book = lab_notebook(game)
    rng = random.Random(7)
    recordings = []
    for _ in range(6):
        recorder = Recorder(game, screen=True, screen_every=4)
        recorder.start()
        for _ in range(60):
            choice = rng.choice([(RIGHT,), (RIGHT, FIRE), (FIRE,), (LEFT,)])
            recorder.hold(choice, 4)
        recordings.append(recorder.recording)
    found_now = [p.subject for p in reaching._progress_found(book, recordings[:3])]
    again = [p.subject for p in reaching._progress_found(book, recordings)]
    with pytest.MonkeyPatch.context() as patch:
        for recording in recordings:
            patch.setattr(recording, "kept", lambda _key, make: make())
        afresh = [p.subject for p in reaching._progress_found(book, recordings)]
        afresh_cuts = [finish._cuts(r) for r in recordings]
    assert again == afresh
    assert [finish._cuts(r) for r in recordings] == afresh_cuts
    assert found_now == [p.subject for p in reaching._progress_found(book, recordings[:3])]
    assert again  # the level count is found: the search had something to find


# --- the frame kept until the game moves on (T-736, AC 6 as the fourth plan change has it) -----


class Asked(Charger):
    """The charger, counting how often the frame is asked of it (the request itself)."""

    def __init__(self) -> None:
        super().__init__()
        self.frames_asked = 0
        self.fail_next = ""

    def _do_current_frame(self) -> Frame:
        self.frames_asked += 1
        return super()._do_current_frame()

    def _do_advance_frames(self, count: int) -> None:
        if self.fail_next == "advance":
            self.frame += 1  # one frame ran, then the emulator failed
            raise RuntimeError("gone")
        super()._do_advance_frames(count)

    def _do_load_state(self, handle: object) -> None:
        if self.fail_next == "load":
            raise RuntimeError("gone")
        super()._do_load_state(handle)  # type: ignore[arg-type]


def asked() -> Asked:
    game = Asked()
    game.connect()
    return game


def test_a_write_and_a_hold_use_the_frame_kept_until_the_game_moves_on() -> None:
    game = asked()
    assert game.known_frame is None  # nothing asked yet
    assert [game.current_frame().number for _ in range(2)] == [0, 0]
    assert game.frames_asked == 2  # asking the frame always asks the emulator
    assert game.known_frame == Frame(0)
    # nothing that leaves the game where it is forgets it, and a write logs it without asking
    game.read_memory("RAM", 0, 4)
    game.set_buttons([RIGHT])
    game.screen()
    handle = game.save_state()
    game.release_state(handle)
    assert game.write_memory("RAM", 5, b"\x07", source="test").frame == Frame(0)
    assert game.frames_asked == 2
    # an advance asks once, and the frame it gives is the one kept
    assert game.advance_frames(3) == Frame(3)
    assert game.frames_asked == 3
    assert game.known_frame == Frame(3)
    assert game.write_memory("RAM", 5, b"\x08", source="test").frame == Frame(3)
    assert game.frames_asked == 3
    # a hold checks its start against the frame kept: one ask a frame, the advance's
    recorder = Recorder(game)
    recorder.start()
    asks = game.frames_asked
    recorder.hold([RIGHT], 4)
    assert game.frames_asked == asks + 4
    assert [r.frame.number for r in recorder.recording.records] == [3, 4, 5, 6, 7]


def test_each_frame_of_an_advance_with_hooks_writes_at_the_frame_the_game_is_at() -> None:
    game = asked()
    at: list[int] = []

    def hook() -> None:
        at.append(game.frame)  # where the emulator really is
        game.write_memory("RAM", 5, b"\x01", source="hook")

    game.add_frame_hook(hook)
    game.current_frame()
    assert game.advance_frames(1) == Frame(1)
    assert game.frames_asked == 2  # the advance's own: the hook's write used the frame kept
    assert game.advance_frames(3) == Frame(4)
    assert [r.frame.number for r in game.write_log.records] == at == [0, 1, 2, 3]


def test_a_load_power_on_or_connection_forgets_the_frame_and_a_write_asks_it() -> None:
    game = asked()
    handle = game.save_state()
    game.advance_frames(5)

    def reconnect() -> None:
        game.disconnect()
        game.connect()

    moves: list[Callable[[], None]] = [lambda: game.load_state(handle), game.power_on, reconnect]
    for move in moves:
        game.advance_frames(2)
        assert game.known_frame is not None
        move()
        assert game.known_frame is None
        asks = game.frames_asked
        assert game.write_memory("RAM", 5, b"\x02", source="test").frame == Frame(game.frame)
        assert game.frames_asked == asks + 1
        assert game.known_frame == Frame(game.frame)


def test_a_hold_after_a_load_asks_the_frame_and_still_sees_a_jump() -> None:
    game = asked()
    handle = game.save_state()
    recorder = Recorder(game)
    recorder.start()
    recorder.hold([RIGHT], 2)
    game.load_state(handle)  # behind the recorder's back: the frame isn't known
    asks = game.frames_asked
    with pytest.raises(AdapterError, match="jumped"):
        recorder.hold([RIGHT], 2)
    assert game.frames_asked == asks + 1  # asked, and found where the recording isn't
    assert len(recorder.recording) == 3


@pytest.mark.parametrize("failing", ["advance", "load"])
def test_after_a_failed_advance_or_load_the_frame_is_not_kept(failing: str) -> None:
    game = asked()
    handle = game.save_state()
    game.advance_frames(2)
    game.fail_next = failing
    fail = (
        (lambda: game.advance_frames(1))
        if failing == "advance"
        else (lambda: game.load_state(handle))
    )
    with pytest.raises(AdapterError):
        fail()
    game.fail_next = ""
    assert game.known_frame is None
    record = game.write_memory("RAM", 5, b"\x03", source="test")
    # asked: where the emulator is (a frame ran before the advance failed; the load failed
    # before it moved anything)
    assert record.frame == Frame(3 if failing == "advance" else 2)


def test_the_frame_kept_needs_a_connection() -> None:
    game = Asked()
    with pytest.raises(NotConnectedError):
        game.known_frame  # noqa: B018
