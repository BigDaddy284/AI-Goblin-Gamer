"""Memory areas that show others' bytes, found by experiment and left out (T-704).

The scripted emulator below is defined here (no game facts): its memory areas are made of
*parts*, runs of bytes kept once, laid end to end; a part listed in two areas, or twice in one,
is the same bytes seen again. Each part may change every frame. T1 to T4 and T11 are
``find_views`` on it; T7 is the demonstration on it.
"""

from __future__ import annotations

import logging
import random
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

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
from ai_goblin_gamer.observation.views import MIN_CHANGING, View, find_views
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import (
    NOW_CONTROLS,
    NOW_VIEWS,
    NOW_WAY_IN,
    DemoSettings,
    demonstrate,
)
from ai_goblin_gamer.understanding import VIEWS, Notebook, learn_controls

GAME = GameId("TEST", "crc32", "07040000")
Move = Callable[[bytearray, bool], None]


def counting(step: int, count: int) -> Move:
    """A move: byte i of the first ``count`` goes up by (i + 1) * ``step`` every frame."""

    def move(data: bytearray, _held: bool) -> None:
        for i in range(count):
            data[i] = (data[i] + (i + 1) * step) % 256

    return move


def both(*moves: Move) -> Move:
    def move(data: bytearray, held: bool) -> None:
        for each in moves:
            each(data, held)

    return move


def while_held(at: int) -> Move:
    """A move: byte ``at`` goes up by one every frame a button is held."""

    def move(data: bytearray, held: bool) -> None:
        if held:
            data[at] = (data[at] + 1) % 256

    return move


class Shown(EmulatorAdapter):
    """Areas made of parts. ``areas``: name -> part names, in order (the emulator's order);
    ``parts``: name -> starting bytes; ``moves``: name -> how it changes every frame."""

    def __init__(
        self,
        areas: Mapping[str, Sequence[str]],
        parts: Mapping[str, bytes],
        moves: Mapping[str, Move] | None = None,
        *,
        buttons: Sequence[str] = ("A", "B"),
        unreadable: Mapping[str, int] | None = None,
        without: frozenset[Capability] = frozenset(),
    ) -> None:
        super().__init__()
        self.areas = {name: tuple(listed) for name, listed in areas.items()}
        self.start = {name: bytes(data) for name, data in parts.items()}
        self.parts = {name: bytearray(data) for name, data in self.start.items()}
        self.moves = dict(moves or {})
        self.buttons = tuple(Button(b) for b in buttons)
        # area -> how many reads of it succeed before every later one fails (0: never readable)
        self.unreadable = dict(unreadable or {})
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[int, dict[str, bytes]]] = {}
        self.made = 0
        self.requests: list[str] = []
        self.reads: Counter[str] = Counter()  # reads asked of the emulator, by area
        self.asked: Counter[str] = Counter()  # reads the lab asked for, refused ones too
        self.fail: dict[str, int] = {}  # request -> how many more succeed before one fails
        self.supported = frozenset(Capability) - without
        self.pressed: list[tuple[str, ...]] = []  # every set of buttons held, in order

    def _request(self, name: str) -> None:
        self.requests.append(name)
        if name in self.fail:
            if self.fail[name] == 0:
                del self.fail[name]
                raise OSError(f"the emulator failed at {name}")
            self.fail[name] -= 1

    def size(self, area: str) -> int:
        return sum(len(self.parts[p]) for p in self.areas[area])

    def bytes_of(self, area: str) -> bytes:
        return b"".join(bytes(self.parts[p]) for p in self.areas[area])

    def snapshot(self) -> tuple[int, dict[str, bytes]]:
        return self.frame, {name: bytes(data) for name, data in self.parts.items()}

    def read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked[region] += 1
        return super().read_memory(region, address, length)

    def _do_connect(self) -> Capabilities:
        self._request("connect")
        regions = tuple(MemoryRegion(name, self.size(name), True) for name in self.areas)
        buttons = self.buttons if Capability.INPUT in self.supported else ()
        return Capabilities(self.supported, regions, buttons)

    def _do_disconnect(self) -> None:
        self._request("disconnect")

    def _do_game_id(self) -> GameId:
        self._request("game_id")
        return GAME

    def _do_current_frame(self) -> Frame:
        self._request("current_frame")
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self._request("advance_frames")
        for _ in range(count):
            for name, move in self.moves.items():
                move(self.parts[name], bool(self.held))
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        self._request("set_speed")

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._request("read_memory")
        if region in self.unreadable:
            if self.unreadable[region] == 0:
                raise OSError(f"{region} can't be read")
            self.unreadable[region] -= 1
        self.reads[region] += 1
        return self.bytes_of(region)[address : address + length]

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._request("write_memory")
        for i, value in enumerate(data):
            at = address + i
            for part in self.areas[region]:
                if at < len(self.parts[part]):
                    self.parts[part][at] = value
                    break
                at -= len(self.parts[part])

    def _do_screen(self) -> ScreenImage:
        self._request("screen")
        return ScreenImage(1, 1, bytes([self.frame % 256, 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._request("set_buttons")
        self.held = pressed
        self.pressed.append(tuple(sorted(b.name for b in pressed)))

    def _do_save_state(self) -> StateHandle:
        self._request("save_state")
        self.made += 1
        handle = StateHandle(f"shown-{self.made}")
        self.states[handle.id] = self.snapshot()
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self._request("load_state")
        self.frame, parts = self.states[handle.id]
        for name, data in parts.items():
            self.parts[name][:] = data

    def _do_release_state(self, handle: StateHandle) -> None:
        self._request("release_state")
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self._request("power_on")
        self.frame = 0
        for name, data in self.start.items():
            self.parts[name][:] = data


# --- the world of AC 1 ---------------------------------------------------------------------------
#
# Small (32 bytes): bytes 0 to 19 count up every frame (byte i by i + 1), byte 24 counts up
# every frame a button is held, the rest never change: 21 bytes change between the moments,
# since find_views holds a button for every stretch.
# Large (84 bytes): 4 bytes of its own that count up, Small, 10 bytes that never change, Small
# again, 6 bytes of its own that count up. Small is at offsets 4 and 4 + 32 + 10 = 46.
# Changed in Large: 4 + 21 + 21 + 6 = 52; of those inside Small's two copies: 21 + 21 = 42.
# Unrelated (48 bytes, larger than Small): 30 bytes that count up by 3 times their place, its
# own; it shows nobody.

SMALL_BYTES = bytes(range(32))


def ac1(**kwargs: object) -> Shown:
    return Shown(
        {
            "Small": ["small"],
            "Large": ["head", "small", "gap", "small", "tail"],
            "Unrelated": ["other"],
        },
        {
            "small": SMALL_BYTES,
            "head": bytes([200, 201, 202, 203]),
            "gap": bytes(10),
            "tail": bytes([9] * 6),
            "other": bytes(range(100, 148)),
        },
        {
            "small": both(counting(1, 20), while_held(24)),
            "head": counting(5, 4),
            "tail": counting(7, 6),
            "other": counting(3, 30),
        },
        **kwargs,  # type: ignore[arg-type]
    )


AC1_VIEW = View("Large", (("Small", (4, 46)),), changed=52, covered=42)


def connected(game: Shown, frames: int = 5) -> Shown:
    game.connect()
    game.advance_frames(frames)  # not at frame 0: the game is put back where it was
    game.requests.clear()
    return game


def test_t1_the_large_area_shows_the_small_one_twice() -> None:
    """T1 (AC 1): the large area, both offsets, the exact changed and covered."""
    game = connected(ac1())
    assert game.size("Large") == 84
    views = find_views(game)
    assert views == (AC1_VIEW,)
    (view,) = views
    assert view.region == "Large"
    assert view.shows == (("Small", (4, 46)),)
    assert (view.changed, view.covered, view.unwatched) == (52, 42, 10)
    # neither the unrelated area nor the small one is a view
    assert not [v for v in views if v.region in ("Small", "Unrelated")]


def test_t1_moments_and_frames_as_asked() -> None:
    """T1 (AC 1): every area read whole at each of the moments, frames apart."""
    game = connected(ac1())
    assert find_views(game, moments=3, frames=4) == (AC1_VIEW,)
    assert game.reads == Counter({"Small": 3, "Large": 3, "Unrelated": 3})
    assert game.requests.count("advance_frames") == 2
    assert game.frame == 5  # back where it was


def test_t1_a_view_of_a_view_shows_only_the_area_that_isnt_one() -> None:
    """T1 (the rule): B shows A and C shows B: both are views of A's bytes; B is not an A."""
    game = connected(
        Shown(
            {"A": ["a"], "B": ["a", "pad"], "C": ["x", "a", "pad", "y"]},
            {"a": bytes(range(40)), "pad": bytes(8), "x": bytes([1, 2, 3]), "y": bytes([7])},
            {"a": counting(1, 20), "x": counting(2, 3)},
        )
    )
    assert find_views(game) == (
        View("B", (("A", (0,)),), changed=20, covered=20),
        View("C", (("A", (3,)),), changed=23, covered=20),
    )


def test_t1_a_view_of_two_areas() -> None:
    """T1 (the rule): one area that shows two others names both, covered counting both."""
    game = connected(
        Shown(
            {"A": ["a"], "B": ["b"], "Bus": ["b", "a", "own"]},
            {"a": bytes(range(20)), "b": bytes(range(50, 80)), "own": bytes(4)},
            {"a": counting(1, 16), "b": counting(3, 17), "own": counting(1, 4)},
        )
    )
    assert find_views(game) == (View("Bus", (("A", (30,)), ("B", (0,))), changed=37, covered=33),)


# --- T2 (AC 2): what is never proof -----------------------------------------------------------


def test_t2_an_area_that_never_changes_is_no_proof() -> None:
    game = connected(
        Shown(
            {"Still": ["still"], "Big": ["still", "noise", "still"]},
            {"still": bytes(range(1, 33)), "noise": bytes(16)},
            {"noise": counting(1, 16)},
        )
    )
    assert find_views(game) == ()


@pytest.mark.parametrize(("changing", "view"), [(MIN_CHANGING - 1, False), (MIN_CHANGING, True)])
def test_t2_an_area_proves_a_view_only_with_enough_changing_bytes(
    changing: int, view: bool
) -> None:
    """15 changing bytes prove nothing; 16 do."""
    assert MIN_CHANGING == 16
    game = connected(
        Shown(
            {"A": ["a"], "B": ["a", "own"]},
            {"a": bytes(range(32)), "own": bytes(2)},
            {"a": counting(1, changing)},
        )
    )
    expected = (View("B", (("A", (0,)),), changing, changing),) if view else ()
    assert find_views(game) == expected


def test_t2_a_chance_match_at_the_first_moment_is_no_view() -> None:
    """Large holds Small's bytes as they are at the first moment, but they don't follow it."""
    game = connected(
        Shown(
            {"Small": ["small"], "Large": ["copy", "rest"]},
            {"small": SMALL_BYTES, "copy": SMALL_BYTES, "rest": bytes(8)},
            {"small": counting(1, 20), "rest": counting(1, 8)},
        ),
        frames=1,
    )
    game.parts["copy"][:] = game.parts["small"]  # the same bytes now, and only now
    assert game.bytes_of("Large").startswith(game.bytes_of("Small"))
    assert find_views(game) == ()


def test_t2_an_area_equal_in_size_is_no_view() -> None:
    game = connected(
        Shown({"One": ["a"], "Two": ["a"]}, {"a": bytes(range(32))}, {"a": counting(1, 20)})
    )
    assert game.bytes_of("One") == game.bytes_of("Two")
    assert find_views(game) == ()


def test_t2_two_areas_equal_in_size_dont_show_each_other() -> None:
    """Found by the check thread: One and Two are the same bytes, equal in size, and Big shows
    them with bytes of its own. Neither of the two is a view of the other, so both are areas
    Big shows and Big is a view. If an area equal in size could show another, One and Two would
    each be a view of the other, neither could be shown, and Big would not be left out."""
    game = connected(
        Shown(
            {"One": ["a"], "Two": ["a"], "Big": ["a", "own"]},
            {"a": bytes(range(32)), "own": bytes(8)},
            {"a": counting(1, 20), "own": counting(1, 8)},
        )
    )
    assert find_views(game) == (
        View("Big", (("One", (0,)), ("Two", (0,))), changed=28, covered=20),
    )


# --- T3 (AC 3): an area that can't be read ----------------------------------------------------


@pytest.mark.parametrize("good_reads", [0, 3])
def test_t3_an_unreadable_area_is_skipped_and_the_rest_judged(good_reads: int) -> None:
    """Unreadable from the start, or from the fourth read on: neither shown nor a view."""
    game = ac1(unreadable={"Large": 10**6})
    game.areas["Broken"] = ("small", "head")  # would be a view of Small if it could be read
    game.unreadable = {"Broken": good_reads}
    connected(game)
    assert find_views(game) == (AC1_VIEW,)
    assert game.reads["Broken"] == good_reads
    assert game.reads["Large"] == 8


def test_t3_an_unreadable_small_area_shows_in_nothing() -> None:
    game = connected(ac1(unreadable={"Small": 0}))
    assert find_views(game) == ()
    assert game.reads["Small"] == 0
    assert game.reads["Large"] == game.reads["Unrelated"] == 8


# --- T4 (AC 4): the game put back, nothing written ----------------------------------------------

ALLOWED = {
    "read_memory",
    "advance_frames",
    "current_frame",
    "set_buttons",
    "save_state",
    "load_state",
    "release_state",
}


def test_t4_the_game_is_put_back_with_nothing_held_and_nothing_written() -> None:
    game = connected(ac1())
    game.set_buttons([Button("B")])
    before = game.snapshot()
    game.requests.clear()
    game.pressed.clear()
    assert find_views(game) == (AC1_VIEW,)
    assert game.snapshot() == before  # the same frame, every byte the same
    assert game.held == frozenset()
    assert game.write_log.is_clean
    assert set(game.requests) <= ALLOWED
    counts = Counter(game.requests)
    assert (counts["save_state"], counts["load_state"], counts["release_state"]) == (1, 1, 1)
    assert game.states == {}  # the state it made is released
    # a different button for each stretch, the pad's in order, round and round; then let go
    assert game.pressed == [("A",), ("B",), ("A",), ("B",), ("A",), ("B",), ("A",), ()]
    assert counts["advance_frames"] == 7
    assert game.reads == Counter({"Small": 8, "Large": 8, "Unrelated": 8})


def test_t4_without_buttons_nothing_is_held() -> None:
    """An emulator that can't press buttons: the stretches are played with none held."""
    game = connected(ac1(without=frozenset({Capability.INPUT})))
    # Small's byte 24 changes only while a button is held: 20 bytes change, not 21
    assert find_views(game) == (View("Large", (("Small", (4, 46)),), changed=50, covered=40),)
    assert "set_buttons" not in game.requests
    assert game.frame == 5


@pytest.mark.parametrize("failing", ["advance_frames", "set_buttons"])
def test_t4_a_failing_emulator_leaves_the_game_put_back_and_the_error_reaches_the_caller(
    failing: str,
) -> None:
    game = connected(ac1())
    before = game.snapshot()
    game.fail = {failing: 2}  # the third one fails
    with pytest.raises(AdapterError, match=f"the emulator failed at {failing}"):
        find_views(game)
    assert game.snapshot() == before
    assert game.held == frozenset()
    assert game.states == {}
    counts = Counter(game.requests)
    assert (counts["save_state"], counts["load_state"], counts["release_state"]) == (1, 1, 1)
    assert game.write_log.is_clean
    assert set(game.requests) <= ALLOWED


def test_t4_a_failing_load_when_putting_back_is_raised_and_the_state_released() -> None:
    game = connected(ac1())
    game.fail = {"load_state": 0}
    with pytest.raises(AdapterError, match="the emulator failed at load_state"):
        find_views(game)
    assert game.states == {}
    assert game.held == frozenset()


def test_t4_a_failure_while_putting_back_doesnt_hide_the_first() -> None:
    game = connected(ac1())
    game.fail = {"advance_frames": 1, "load_state": 0}
    with pytest.raises(AdapterError, match="the emulator failed at advance_frames"):
        find_views(game)
    assert game.states == {}


@pytest.mark.parametrize(
    ("moments", "frames"),
    [(1, 10), (0, 10), (True, 10), (2.0, 10), ("8", 10), (8, 0), (8, -1), (8, False), (8, 1.5)],
)
def test_bad_arguments_are_refused_before_anything_is_asked(
    moments: object, frames: object
) -> None:
    game = connected(ac1())
    with pytest.raises(InvalidValueError):
        find_views(game, moments=moments, frames=frames)  # type: ignore[arg-type]
    assert game.requests == []
    with pytest.raises(InvalidValueError):
        find_views("emulator")  # type: ignore[arg-type]


def test_capabilities_it_needs() -> None:
    for missing in (Capability.SAVE_STATES, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        game = ac1(without=frozenset({missing}))
        if missing is Capability.READ_MEMORY:
            game.areas = {}
        game.connect()
        game.requests.clear()
        with pytest.raises(CapabilityError):
            find_views(game)
        assert game.requests == []


@pytest.mark.parametrize(
    "bad",
    [
        {"shows": ()},
        {"shows": (("Large", (1,)),)},
        {"shows": (("Small", ()),)},
        {"shows": (("Small", (-1,)),)},
        {"changed": -1},
        {"covered": 60},
        {"region": ""},
    ],
)
def test_a_view_is_checked(bad: Mapping[str, object]) -> None:
    parts: dict[str, object] = {
        "region": "Large",
        "shows": (("Small", (4, 46)),),
        "changed": 52,
        "covered": 42,
    }
    parts.update(bad)
    with pytest.raises(InvalidValueError):
        View(**parts)  # type: ignore[arg-type]


# --- T11: at the user's sizes ------------------------------------------------------------------


def test_t11_a_65536_byte_area_showing_a_2048_byte_one_four_times_takes_under_a_second() -> None:
    rng = random.Random(704)
    fill = [bytes(rng.randrange(256) for _ in range(n)) for n in (11468, 11468, 11468, 11468)]
    last = 65536 - 4 * 2048 - sum(len(f) for f in fill)
    game = connected(
        Shown(
            {
                "RAM": ["ram"],
                "Bus": ["f0", "ram", "f1", "ram", "f2", "ram", "f3", "ram", "f4"],
            },
            {
                "ram": bytes(rng.randrange(256) for _ in range(2048)),
                "f0": fill[0],
                "f1": fill[1],
                "f2": fill[2],
                "f3": fill[3],
                "f4": bytes(rng.randrange(256) for _ in range(last)),
            },
            {"ram": counting(1, 64)},
        )
    )
    assert game.size("Bus") == 65536
    began = time.perf_counter()
    views = find_views(game)
    took = time.perf_counter() - began
    offsets = (11468, 11468 * 2 + 2048, 11468 * 3 + 2048 * 2, 11468 * 4 + 2048 * 3)
    assert views == (View("Bus", (("RAM", offsets),), changed=4 * 64, covered=4 * 64),)
    assert took < 1.0, took


# --- T7 (AC 7): the demonstration leaves the view out before it learns the controls ------------

SMALL_DEMO = DemoSettings(
    explore_frames=60, limit_frames=20, reach_frames=60, attempt_frames=60, tries=1
)
AC1_CLAIM = (
    "Large shows Small (2 times): left out, so each byte is watched once; 10 changing bytes of "
    "it are in no other area and are no longer watched"
)


class EnoughError(Exception):
    """Raised by a test to stop the demonstration once step 2 is said."""


def test_t7_the_view_is_left_out_before_the_controls_are_learned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game = ac1()
    texts: list[str] = []
    said: list[str] = []
    books: list[Notebook] = []
    at_controls: list[tuple[tuple[str, ...], tuple[str, ...], int]] = []

    def learning(adapter: EmulatorAdapter, **kwargs: object) -> object:
        regions = tuple(r.name for r in adapter.capabilities.regions)
        at_controls.append((adapter.left_out, regions, game.asked["Large"]))
        return learn_controls(adapter, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(demonstration, "learn_controls", learning)

    def look(book: Notebook) -> None:
        books.append(book)
        if len(said) == 2:
            raise EnoughError

    with pytest.raises(EnoughError):
        demonstrate(game, settings=SMALL_DEMO, now=texts.append, say=said.append, look=look)
    # said just after the way in was found, just before the controls are learned
    i = texts.index(NOW_VIEWS)
    assert texts[i - 1] == NOW_WAY_IN
    assert texts[i + 1] == NOW_CONTROLS
    assert NOW_VIEWS == "step 2 of 7: finding memory areas that show others"
    # left out before the controls are learned: they see only the remaining areas
    (seen,) = at_controls
    assert seen[:2] == (("Large",), ("Small", "Unrelated"))
    assert game.left_out == ("Large",)
    # every later read of the lab is of the remaining areas only
    assert game.asked["Large"] == seen[2] > 0
    assert game.reads["Large"] == seen[2]
    assert game.asked["Small"] > 8
    assert game.asked["Unrelated"] > 8
    # the step line, after the way-in line, and the finding
    step = said[1].splitlines()
    assert step[0].startswith("2. Map lives, health, position and progress: ")
    assert step[2] == f"   {AC1_CLAIM}"
    assert "button(s) to reach play" in step[1] or "play was not found" in step[1]
    finding = books[-1].get(VIEWS)
    assert finding is not None
    assert finding.claim == AC1_CLAIM
    logged = [r.getMessage() for r in caplog.records if VIEWS in r.getMessage().lower()]
    assert logged == [f"Memory areas that show others: {AC1_CLAIM}"]


def test_t7_a_view_that_would_leave_nothing_is_not_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check the rule makes needless: if every area would be left out, none is."""
    game = ac1()
    said: list[str] = []
    every: Callable[..., tuple[View, ...]] = lambda adapter, **_: tuple(  # noqa: E731
        View(r.name, (("elsewhere", (0,)),), 1, 0) for r in adapter.capabilities.regions
    )
    monkeypatch.setattr(demonstration, "find_views", every)

    def look(book: Notebook) -> None:
        if len(said) == 2:
            assert book.get(VIEWS) is None
            raise EnoughError

    with pytest.raises(EnoughError):
        demonstrate(game, settings=SMALL_DEMO, say=said.append, look=look)
    assert game.left_out == ()
    assert said[1].splitlines()[2] == f"   {demonstration.ALL_VIEWS}"
