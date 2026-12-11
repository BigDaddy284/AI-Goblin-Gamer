"""T-748d5 AC 9: step 2 runs the setback finder after learning what buttons do together and
before the exploring plays, with the lab's own moves (no stop button, no button that takes
control away), says its line, and is done when the setback value is confirmed even where lives
is not named.

The game here is scripted in the test; nothing in it is any real game's.
"""

from __future__ import annotations

from typing import Any

import pytest
from hand_over import bring_to_play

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
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import (
    NOW_SETBACK,
    NOW_TOGETHER,
    SETBACK_NOT_LOOKED,
    DemoSettings,
    demonstrate,
)
from ai_goblin_gamer.understanding import (
    AWAY_BUTTONS,
    FIND_ROUNDS,
    SETBACK,
    STOP_BUTTONS,
    Confidence,
    Notebook,
    Role,
)

GAME = GameId("TEST", "crc32", "0748d5de")
# In the emulator's order: Select before the others, Right before Left.
BUTTONS = tuple(Button(n) for n in ("Select", "Right", "Left", "A", "B", "Start"))
SELECT, RIGHT, LEFT, A, B, START = BUTTONS
# The bytes: the place Right and Left steer, a clock, the count that falls when caught, the
# frames left away after being caught, the frames left on the menu Start opens.
X, CLOCK, COUNT, CAUGHT_LEFT, MENU_LEFT = range(5)
AWAY_FRAMES = 150
START_X = 100
WALL = 30
MENU_FRAMES = 200
ROUNDS = (3_000,)
SETTINGS = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=ROUNDS,
)


class Trap(EmulatorAdapter):
    """In play from power-on. Right raises ``X`` and Left lowers it, one a frame, while in
    control; the clock runs always, but nothing at all moves while Select is held (it stops the
    game). A press of Start opens a menu for ``MENU_FRAMES`` frames where the pad steers
    nothing (it takes control away). With ``danger``, ``X`` reaching ``WALL`` from its start
    either way catches the character: ``COUNT`` falls by one, ``X`` goes back to its start and
    the pad steers nothing for ``AWAY_FRAMES`` frames. Doing nothing avoids it."""

    def __init__(self, *, danger: bool = True) -> None:
        super().__init__()
        self.danger = danger
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.was: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
        self.made = 0
        self.writes = 0
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[X], self.ram[COUNT] = START_X, 9
        self.frame = 0
        self.was = frozenset()

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_power_on(self) -> None:
        self._reset()

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram, held = self.ram, self.held
        pressed = held - self.was
        self.was = held
        if SELECT in held:
            return
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        if ram[MENU_LEFT]:
            ram[MENU_LEFT] -= 1
            return
        if ram[CAUGHT_LEFT]:
            ram[CAUGHT_LEFT] -= 1
            return
        if START in pressed:
            ram[MENU_LEFT] = MENU_FRAMES
            return
        ram[X] = min(max(ram[X] + (RIGHT in held) - (LEFT in held), 0), 250)
        if self.danger and abs(ram[X] - START_X) >= WALL:
            ram[COUNT] = (ram[COUNT] - 1) % 256
            ram[X] = START_X
            ram[CAUGHT_LEFT] = AWAY_FRAMES

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.was)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.was = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


class EnoughError(Exception):
    """The test has seen what it came for: step 2 was said."""


class Seen:
    def __init__(self) -> None:
        self.order: list[str] = []
        self.finder: list[dict[str, Any]] = []
        self.nows: list[str] = []


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> Seen:
    found = Seen()
    find, together, explore = (
        getattr(demonstration, "find_setback"),  # noqa: B009 (not exported)
        getattr(demonstration, "learn_together"),  # noqa: B009
        getattr(demonstration, "explore_inputs"),  # noqa: B009
    )

    def find_spy(adapter: Any, opposed: Any, moves: Any, **options: Any) -> Any:
        found.order.append("find_setback")
        found.finder.append({"opposed": opposed, "moves": moves, **options})
        return find(adapter, opposed, moves, **options)

    def together_spy(*args: Any, **options: Any) -> Any:
        found.order.append("learn_together")
        return together(*args, **options)

    def explore_spy(*args: Any, **options: Any) -> Any:
        found.order.append("explore_inputs")
        return explore(*args, **options)

    monkeypatch.setattr(demonstration, "find_setback", find_spy)
    monkeypatch.setattr(demonstration, "learn_together", together_spy)
    monkeypatch.setattr(demonstration, "explore_inputs", explore_spy)
    return found


def through_step_2(
    game: Trap, seen: Seen, settings: DemoSettings = SETTINGS
) -> tuple[Any, Notebook]:
    said: list[str] = []
    books: list[Notebook] = []

    def look(book: Notebook) -> None:
        books.append(book)
        if len(said) == 2:
            raise EnoughError

    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstrate(game, settings=settings, say=said.append, look=look, now=seen.nows.append)
    return said[1], books[-1]


def setback_line(text: str) -> str:
    (line,) = [line for line in text.splitlines() if "what goes down at a setback" in line]
    return line.strip()


def test_ac9_the_finder_in_step_2_its_line_moves_order_and_rounds(seen: Seen) -> None:
    game = Trap()
    text, book = through_step_2(game, seen)
    # the lab found Select stops the game and Start takes control away
    stop = book.get(STOP_BUTTONS)
    away = book.get(AWAY_BUTTONS)
    assert stop is not None
    assert away is not None
    assert "Select" in stop.claim
    assert "Start takes control away" in away.claim
    # the finder: after "together", before the exploring plays, once
    assert seen.order.index("find_setback") > seen.order.index("learn_together")
    assert seen.order.index("find_setback") < seen.order.index("explore_inputs")
    assert seen.order.count("find_setback") == 1
    (asked,) = seen.finder
    assert asked["rounds"] == ROUNDS  # the settings' rounds passed on
    moves = asked["moves"]
    assert () in moves
    for move in moves:
        assert SELECT not in move
        assert START not in move
        assert list(move) == sorted(move, key=BUTTONS.index)  # the emulator's order
    assert (RIGHT,) in moves
    assert (LEFT,) in moves
    assert (A,) in moves
    assert (B,) in moves
    assert any(len(m) == 2 for m in moves)
    # the finding and the line: found, confirmed
    finding = book.get(SETBACK)
    assert finding is not None
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim.startswith("RAM 0x0002 goes down at a setback: in a long play of 3,000")
    assert setback_line(text) == (
        f"what goes down at a setback: {finding.claim} [confirmed, 2 pieces of evidence]"
    )
    # after the buttons' lines, before lives
    lines = [line.strip() for line in text.splitlines()[1:]]
    at = lines.index(setback_line(text))
    assert lines[at - 1].startswith("buttons that take control away: ")
    assert lines[at + 1].startswith("lives: ")
    # what the lab is doing right now, in order, around the finder
    start = seen.nows.index(NOW_SETBACK)
    assert seen.nows[start - 1] == NOW_TOGETHER
    finder = [n for n in seen.nows if n.startswith(NOW_SETBACK)]
    assert finder[0] == NOW_SETBACK
    assert finder[1] == f"{NOW_SETBACK}: long play 1 of 1: 3,000 frames"
    assert finder[2].startswith(f"{NOW_SETBACK}: long play 1 of 1: 3,000 of 3,000 frames, ")
    assert finder[3].startswith(f"{NOW_SETBACK}: proving RAM 0x0002 (fell at ")
    assert len(finder) == 4
    assert seen.nows[start + len(finder)].startswith("step 2 of 7: playing to explore, play 1")
    assert game.writes == 0


def test_ac9_step_2_done_by_the_setback_where_lives_is_not_named(
    seen: Seen, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demonstration, "map_game", lambda *a, **k: None)  # nothing named
    text, book = through_step_2(Trap(), seen)
    lives = book.get(Role.LIVES.subject)
    assert lives is None or lives.confidence is Confidence.UNKNOWN  # not named
    assert "\n   lives: not found: no value seen to be lives [unknown, " in text
    setback = book.get(SETBACK)
    assert setback is not None
    assert setback.confidence is Confidence.CONFIRMED
    assert text.splitlines()[0].endswith(": done")


def test_ac9_not_done_with_neither(seen: Seen, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demonstration, "map_game", lambda *a, **k: None)
    text, book = through_step_2(Trap(danger=False), seen)
    lives = book.get(Role.LIVES.subject)
    assert lives is None or lives.confidence is Confidence.UNKNOWN  # not named
    setback = book.get(SETBACK)
    assert setback is not None
    assert setback.confidence is Confidence.UNKNOWN
    assert setback_line(text) == (
        "what goes down at a setback: not found: the lab never lost control in 3,000 frames of "
        "play [unknown, 1 piece of evidence]"
    )
    assert text.splitlines()[0].endswith(": not done")


def test_ac9_no_sign_of_play_says_not_looked_for(
    seen: Seen, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demonstration, "play_sign", lambda book: ())
    text, book = through_step_2(Trap(), seen)
    assert setback_line(text) == SETBACK_NOT_LOOKED
    assert SETBACK_NOT_LOOKED == "what goes down at a setback: not looked for (no sign of play)"
    assert book.get(SETBACK) is None


def test_ac9_the_settings_field() -> None:
    assert DemoSettings().setback_rounds == FIND_ROUNDS
    assert DemoSettings(setback_rounds=(5, 7)).setback_rounds == (5, 7)
    for bad in ((), (0,), (5, 0), (1.5,), (True,), [5], 5, "5", None):
        with pytest.raises(InvalidValueError):
            DemoSettings(setback_rounds=bad)  # type: ignore[arg-type]
