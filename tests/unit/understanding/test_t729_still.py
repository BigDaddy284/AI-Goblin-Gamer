"""T-729 Part E: a press that makes the game stand still is not an escape (E1, E2).

The scripted emulator here holds no fact of any game. Health (byte 0) goes down every 40
frames of the game's own time; 24 bytes (1 to 24) count every frame of it, and byte 25 holds
the game's time. Holding Pause stops the game's time: nothing in memory changes. Holding Dodge
sets byte 26 to 1, and a hit then misses. Holding Other does nothing.
"""

from __future__ import annotations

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
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding, Notebook
from ai_goblin_gamer.understanding.escapes import ESCAPES, escaped, measure_escapes
from ai_goblin_gamer.understanding.measuring import (
    STILL_FRAMES,
    STILL_SHARE,
    Watched,
    run_lab_test,
)

GAME = GameId("TEST", "crc32", "00000e29")
HEALTH = "RAM 0x0000"
PAUSE, DODGE, OTHER = Button("Pause"), Button("Dodge"), Button("Other")
EVERY = 40  # frames of the game's own time between hits


class Hazard(EmulatorAdapter):
    def __init__(self, *, frozen: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(32)
        self.ram[0] = 9
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, int]] = {}
        self.made = 0
        self.time = 0  # the game's own time
        self.frozen = frozen  # nothing in memory changes but health

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 32, True),), (PAUSE, DODGE, OTHER)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if PAUSE in self.held:
                continue  # the game's time stands still
            ram = self.ram
            self.time += 1
            ram[26] = 1 if DODGE in self.held else 0
            if not self.frozen:
                ram[25] = self.time % 256
                for address in range(1, 25):
                    ram[address] = (ram[address] + address) % 256
            if self.time % EVERY == 0 and ram[26] == 0:
                ram[0] = max(ram[0] - 1, 0)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        raise AssertionError("measuring never writes")

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.time)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.time = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def health_named() -> Notebook:
    book = Notebook(GAME)
    place = {"named": HEALTH, "region": "RAM", "address": 0, "size": 1, "order": None}
    book.record(
        Finding(
            "role: health",
            f"{HEALTH} is health",
            Confidence.HIGH,
            (Evidence(EvidenceKind.EXPERIMENT, "named", trials=2, details=place),),
        )
    )
    return book


def connected(**kwargs: bool) -> Hazard:
    game = Hazard(**kwargs)
    game.connect()
    return game


PLAY = [frozenset[Button]()] * 100  # two hits: at 40 and 80 frames


def test_e1_a_pause_is_not_counted_as_getting_out_and_dodging_is() -> None:
    game, book = connected(), health_named()
    start = game.save_state()
    found = measure_escapes(game, book, start, [PLAY])
    assert found.test is not None
    assert found.moments == 2
    pause = found.test.result("hold Pause")
    dodge = found.test.result("hold Dodge")
    nothing = found.test.result("nothing")
    other = found.test.result("hold Other")
    # Over the last 10 frames: doing nothing changes 25 bytes (24 counting, the time).
    assert [(m.changing, m.changing_idle, m.stood_still) for m in nothing.moments] == [
        (25, 25, False)
    ] * 2
    assert [(m.changing, m.changing_idle, m.stood_still) for m in pause.moments] == [
        (0, 25, True)
    ] * 2
    assert [(m.changing, m.changing_idle, m.stood_still) for m in dodge.moments] == [
        (25, 25, False)
    ] * 2
    assert [m.went_down for m in pause.moments] == [False, False]  # health held: frozen
    assert (escaped(nothing), escaped(pause), escaped(dodge), escaped(other)) == (0, 0, 2, 0)
    claims = {f.subject: f.claim for f in found.findings}
    assert claims[f"{ESCAPES}hold Pause"] == (
        "from 2 moments 15 frames before a hit, hold Pause got out of it 0 of 2 times (0%), "
        "out meaning health didn't go down within 25 frames (2 moments where the game stood "
        "still not counted)"
    )
    assert claims[f"{ESCAPES}hold Dodge"] == (
        "from 2 moments 15 frames before a hit, hold Dodge got out of it 2 of 2 times (100%), "
        "out meaning health didn't go down within 25 frames"
    )
    pause_finding = book.get(f"{ESCAPES}hold Pause")
    assert pause_finding is not None
    first = pause_finding.evidence[0]
    assert first.summary.endswith(
        f"{HEALTH} went from 9 to 9 and never went down; the game stood still (0 bytes changing "
        "against 25 with nothing held): not counted as getting out"
    )
    assert first.details["escaped"] is False
    assert first.details["stood_still"] is True
    assert (first.details["changing"], first.details["changing_idle"]) == (0, 25)
    dodge_finding = book.get(f"{ESCAPES}hold Dodge")
    assert dodge_finding is not None
    assert "stood_still" not in dodge_finding.evidence[0].details
    assert found.lines() == (
        "what gets out of a hit, from 2 moment(s) 15 frames before one: nothing 0 of 2, "
        "hold Pause 0 of 2, hold Dodge 2 of 2, hold Other 0 of 2",
    )
    assert (STILL_FRAMES, STILL_SHARE) == (10, 0.25)


def actions() -> dict[str, list[frozenset[Button]]]:
    return {
        "nothing": [frozenset()] * 25,
        "hold Pause": [frozenset({PAUSE})] * 25,
        "hold Dodge": [frozenset({DODGE})] * 25,
    }


def moments(game: Hazard) -> list[StateHandle]:
    game.advance_frames(25)
    first = game.save_state()
    game.advance_frames(40)
    return [first, game.save_state()]


WATCHED = Watched(HEALTH, "RAM", 0)


def test_e2_without_still_results_are_as_before_and_nothing_is_marked() -> None:
    game = connected()
    at = moments(game)
    plain = run_lab_test(game, Notebook(GAME), WATCHED, at, actions())
    looked = run_lab_test(game, Notebook(GAME), WATCHED, at, actions(), still=True)
    for result in plain.results:
        assert all(
            (m.stood_still, m.changing, m.changing_idle) == (False, None, None)
            for m in result.moments
        )
    # Asked to look, the same results but for the marks and counts.
    assert [
        [replace(m, stood_still=False, changing=None, changing_idle=None) for m in r.moments]
        for r in looked.results
    ] == [list(r.moments) for r in plain.results]
    assert [m.stood_still for m in looked.result("hold Pause").moments] == [True, True]


def test_e2_doing_nothing_is_never_marked_and_without_change_nothing_is() -> None:
    game = connected(frozen=True)  # nothing in memory changes but health, at the hit
    at = moments(game)
    looked = run_lab_test(game, Notebook(GAME), WATCHED, at, actions(), still=True)
    # Doing nothing changes no byte over the last 10 frames: nothing is marked, not even
    # the pause, which changes none either.
    for result in looked.results:
        assert [(m.changing, m.changing_idle, m.stood_still) for m in result.moments] == [
            (0, 0, False)
        ] * 2, result.action
    # Doing nothing itself is never marked, however few bytes it changes against itself.
    normal = connected()
    marks = run_lab_test(normal, Notebook(GAME), WATCHED, moments(normal), actions(), still=True)
    assert [m.stood_still for m in marks.result("nothing").moments] == [False, False]


def test_e2_doing_nothing_measured_once_per_moment_when_it_isnt_an_action() -> None:
    """Without a "nothing" action, doing nothing is played once for each moment."""
    game = connected()
    at = moments(game)
    plays: list[int] = []
    real = game._do_advance_frames

    def counting(count: int) -> None:
        plays.append(count)
        real(count)

    game._do_advance_frames = counting  # type: ignore[method-assign]
    only = {"hold Pause": [frozenset({PAUSE})] * 25}
    looked = run_lab_test(game, Notebook(GAME), WATCHED, at, only, still=True)
    assert [m.changing_idle for m in looked.result("hold Pause").moments] == [25, 25]
    # 2 moments x (2 plays of the action + 1 of doing nothing) x 25 frames.
    assert sum(plays) == 2 * 3 * 25


def test_e2_still_must_be_true_or_false() -> None:
    game = connected()
    with pytest.raises(InvalidValueError, match="still must be True or False"):
        run_lab_test(game, Notebook(GAME), WATCHED, moments(game), actions(), still=1)  # type: ignore[arg-type]
