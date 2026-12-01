"""Measurements and lab tests, against a scripted game defined here.

The game: a hazard comes every 20 frames (when the timer reaches 10, 30, 50...) and takes one
health unless Down is held. Right moves the position. Pressing A (the frame it goes down)
hits the enemy for 2, but only from position 5 or more.
"""

from __future__ import annotations

import random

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
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    Watched,
    run_lab_test,
    watch_role,
    watched_at,
)

GAME = GameId("TEST", "crc32", "00000507")
HEALTH, POS, ENEMY, TIMER = range(4)
DOWN, RIGHT, A = Button("Down"), Button("Right"), Button("A")


class Scripted(EmulatorAdapter):
    def __init__(self, capabilities: frozenset[Capability] = frozenset(Capability)) -> None:
        super().__init__()
        self.supported = capabilities
        self.ram = bytearray(16)
        self.ram[HEALTH], self.ram[ENEMY] = 9, 20
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.was_held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, frozenset[Button]]] = {}
        self.noise: random.Random | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            self.supported, (MemoryRegion("RAM", 16, writable=True),), (DOWN, RIGHT, A)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            ram[TIMER] = (ram[TIMER] + 1) % 240
            ram[POS] = min(ram[POS] + (RIGHT in self.held), 255)
            if ram[TIMER] % 20 == 10 and DOWN not in self.held:
                ram[HEALTH] = max(ram[HEALTH] - 1, 0)
            if A in self.held and A not in self.was_held and ram[POS] >= 5:
                ram[ENEMY] = max(ram[ENEMY] - 2, 0)
            if self.noise is not None and self.noise.random() < 0.5:
                ram[HEALTH] = max(ram[HEALTH] - 1, 0)
            self.was_held = self.held
            self.frame += 1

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
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.was_held)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.was_held = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[HEALTH], self.ram[ENEMY] = 9, 20
        self.frame = 0


HEALTH_VALUE = Watched("RAM 0x0000", "RAM", HEALTH)
ENEMY_VALUE = Watched("RAM 0x0002", "RAM", ENEMY)


def connected(capabilities: frozenset[Capability] = frozenset(Capability)) -> Scripted:
    game = Scripted(capabilities)
    game.connect()
    game.power_on()
    return game


def moments(game: Scripted, gaps: list[int], buttons: tuple[Button, ...] = ()) -> list[StateHandle]:
    """Save a moment after each gap of frames, holding Down so no health is lost on the way."""
    saved = []
    for gap in gaps:
        game.set_buttons((DOWN, *buttons))
        game.advance_frames(gap)
        game.set_buttons(())
        saved.append(game.save_state())
    return saved


def test_dodging_compared_with_doing_nothing() -> None:
    game = connected()
    here = moments(game, [1, 5, 7, 18])
    notebook = Notebook(GAME)
    test = run_lab_test(
        game,
        notebook,
        HEALTH_VALUE,
        here,
        {"nothing": [()] * 20, "hold Down": [(DOWN,)] * 20},
        question="does holding Down get out of the hazard?",
    )
    nothing, down = test.result("nothing"), test.result("hold Down")
    assert nothing.changes == (-1, -1, -1, -1)
    assert nothing.times_down == 4
    assert down.changes == (0, 0, 0, 0)
    assert down.times_down == 0
    assert test.lines() == (
        "lab test: does holding Down get out of the hazard?",
        "nothing: changed by -1 to -1; went down 4 of 4, up 0 of 4",
        "hold Down: changed by 0 to 0; went down 0 of 4, up 0 of 4",
    )
    found = notebook.get("measured: nothing on RAM 0x0000")
    assert found is not None
    assert found == nothing.finding
    assert found.confidence is Confidence.CONFIRMED
    assert found.claim.startswith(
        "from 4 moments, nothing changed RAM 0x0000 by -1 to -1 (average -1); "
        "it went down 4 of 4 times and up 0 of 4; it first changed after "
    )
    assert len(found.evidence) == 4
    assert all(e.kind is EvidenceKind.EXPERIMENT and e.trials == 2 for e in found.evidence)
    assert [e.state for e in found.evidence] == [m.id for m in here]
    assert not any(e.with_cheats for e in found.evidence)
    calm = notebook.get("measured: hold Down on RAM 0x0000")
    assert calm is not None
    assert calm.claim.endswith("it never changed within 20 frames")


def test_the_first_change_is_timed_from_each_moment() -> None:
    game = connected()
    here = moments(game, [1, 4])  # timers 1 and 5: the hazard comes 9 and 5 frames later
    test = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, here, {"nothing": [()] * 12})
    result = test.result("nothing")
    assert [m.first_change for m in result.moments] == [9, 5]
    assert [m.before for m in result.moments] == [9, 9]
    assert [m.after for m in result.moments] == [8, 8]
    details = result.finding.evidence[0].details  # type: ignore[union-attr]
    assert details["first_change"] == 9
    assert details["check"] == "measure"
    assert details["frames"] == 12
    assert "it first changed after 5 frame(s)" in result.finding.claim  # type: ignore[union-attr]


def test_an_attacks_damage_depends_on_how_close() -> None:
    game = connected()
    far = moments(game, [1])
    near = moments(game, [6], (RIGHT,))  # position 6
    tap = [(A,), (), (), ()]
    test = run_lab_test(game, Notebook(GAME), ENEMY_VALUE, far + near, {"tap A": tap}, follow=2)
    result = test.result("tap A")
    assert result.changes == (0, -2)
    assert result.frames == 6
    assert result.finding is not None
    assert "by -2 to 0 (average -1)" in result.finding.claim


def test_one_moment_is_high_not_confirmed() -> None:
    game = connected()
    test = run_lab_test(
        game, Notebook(GAME), HEALTH_VALUE, moments(game, [2]), {"nothing": [()] * 20}
    )
    finding = test.result("nothing").finding
    assert finding is not None
    assert finding.confidence is Confidence.HIGH
    assert finding.claim.startswith("from 1 moment, ")


def test_unsteady_moments_are_left_out() -> None:
    game = connected()
    here = moments(game, [1, 3])
    game.noise = random.Random(5)
    notebook = Notebook(GAME)
    test = run_lab_test(game, notebook, HEALTH_VALUE, here, {"nothing": [()] * 20})
    result = test.result("nothing")
    assert not result.measured
    assert result.unsteady == tuple(m.id for m in here)
    assert result.finding is None
    assert len(notebook) == 0  # nothing is recorded from plays that disagree
    assert test.lines()[1] == (
        "nothing: couldn't be measured (every moment played differently twice)"
    )


def test_steady_moments_still_count_beside_unsteady_ones() -> None:
    game = connected()
    here = moments(game, [1, 3])

    class Once(random.Random):
        """Noise only during the second moment's first play (each play is 20 frames)."""

        calls = 0

        def random(self) -> float:
            self.calls += 1
            return 0.0 if 45 <= self.calls <= 50 else 1.0

    game.noise = Once()
    result = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, here, {"nothing": [()] * 20})
    nothing = result.result("nothing")
    assert len(nothing.moments) == 1
    assert nothing.unsteady == (here[1].id,)
    assert nothing.summary().endswith("; 1 unsteady moment(s) left out")


def test_a_moment_with_writes_on_the_way_is_marked_with_cheats() -> None:
    game = connected()
    clean = moments(game, [1])
    game.write_memory("RAM", ENEMY, b"\x01", source="test")
    dirty = game.save_state()
    test = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, [*clean, dirty], {"wait": [()] * 3})
    assert [m.with_cheats for m in test.result("wait").moments] == [False, True]
    finding = test.result("wait").finding
    assert finding is not None
    assert [e.with_cheats for e in finding.evidence] == [False, True]


def test_the_lab_test_writes_nothing_and_puts_the_game_back() -> None:
    game = connected()
    here = moments(game, [1, 9])
    game.set_buttons((RIGHT,))
    game.advance_frames(33)
    frame, ram, writes = game.current_frame(), bytes(game.ram), len(game.write_log)
    run_lab_test(game, Notebook(GAME), HEALTH_VALUE, here, {"nothing": [()] * 20})
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert len(game.write_log) == writes


def test_watch_role() -> None:
    notebook = Notebook(GAME)
    assert watch_role(notebook, Role.HEALTH) is None
    details = {"region": "RAM", "address": HEALTH, "size": 1, "order": None}
    named = {**details, "named": "RAM 0x0000", "role": Role.HEALTH.value}
    evidence = (Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=named),)
    notebook.record(
        Finding(Role.HEALTH.subject, "RAM 0x0000 is health", Confidence.MEDIUM, evidence)
    )
    assert watch_role(notebook, Role.HEALTH) == HEALTH_VALUE
    notebook.record(Finding(Role.HEALTH.subject, "maybe", Confidence.GUESS, evidence))
    assert watch_role(notebook, Role.HEALTH) is None
    with pytest.raises(InvalidValueError):
        watch_role("notebook", Role.HEALTH)  # type: ignore[arg-type]
    assert watched_at("x", {"region": "RAM", "address": 3, "order": "big", "size": 2}) == Watched(
        "x", "RAM", 3, 2, "big"
    )
    with pytest.raises(InvalidValueError, match="doesn't say where"):
        watched_at("x", {"address": 3})


@pytest.mark.parametrize(
    "bad",
    [
        {"subject": ""},
        {"region": " "},
        {"address": -1},
        {"address": True},
        {"size": 0},
        {"order": "middle"},
    ],
)
def test_bad_watched_values_refused(bad: dict[str, object]) -> None:
    fields: dict[str, object] = {"subject": "s", "region": "RAM", "address": 0, **bad}
    with pytest.raises(InvalidValueError):
        Watched(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [
        {"notebook": "notebook"},
        {"notebook": Notebook(GameId("TEST", "crc32", "99999999"))},
        {"watched": "health"},
        {"watched": Watched("far", "RAM", 15, 2)},
        {"watched": Watched("elsewhere", "VRAM", 0)},
        {"moments": []},
        {"moments": ["s0"]},
        {"actions": {}},
        {"actions": [("nothing", [()])]},
        {"actions": {"": [()]}},
        {"actions": {"empty": []}},
        {"actions": {"text": "Down"}},
        {"actions": {"one button": [DOWN]}},
        {"actions": {"names": [("Down",)]}},
        {"follow": -1},
        {"follow": 1.5},
        {"question": " "},
    ],
)
def test_bad_lab_tests_refused(change: dict[str, object]) -> None:
    game = connected()
    arguments: dict[str, object] = {
        "adapter": game,
        "notebook": Notebook(GAME),
        "watched": HEALTH_VALUE,
        "moments": moments(game, [1]),
        "actions": {"nothing": [()] * 3},
        **change,
    }
    frame = game.current_frame()
    with pytest.raises(InvalidValueError):
        run_lab_test(**arguments)  # type: ignore[arg-type]
    assert game.current_frame() == frame


def test_a_lab_test_needs_save_states() -> None:
    game = connected(frozenset(Capability) - {Capability.SAVE_STATES})
    with pytest.raises(CapabilityError):
        run_lab_test(game, Notebook(GAME), HEALTH_VALUE, [StateHandle("s0")], {"x": [()]})


def test_asking_for_an_action_that_wasnt_tested() -> None:
    game = connected()
    test = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, moments(game, [1]), {"x": [()]})
    with pytest.raises(InvalidValueError):
        test.result("y")
