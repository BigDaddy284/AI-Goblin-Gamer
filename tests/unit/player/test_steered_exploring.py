"""Steered exploration for mapping (T-512b): the lab plays toward memory it hasn't seen."""

from __future__ import annotations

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
from ai_goblin_gamer.player import PlayerSettings, explore_inputs
from ai_goblin_gamer.understanding import (
    MappingSettings,
    Notebook,
    lab_inputs,
    learn_controls,
    map_game,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000512b")
POS_LO, POS_HI, FAR, NOISE = range(4)
LEFT, RIGHT, JUMP = Button("Left"), Button("Right"), Button("Jump")
FAR_AWAY = 300


class Corridor(EmulatorAdapter):
    """Left and Right move a two-byte position; something happens only far to the right."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.played: list[frozenset[Button]] = []  # what was held on every frame advanced

    @property
    def pos(self) -> int:
        return self.ram[POS_LO] | self.ram[POS_HI] << 8

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 8, True),), (LEFT, RIGHT, JUMP)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.played.append(self.held)
            ram = self.ram
            ram[NOISE] = (ram[NOISE] * 5 + 1) % 256
            pos = max(self.pos + 2 * ((RIGHT in self.held) - (LEFT in self.held)), 0)
            ram[POS_LO], ram[POS_HI] = pos & 0xFF, pos >> 8
            if pos >= FAR_AWAY:
                ram[FAR] = min(ram[FAR] + 1, 255)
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


def prepared() -> tuple[Corridor, Notebook]:
    game = Corridor()
    game.connect()
    notebook = Notebook(GAME)
    for effect in learn_controls(game, frames=10):
        notebook.record(effect.to_finding())
    return game, notebook


def far_reached(game: Corridor, steps: list[list[Button]]) -> bool:
    start = game.save_state()
    for held in steps:
        game.set_buttons(held)
        game.advance_frames(1)
    reached = game.ram[FAR] > 0
    game.load_state(start)
    game.release_state(start)
    return reached


# --- explore_inputs ---------------------------------------------------------------------


def test_steered_exploration_goes_where_random_buttons_dont() -> None:
    game, notebook = prepared()
    steps = explore_inputs(game, notebook, 300)
    assert len(steps) == 300
    assert far_reached(game, steps)
    random_steps = lab_inputs(game.capabilities.buttons, 300, 10, 1)
    assert not far_reached(game, random_steps)


def test_exploring_leaves_the_game_as_it_was() -> None:
    game, notebook = prepared()
    game.advance_frames(5)
    frame, ram = game.current_frame(), bytes(game.ram)
    kept = set(game.states)
    explore_inputs(game, notebook, 50, settings=PlayerSettings(depth=1, beam=1))
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert set(game.states) == kept  # every state it made was let go
    assert len(game.write_log) == 0
    assert game.history.clean


def test_with_nothing_learned_it_still_returns_inputs() -> None:
    game = Corridor()
    game.connect()
    steps = explore_inputs(game, Notebook(GAME), 20)
    assert len(steps) == 20  # nothing to aim for: it does what scores best, which is nothing


@pytest.mark.parametrize("frames", [0, -1, True, 2.5])
def test_bad_frames_refused(frames: object) -> None:
    game, notebook = prepared()
    with pytest.raises(InvalidValueError):
        explore_inputs(game, notebook, frames)  # type: ignore[arg-type]


def test_a_notebook_is_required() -> None:
    game, _ = prepared()
    with pytest.raises(InvalidValueError):
        explore_inputs(game, "notebook", 10)  # type: ignore[arg-type]


# --- map_game with given inputs -----------------------------------------------------------

SHORT = MappingSettings(probe_frames=20, play_frames=40, plays=2, control_frames=10)


def test_mapping_plays_the_given_inputs() -> None:
    game, _ = prepared()
    first = [[RIGHT]] * 40
    second = [[LEFT], [RIGHT, JUMP]] * 20
    game.played.clear()
    map_game(game, Notebook(GAME), SHORT, inputs=[first, second])
    played = [sorted(b.name for b in held) for held in game.played]
    as_names = [[["Right"]] * 40, [["Left"], ["Jump", "Right"]] * 20]
    for expected in as_names:
        assert any(played[i : i + 40] == expected for i in range(len(played) - 39)), (
            "an exploration did not play the given inputs"
        )


def test_mapping_without_inputs_is_unchanged() -> None:
    game, _ = prepared()
    a, b = Notebook(GAME), Notebook(GAME)
    map_game(game, a, SHORT)
    map_game(game, b, SHORT, inputs=None)
    assert [(f.subject, f.claim) for f in a] == [(f.subject, f.claim) for f in b]


@pytest.mark.parametrize(
    "inputs",
    [
        [[[RIGHT]] * 40],  # one exploration where two are asked for
        [[[RIGHT]] * 40, [[RIGHT]] * 39],  # wrong length
        [[[RIGHT]] * 40, [[Button("Start")]] * 40],  # a button the game doesn't have
        "RightRight",
        [[[RIGHT]] * 40, "x" * 40],
    ],
)
def test_bad_mapping_inputs_refused(inputs: object) -> None:
    game, _ = prepared()
    with pytest.raises(InvalidValueError):
        map_game(game, Notebook(GAME), SHORT, inputs=inputs)  # type: ignore[arg-type]


# --- the practice game --------------------------------------------------------------------


def distinct_values(adapter: PracticeAdapter, steps: list[list[Button]], places: set[int]) -> int:
    start = adapter.save_state()
    seen: set[tuple[int, int]] = set()
    for held in steps:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        ram = adapter.read_memory("RAM", 0, adapter.capabilities.region("RAM").size)
        seen.update((a, ram[a]) for a in places)
    adapter.set_buttons([])
    adapter.load_state(start)
    adapter.release_state(start)
    return len(seen)


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_steered_plays_see_more(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    notebook = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        notebook.record(effect.to_finding())
    touched = {
        int(address)
        for finding in notebook
        for evidence in finding.evidence
        for _, address in evidence.details.get("touched", ())
    }
    steered = explore_inputs(adapter, notebook, 600)
    random_steps = lab_inputs(adapter.capabilities.buttons, 600, 10, 1)
    assert distinct_values(adapter, steered, touched) > distinct_values(
        adapter, random_steps, touched
    )
    assert adapter.history.clean
