"""Steered exploration for mapping (T-512b): the lab plays toward memory it hasn't seen."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace

import pytest

import ai_goblin_gamer.player.player as player_module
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
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import (
    Evaluate,
    Option,
    Plan,
    PlayerSettings,
    explore_inputs,
    explorer_for,
)
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    lab_inputs,
    learn_controls,
    map_game,
    reach_play,
)
from ai_goblin_gamer.understanding.measuring import Watched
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


# --- a long exploration (T-512c1) -------------------------------------------------------------


def test_an_explorer_remembers_what_it_saw_between_calls() -> None:
    game, notebook = prepared()
    explorer = explorer_for(game, notebook)
    explore_inputs(game, notebook, 40, explorer=explorer)
    first = dict(explorer.seen)
    assert first
    explore_inputs(game, notebook, 40, explorer=explorer)
    assert all(explorer.seen[k] >= n for k, n in first.items())
    assert sum(explorer.seen.values()) > sum(first.values())


def test_an_explorer_for_another_adapter_is_refused() -> None:
    game, notebook = prepared()
    other, _ = prepared()
    with pytest.raises(InvalidValueError):
        explore_inputs(game, notebook, 10, explorer=explorer_for(other, notebook))
    with pytest.raises(InvalidValueError):
        explore_inputs(game, notebook, 10, explorer="explorer")  # type: ignore[arg-type]


def record(pos: int, stage: int = 0) -> FrameRecord:
    ram = bytearray(8)
    ram[POS_LO], ram[NOISE] = pos, stage
    return FrameRecord(Frame(0), frozenset(), {"RAM": bytes(ram)})


def test_revisits_only_break_ties_between_seen_ways() -> None:
    game, notebook = prepared()
    for revisits in (False, True):
        explorer = explorer_for(game, notebook, settings=PlayerSettings(revisits=revisits))
        for _ in range(9):
            explorer._see(record(5))  # stood here a long time
        explorer._see(record(6))  # been here once
        stay = explorer._evaluate([record(5), record(5)])
        step = explorer._evaluate([record(5), record(6)])
        new = explorer._evaluate([record(5), record(7)])
        assert stay is not None
        assert step is not None
        assert new is not None
        if revisits:
            assert stay < step < new  # the least-visited way wins; a new one wins outright
            assert new >= 1
        else:
            assert stay == step == 0
            assert new == 1


def test_revisits_must_be_true_or_false() -> None:
    with pytest.raises(InvalidValueError):
        PlayerSettings(revisits="yes")  # type: ignore[arg-type]


def test_novelty_is_judged_stage_by_stage() -> None:
    game, notebook = prepared()
    explorer = explorer_for(game, notebook)
    stage = Watched("RAM 0x0003", "RAM", NOISE, 1, None)
    explorer.aims = replace(explorer.aims, stages=(stage,))
    explorer._see(record(5, stage=0))
    assert explorer._evaluate([record(5), record(5, stage=0)]) == 0
    # The same place in a new level: every explored byte's situation is new again.
    again = explorer._evaluate([record(5), record(5, stage=1)])
    assert again == len(explorer._situation(record(5, stage=1))) > 0


def test_progress_values_become_stages() -> None:
    game, notebook = prepared()
    notebook.record(
        Candidate(
            CandidateKind.BOUNDED, "RAM", NOISE, 1, None, "moves", (), 100, {"min": 0, "max": 1}
        ).to_finding()
    )
    notebook.record(
        Finding(
            "progress: RAM 0x0003",
            "goes up only when the screen changes scene",
            Confidence.MEDIUM,
            (Evidence(EvidenceKind.RECORDING, "went up", frames=(Frame(5),)),),
        )
    )
    stages = explorer_for(game, notebook).aims.stages
    assert [(w.subject, w.address) for w in stages] == [("RAM 0x0003", NOISE)]


# --- cheaper thinking ahead (T-705) -------------------------------------------------------------


def test_an_explorer_looks_one_move_ahead_unless_told_otherwise() -> None:
    """T7 (AC 4): with no settings, one move ahead; a caller's own settings as given."""
    game, notebook = prepared()
    assert explorer_for(game, notebook).settings.depth == 1
    assert explorer_for(game, notebook).settings == PlayerSettings(depth=1)
    deep = PlayerSettings(depth=3)
    assert explorer_for(game, notebook, settings=deep).settings.depth == 3
    assert explorer_for(game, notebook, settings=deep).settings is deep
    assert explorer_for(game, notebook, settings=PlayerSettings()).settings.depth == 2


def test_each_exploring_play_starts_with_nothing_to_carry_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T8 (AC 5): two plays with one explorer: the second starts with a full search, though
    the first ended carrying a move it could still carry on."""
    kinds: list[str] = []

    def scripted(
        adapter: EmulatorAdapter,
        options: Sequence[Option],
        evaluate: Evaluate,
        *,
        depth: int = 2,
        beam: int = 3,
    ) -> Plan:
        carrying = len(options) == 1
        kinds.append("carry" if carrying else "full")
        chosen = options[0] if carrying else options[2]
        return Plan(chosen, 10.0, (chosen.name,), len(options), "scripted")

    game, notebook = prepared()
    explorer = explorer_for(game, notebook)
    monkeypatch.setattr(player_module, "think_ahead", scripted)
    move = explorer.settings.move_frames
    explore_inputs(game, notebook, 3 * move, explorer=explorer)
    assert kinds == ["full", "carry", "carry"]
    # It could have carried on: only the fresh start stands in the way.
    assert explorer.carried == 2 < explorer.settings.carry_most
    kinds.clear()
    explore_inputs(game, notebook, 2 * move, explorer=explorer)
    assert kinds == ["full", "carry"]


# --- T-702: an exploring play says how far along it is ----------------------------------------


@pytest.mark.parametrize("frames", [1, 45])
def test_progress_is_told_each_frame_and_changes_nothing(frames: int) -> None:
    """T5 (AC 4): the same inputs with and without ``progress``, told (1..frames, frames)."""
    game, notebook = prepared()
    quiet = explore_inputs(game, notebook, frames)
    game, notebook = prepared()
    told: list[tuple[int, int, int]] = []  # done, frames, and the frames played by then

    def progress(done: int, total: int) -> None:
        told.append((done, total, len(game.played)))

    start = len(game.played)
    steps = explore_inputs(game, notebook, frames, progress=progress)
    assert steps == quiet
    assert [(d, t) for d, t, _ in told] == [(n, frames) for n in range(1, frames + 1)]
    # after each real frame: thinking ahead plays frames too, so at least that many by then
    assert all(played - start >= done for done, _, played in told)
    assert all(a[2] < b[2] for a, b in itertools.pairwise(told))


def test_progress_on_the_practice_game_changes_nothing() -> None:
    """T5 (AC 4), on the practice game: the inputs are the same with and without it."""
    plays = []
    for progress in (None, lambda _done, _frames: None):
        adapter = PracticeAdapter(13)
        adapter.connect()
        adapter.power_on()
        reach_play(adapter)
        notebook = Notebook(adapter.game_id())
        for effect in learn_controls(adapter, frames=20):
            notebook.record(effect.to_finding())
        plays.append(explore_inputs(adapter, notebook, 90, progress=progress))
    assert plays[0] == plays[1]


@pytest.mark.parametrize("progress", [3, "often", True])
def test_progress_that_isnt_callable_is_refused(progress: object) -> None:
    """T5 (AC 4)."""
    game, notebook = prepared()
    before = len(game.played)
    with pytest.raises(InvalidValueError, match="progress must be a function"):
        explore_inputs(game, notebook, 10, progress=progress)  # type: ignore[arg-type]
    assert len(game.played) == before  # refused before anything was played
