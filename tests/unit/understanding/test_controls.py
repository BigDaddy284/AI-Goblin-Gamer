"""Controls by experiment, against a tiny scripted game whose rules are defined right here."""

from __future__ import annotations

import dataclasses
import random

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
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    EvidenceKind,
    Press,
    learn_controls,
)
from practice_adapter import PracticeAdapter

MOVE, FLASH, PAINT, NOTHING, DICE = (
    Button(n) for n in ("Move", "Flash", "Paint", "Nothing", "Dice")
)
BUTTONS = (MOVE, FLASH, PAINT, NOTHING, DICE)


class ScriptedGame(EmulatorAdapter):
    """RAM[0] counts held Move frames; RAM[1] is 9 for 3 frames after Flash goes down;
    the screen's first pixel turns white while Paint is held; Dice writes noise to RAM[2]."""

    def __init__(
        self, *, noisy_idle: bool = False, caps: frozenset[Capability] | None = None
    ) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.flash = 0
        self.painted = False
        self.states: dict[str, tuple[bytes, int, int, bool]] = {}
        self.noisy_idle = noisy_idle
        self.rng = random.Random(1)
        self.caps = frozenset(Capability) if caps is None else caps
        self.fail_after_loads: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(self.caps, (MemoryRegion("RAM", 8),), BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "12345678")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if MOVE in self.held:
                self.ram[0] = (self.ram[0] + 1) % 256
            if FLASH in self.held and self.flash == 0 and self.ram[1] == 0:
                self.flash = 3
            self.ram[1] = 9 if self.flash else 0
            self.flash = max(0, self.flash - 1)
            self.painted = PAINT in self.held
            if DICE in self.held or self.noisy_idle:
                self.ram[2] = self.rng.randrange(256)
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        first = b"\xff\xff\xff" if self.painted else b"\x00\x00\x00"
        return ScreenImage(2, 2, first + bytes(9))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.flash, self.painted)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_after_loads is not None and self.loads > self.fail_after_loads:
            self.fail_after_loads = None
            raise RuntimeError("emulator stopped answering")
        ram, self.frame, self.flash, self.painted = self.states[handle.id]
        self.ram[:] = ram


@pytest.fixture
def game() -> ScriptedGame:
    g = ScriptedGame()
    g.connect()
    g.advance_frames(5)
    return g


def effects_by(game: ScriptedGame, **kwargs: object) -> dict[tuple[str, Press], object]:
    return {(e.button.name, e.press): e for e in learn_controls(game, **kwargs)}  # type: ignore[arg-type]


def test_each_button_measured_against_doing_nothing(game: ScriptedGame) -> None:
    effects = learn_controls(game, frames=10, buttons=[MOVE, FLASH, PAINT, NOTHING])
    found = {(e.button, e.press): e for e in effects}
    assert len(effects) == 8

    held = found[(MOVE, Press.HOLD)]
    assert held.repeatable
    assert [(c.address, c.before, c.after) for c in held.memory] == [(0, 0, 10)]
    assert held.touched == (("RAM", 0),)
    assert held.first_difference == 1
    assert held.screen_fraction == 0
    assert held.claim() == "changed 1 memory byte, first after 1 frame"
    tapped = found[(MOVE, Press.TAP)]
    assert [(c.address, c.after) for c in tapped.memory] == [(0, 1)]

    flash = found[(FLASH, Press.TAP)]
    assert flash.memory == ()  # back to normal by the end
    assert flash.touched == (("RAM", 1),)
    assert flash.did_something
    assert "back as if nothing was pressed" in flash.claim()

    paint = found[(PAINT, Press.HOLD)]
    assert paint.memory == ()
    assert paint.touched == ()
    assert paint.screen_fraction == 0.25
    assert paint.first_difference is None
    assert paint.claim() == "changed 25% of the final screen"
    assert found[(PAINT, Press.TAP)].screen_fraction == 0  # released before the end

    nothing = found[(NOTHING, Press.HOLD)]
    assert not nothing.did_something
    assert nothing.claim() == "made no difference within 10 frames"


def test_findings(game: ScriptedGame) -> None:
    effects = learn_controls(game, frames=4, repeats=3, buttons=[MOVE, NOTHING])
    move = effects[1]  # Move held
    assert move.press is Press.HOLD
    finding = move.to_finding()
    assert finding.subject == "button Move held, from frame 5"
    assert finding.claim == "it changed 1 memory byte, first after 1 frame"
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 3
    assert evidence.state is not None
    assert evidence.frames == (Frame(5),)
    assert evidence.details["memory"] == ({"region": "RAM", "address": 0, "idle": 0, "pressed": 4},)
    idle_finding = effects[3].to_finding()
    assert idle_finding.confidence is Confidence.CONFIRMED
    assert idle_finding.claim == "it made no difference within 4 frames"


def test_unrepeatable_effects_are_not_guessed(game: ScriptedGame) -> None:
    effects = learn_controls(game, frames=3, buttons=[DICE, MOVE])
    dice = effects[1]  # held
    assert not dice.repeatable
    assert dice.memory == ()
    assert dice.claim() == "gave different results each time, so its effect is not known"
    finding = dice.to_finding()
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.contradicted
    assert effects[3].repeatable  # Move is still fine


def test_noisy_game_makes_everything_unknown() -> None:
    game = ScriptedGame(noisy_idle=True)
    game.connect()
    effects = learn_controls(game, frames=3, buttons=[MOVE])
    assert all(not e.repeatable for e in effects)


def test_affected_candidates(game: ScriptedGame) -> None:
    effects = learn_controls(game, frames=5, buttons=[MOVE])
    move = effects[1]

    def candidate(address: int, size: int) -> Candidate:
        return Candidate(CandidateKind.BOUNDED, "RAM", address, size, None, "x", (), 1)

    near = candidate(0, 2)
    far = candidate(4, 1)
    other_region = Candidate(CandidateKind.BOUNDED, "VRAM", 0, 1, None, "x", (), 1)
    assert move.affected([far, near, other_region]) == (near,)


def test_game_restored_afterwards(game: ScriptedGame) -> None:
    before = (bytes(game.ram), game.frame)
    learn_controls(game, frames=6)
    assert (bytes(game.ram), game.frame) == before


def test_restored_after_failure_and_error_kept(game: ScriptedGame) -> None:
    before = (bytes(game.ram), game.frame)
    game.fail_after_loads = 4
    with pytest.raises(AdapterError, match="stopped answering"):
        learn_controls(game, frames=6)
    assert (bytes(game.ram), game.frame) == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": 0},
        {"frames": True},
        {"frames": 2.5},
        {"repeats": 1},
        {"repeats": True},
        {"buttons": [Button("Turbo")]},
        {"regions": ["VRAM"]},
    ],
)
def test_invalid_requests_play_nothing(game: ScriptedGame, kwargs: dict[str, object]) -> None:
    frame = game.frame
    with pytest.raises(InvalidValueError):
        learn_controls(game, **kwargs)  # type: ignore[arg-type]
    assert game.frame == frame
    assert game.loads == 0


@pytest.mark.parametrize("missing", [Capability.SAVE_STATES, Capability.INPUT])
def test_needs_input_and_save_states(missing: Capability) -> None:
    game = ScriptedGame(caps=frozenset(Capability) - {missing})
    game.connect()
    with pytest.raises(CapabilityError):
        learn_controls(game)


def test_one_frame_trials(game: ScriptedGame) -> None:
    effects = learn_controls(game, frames=1, buttons=[MOVE])
    assert [len(e.memory) for e in effects] == [1, 1]


def test_practice_game_black_box() -> None:
    adapter = PracticeAdapter(7)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    buttons = adapter.capabilities.buttons
    # Press every button in turn for a while so the game is somewhere past its first screen.
    for i in range(120):
        adapter.set_buttons([buttons[(i // 20) % len(buttons)]])
        adapter.advance_frames(1)
    adapter.set_buttons([])
    first = learn_controls(adapter, [region], frames=20)
    again = learn_controls(adapter, [region], frames=20)  # repeatable, and restored
    assert [dataclasses.replace(e, state="") for e in first] == [
        dataclasses.replace(e, state="") for e in again
    ]
    assert len(first) == 2 * len(buttons)
    assert any(e.did_something for e in first)
    for effect in first:
        assert effect.repeatable
        assert effect.to_finding().confidence is Confidence.CONFIRMED
    assert adapter.write_log.is_clean
