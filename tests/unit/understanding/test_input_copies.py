"""Copies of the pad in memory (T-512b2a): bytes every button changes are not game values."""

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
from ai_goblin_gamer.player import explore_inputs
from ai_goblin_gamer.understanding import (
    Confidence,
    ControlEffect,
    EvidenceKind,
    MappingSettings,
    Notebook,
    Press,
    RegionChanges,
    Role,
    changes_by_region,
    learn_controls,
    map_game,
    reach_play,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY, input_copies, input_copy_findings
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512b2a00")
PAD, POS, CHOICE, NOISE = range(4)
BUTTONS = (Button("Left"), Button("Right"), Button("Select"))
LEFT, RIGHT, SELECT = BUTTONS


class Pad(EmulatorAdapter):
    def __init__(self, *, copies_pad: bool = True, buttons: tuple[Button, ...] = BUTTONS) -> None:
        super().__init__()
        self.copies_pad = copies_pad
        self.buttons = buttons
        self.ram = bytearray(4)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 4, True),), self.buttons)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            ram[NOISE] = (ram[NOISE] * 5 + 1) % 256
            if self.copies_pad:
                ram[PAD] = sum(1 << BUTTONS.index(b) for b in self.held)
            ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
            if SELECT in self.held:
                ram[CHOICE] = 1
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
        handle = StateHandle(f"s{len(self.states)}-{self.frame}-{bytes(self.ram).hex()}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(4)
        self.frame = 0


def connected(**kwargs: object) -> Pad:
    game = Pad(**kwargs)  # type: ignore[arg-type]
    game.connect()
    return game


def test_the_byte_every_button_changes_is_a_pad_copy() -> None:
    effects = learn_controls(connected(), frames=5)
    assert input_copies(effects) == (("RAM", PAD),)  # POS and CHOICE aren't moved by all


def test_without_a_pad_copy_none_is_found() -> None:
    assert input_copies(learn_controls(connected(copies_pad=False), frames=5)) == ()


def test_one_button_alone_cant_tell() -> None:
    effects = learn_controls(connected(buttons=(LEFT,)), frames=5)
    assert input_copies(effects) == ()
    assert input_copy_findings(effects) == ()


def test_the_finding_rests_on_the_control_experiments() -> None:
    effects = learn_controls(connected(), frames=5)
    (finding,) = input_copy_findings(effects)
    assert finding.subject == f"{INPUT_COPY}RAM 0x0000"
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim.startswith("every button changes it (Left, Right, Select)")
    assert len(finding.evidence) == len([e for e in effects if e.repeatable])
    assert all(e.kind is EvidenceKind.EXPERIMENT and e.trials == 2 for e in finding.evidence)


def test_mapping_records_the_pad_copy() -> None:
    game = connected()
    notebook = Notebook(GAME)
    map_game(game, notebook, MappingSettings(probe_frames=20, play_frames=60, control_frames=5))
    assert notebook.get(f"{INPUT_COPY}RAM 0x0000") is not None
    assert notebook.get(f"{INPUT_COPY}RAM 0x0001") is None


def test_bad_effects_refused() -> None:
    with pytest.raises(InvalidValueError):
        input_copies(["not an effect"])  # type: ignore[list-item]


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_no_role_on_a_pad_copy(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    notebook = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        notebook.record(effect.to_finding())
    frames = 900
    plays = [explore_inputs(adapter, notebook, frames) for _ in range(2)]
    map_game(adapter, notebook, MappingSettings(play_frames=frames, plays=2), inputs=plays)
    copies = {
        f.subject.removeprefix(INPUT_COPY) for f in notebook if f.subject.startswith(INPUT_COPY)
    }
    assert copies  # the practice game keeps a copy of the pad, like many games
    for role in Role:
        finding = notebook.get(role.subject)
        assert finding is not None
        named = {e.details.get("named") for e in finding.evidence}
        assert not named & copies, f"{role.value} named on a copy of the pad"


# --- T-706: where the buttons' changes lie, memory area by memory area -------------------------

A, B, LEFT_PAD, START = (Button("A"), Button("B"), Button("Left"), Button("Start"))
SET_ASIDE = (("OAM", 20), ("VRAM", 0), ("WRAM", 8), ("WRAM", 9))


def effect(
    button: Button,
    press: Press,
    touched: tuple[tuple[str, int], ...],
    *,
    repeatable: bool = True,
    set_aside: tuple[tuple[str, int], ...] = SET_ASIDE,
) -> ControlEffect:
    """A hand-made effect: only what ``changes_by_region`` reads is meant to matter."""
    return ControlEffect(
        button,
        press,
        Frame(100),
        "s0",
        20,
        2,
        repeatable,
        (),
        touched,
        0.0,
        0 if touched else None,
        set_aside,
    )


# Three buttons over two areas. WRAM is first seen before OAM, A is seen again after B, and
# A touches WRAM 0x0002 in both its effects: worked out by hand below.
HAND_MADE = (
    effect(A, Press.TAP, (("WRAM", 0), ("WRAM", 1), ("WRAM", 2))),
    effect(B, Press.TAP, (("OAM", 10), ("OAM", 11), ("WRAM", 0), ("WRAM", 1), ("WRAM", 5))),
    effect(A, Press.HOLD, (("OAM", 10), ("WRAM", 0), ("WRAM", 2), ("WRAM", 3))),
    effect(
        LEFT_PAD,
        Press.HOLD,
        (("OAM", 10), ("OAM", 12), ("OAM", 13), ("WRAM", 0), ("WRAM", 1), ("WRAM", 6), ("WRAM", 7)),
    ),
)
# Every button touched WRAM 0 and 1 and OAM 10: shared, counted once, never among a button's
# own. A's own in WRAM: {0, 1, 2, 3} less the shared = {2, 3}; B's: {5}; Left's: {6, 7}.
# In OAM: A's {10} less the shared = nothing; B's: {11}; Left's: {12, 13}. Set aside: WRAM 8
# and 9, OAM 20; VRAM 0 too, but no button touched VRAM, so VRAM is left out.
BY_HAND = (
    RegionChanges("WRAM", 2, (("A", 2), ("B", 1), ("Left", 2)), 2),
    RegionChanges("OAM", 1, (("A", 0), ("B", 1), ("Left", 2)), 1),
)


def test_t1_counts_by_area_worked_out_by_hand() -> None:
    """T1 (AC 1)."""
    assert input_copies(HAND_MADE) == (("OAM", 10), ("WRAM", 0), ("WRAM", 1))  # the shared
    assert changes_by_region(HAND_MADE) == BY_HAND
    assert changes_by_region(iter(HAND_MADE)) == BY_HAND  # any iterable, read once


def test_t1_one_byte_one_count() -> None:
    """T1 (AC 1): each address counts once per button, however many of its effects touch it."""
    again = (*HAND_MADE, effect(B, Press.HOLD, (("WRAM", 5), ("WRAM", 5), ("OAM", 11))))
    assert changes_by_region(again) == BY_HAND


NOT_REPEATABLE = (
    # A new button, a new area and the shared bytes: none of it may count.
    effect(START, Press.TAP, (("VRAM", 1), ("WRAM", 0), ("WRAM", 4)), repeatable=False),
    effect(A, Press.HOLD, (("HRAM", 3), ("OAM", 99), ("WRAM", 9)), repeatable=False),
)


@pytest.mark.parametrize("where", [0, 2, 4])
@pytest.mark.parametrize("which", [0, 1])
def test_t2_an_effect_that_isnt_repeatable_adds_nothing(where: int, which: int) -> None:
    """T2 (AC 2): wherever it comes, it changes no count, adds no button and no area."""
    effects = (*HAND_MADE[:where], NOT_REPEATABLE[which], *HAND_MADE[where:])
    assert changes_by_region(effects) == BY_HAND


def test_t2_an_area_nothing_touched_is_left_out() -> None:
    """T2 (AC 2): VRAM is set aside but untouched; no effect touching nothing gives no area."""
    assert "VRAM" not in {c.region for c in changes_by_region(HAND_MADE)}
    nothing = (effect(A, Press.TAP, ()), effect(B, Press.TAP, ()))
    assert changes_by_region(nothing) == ()
    assert changes_by_region(NOT_REPEATABLE) == ()
    assert changes_by_region(()) == ()


def test_t2_with_one_button_nothing_is_shared() -> None:
    """T2 (AC 2): one button's own effects can't tell a copy of the pad, as ``input_copies``."""
    alone = (HAND_MADE[0], HAND_MADE[2])  # A tapped and held
    assert input_copies(alone) == ()
    assert changes_by_region(alone) == (
        RegionChanges("WRAM", 0, (("A", 4),), 2),
        RegionChanges("OAM", 0, (("A", 1),), 1),
    )
    # Two buttons, but one of them only with an effect that isn't repeatable: still one.
    with_start = (*alone, NOT_REPEATABLE[0])
    assert changes_by_region(with_start) == changes_by_region(alone)


def test_t2_set_aside_is_the_first_effects() -> None:
    """T2: the set-aside count is read from the first effect (they all share it in practice).

    The two effects set aside different counts in each touched area, so the first one's, the
    last one's and all of them together give different answers."""
    touched = (("OAM", 5), ("WRAM", 0))
    first = effect(A, Press.TAP, touched, set_aside=(("WRAM", 8), ("OAM", 20), ("OAM", 21)))
    later = effect(B, Press.TAP, touched, set_aside=(("WRAM", 9), ("WRAM", 10)))
    own = (("A", 0), ("B", 0))
    assert changes_by_region((first, later)) == (
        RegionChanges("OAM", 1, own, 2),
        RegionChanges("WRAM", 1, own, 1),
    )
    again = (("B", 0), ("A", 0))
    assert changes_by_region((later, first)) == (
        RegionChanges("OAM", 1, again, 0),
        RegionChanges("WRAM", 1, again, 2),
    )


@pytest.mark.parametrize(
    "bad",
    [
        ["not an effect"],
        [None],
        [HAND_MADE[0], 7],
        [*HAND_MADE, ("WRAM", 0)],
        "WRAM",
    ],
)
def test_t3_wrong_input_refused(bad: object) -> None:
    """T3 (AC 3): anything that isn't a ControlEffect is refused, as ``input_copies`` does."""
    with pytest.raises(InvalidValueError):
        changes_by_region(bad)  # type: ignore[arg-type]
