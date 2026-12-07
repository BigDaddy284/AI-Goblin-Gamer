"""T-746 (AC 1 and 2): a fall is a small step; a jump is no cost of running out.

``small_fall`` says whether a signed step is a fall of something spent: at least 1 and at most
``SMALL_FALL`` down. The running-out search counts a byte as a cost only when its first change
with the hold is a small fall. Every game here is scripted in the test; nothing in it is any
real game's.
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, RunOutOutcome, find_running_out_costs
from ai_goblin_gamer.cheats.running_out import _spent_bytes
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Finding,
    Notebook,
    Role,
    value_places,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL, _step, small_fall

# --- AC 1: small_fall --------------------------------------------------------------------------


def test_ac1_small_fall_is_one_to_sixteen_down() -> None:
    assert SMALL_FALL == 16
    assert small_fall(-1)
    assert small_fall(-16)
    for step in (0, 1, -17, -128, 127):
        assert not small_fall(step), step


def test_ac1_every_step_from_minus_128_to_127() -> None:
    assert [s for s in range(-128, 128) if small_fall(s)] == list(range(-16, 0))


def test_ac1_a_jump_read_as_a_byte_step_is_no_small_fall() -> None:
    assert _step(0, 181) == -75
    assert not small_fall(_step(0, 181))
    assert small_fall(_step(0, 255))  # through 0: down 1
    assert small_fall(_step(3, 2))
    assert not small_fall(_step(100, 83))  # down 17 at once


# --- AC 2: the running-out search on a scripted game ------------------------------------------

GAME = GameId("TEST", "crc32", "00000746")
PAD, HEALTH, LIVES, DYING, JUMP, DROP = range(6)
SIZE = 8
DEATH = 12  # frames


def name(address: int) -> str:
    return f"RAM 0x{address:04X}"


class Jumpy(EmulatorAdapter):
    """Nothing hurts in this play, so health (3) never runs out unless the lab makes it. At 0
    health a death starts: ``DEATH`` frames later a life goes (lives, from 5, falls by one),
    the jump byte (0) is set to ``jump_to``, the drop byte (200) falls by 17 at once, and
    health is 3 again."""

    def __init__(self, jump_to: int = 181) -> None:
        super().__init__()
        self.ram = bytearray(SIZE)
        self.ram[HEALTH], self.ram[LIVES], self.ram[DROP] = 3, 5, 200
        self.jump_to = jump_to
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), (Button("A"),)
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
            if ram[DYING]:
                ram[DYING] -= 1
                if not ram[DYING]:
                    ram[LIVES] = max(ram[LIVES] - 1, 0)
                    ram[JUMP] = self.jump_to
                    ram[DROP] = max(ram[DROP] - 17, 0)
                    ram[HEALTH] = 3
            elif ram[HEALTH] == 0:
                ram[DYING] = DEATH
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
        pass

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
        pass


def value(address: int, low: int, high: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED, "RAM", address, 1, None, "moves", (), 100, {"min": low, "max": high}
    ).to_finding()


def search(jump_to: int = 181) -> tuple[Notebook, tuple[RunOutOutcome, tuple[str, ...]]]:
    """Health is the only value the lab knows (only ever seen full); lives, the jump byte and
    the drop byte never moved in play. The hold of health at 3 (its lowest seen) costs
    nothing; the hold at 0 is the one asked about."""
    game = Jumpy(jump_to)
    game.connect()
    book = Notebook(GAME)
    book.record(value(HEALTH, 3, 3))
    plays: list[list[Button]] = [[] for _ in range(120)]
    results = find_running_out_costs(game, CheatEngine(game), book, plays)
    (at_zero,) = [r for r in results if r.cheat.data == bytes([0])]
    return book, (at_zero.outcome, at_zero.costs)


def test_ac2_a_byte_that_jumps_to_181_is_no_cost_and_the_one_that_falls_by_1_is() -> None:
    book, (outcome, costs) = search()
    assert outcome is RunOutOutcome.COSTS
    assert costs == (name(LIVES),)  # the jump (0 to 181, read as 75 down) and the 17 drop: none
    assert name(JUMP) not in value_places(book)
    assert name(DROP) not in value_places(book)
    assert name(LIVES) in value_places(book)


def test_ac2_one_small_fall_cost_names_its_target_as_before() -> None:
    book, _ = search()
    relationship = book.get(f"relationship: {name(LIVES)} goes down when {name(HEALTH)} runs out")
    assert relationship is not None
    (held, _control) = relationship.evidence
    assert held.details["effect"] == ((name(LIVES), "goes down"),)  # a chain with one target
    health, lives = book.get(Role.HEALTH.subject), book.get(Role.LIVES.subject)
    assert health is not None
    assert lives is not None
    assert health.claim == f"{name(HEALTH)} is health: when it runs out, {name(LIVES)} goes down"
    assert lives.claim.startswith(f"{name(LIVES)} is lives")


def test_ac2_the_control_the_same_byte_through_0_to_255_is_a_cost() -> None:
    """The jump byte set to 255 instead (0 to 255, down 1 as a byte): a small fall, a cost."""
    _, (outcome, costs) = search(jump_to=255)
    assert outcome is RunOutOutcome.COSTS
    assert costs == (name(LIVES), name(JUMP))


@pytest.mark.parametrize(
    ("first", "spent"),
    [(-1, True), (-16, True), (-17, False), (-75, False), (1, False), (-128, False)],
)
def test_ac2_spent_bytes_counts_a_byte_only_when_its_first_change_is_a_small_fall(
    first: int, spent: bool
) -> None:
    """``_spent_bytes`` on a recording: byte 7's first change is ``first`` (then it falls by
    one more); nothing else changes (health is full, so no death starts)."""
    game = Jumpy()
    game.connect()
    game.ram[7] = 100
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    for now in (100, (100 + first) % 256, (99 + first) % 256):
        game.ram[7] = now
        recorder.step([])
    (found,) = _spent_bytes([recorder.recording], "RAM")
    assert found == ({7} if spent else set())
