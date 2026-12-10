"""T-748d3: the proof by avoiding, step by step with save states. From the save state before a
stretch a candidate fell across, the lab finds a way that keeps control past the end of that
stretch with the value the same along it (``prove``); avoided so at two stretches: proved.

Every game here is scripted in the test; nothing in it is any real game's. Records are made by
``long_play`` or by hand (checks and stretches with the scripted game's own save states). The
practice game is reached through its adapter only (AC 12), by the lab's own way in.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    IN_CONTROL_SHARE,
    KEPT_BACK,
    MOVE_FRAMES,
    PROOF_PLACES,
    PROOF_RANDOM,
    PROOF_STEP,
    PROOF_STRETCHES,
    Check,
    Control,
    PlayRecord,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    Stretch,
    long_play,
    playing,
    prove_setback,
    reach_play,
    setback_candidates,
    setbacks,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0748d301")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down", "A"))
LEFT, RIGHT, UP, DOWN, A = BUTTONS
# The bytes: what part of the game it is in, the pad as last read, the place Right and Left
# steer, two clocks that run in play, the count that falls by one when the character is
# caught, the frames left before a doom catches the character (0: none), the frames left away.
PHASE, PAD, PLACE, CLOCK, CLOCK2, COUNT, DOOM, AWAY_LEFT = range(8)
SIZE = 8
WORK = 2
PLAY, AWAY = range(2)
AWAY_FRAMES = 150
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (LEFT, A), (DOWN,), (RIGHT, A))
FIXED = ((), (LEFT,), (RIGHT,), (UP,), (DOWN,))  # nothing, then each one-button move in order
TRIES = len(FIXED) + PROOF_RANDOM  # the tries of a step none passes
DOOMED = 50  # a doom set in a hand-made state catches 50 frames after it is loaded
Rule = Callable[[int, frozenset[Button]], int]


class Hunt(EmulatorAdapter):
    """A scripted game in play from frame 0.

    In play Right raises ``PLACE`` and Left lowers it, one a frame, and the clocks run. When
    the character is caught ``COUNT`` falls by one and the game is away from play for
    ``AWAY_FRAMES`` frames (the pad steers nothing, the clocks stop), then back by itself.
    ``danger(frame, held)``: caught at that game frame in play when true. A doom (``DOOM``
    above 0) counts down in play and catches at 0. ``drain(frame, held)``: added to ``COUNT``
    at that game frame in play, the game still in play (a value that changes in control).
    Every set, load, save, release and write is counted; a set, load or advance inside a
    ``control`` (the spies say when) is counted apart. ``fail_after``: advancing fails after
    that many more frames; ``fail_load`` and ``fail_save``: that numbered load or save (from 1,
    outside ``control``) fails.
    """

    def __init__(
        self,
        *,
        danger: Callable[[int, frozenset[Button]], bool] | None = None,
        drain: Rule | None = None,
    ) -> None:
        super().__init__()
        self.danger, self.drain = danger, drain
        self.ram = bytearray(SIZE)
        self.ram[PLACE] = 100
        self.ram[COUNT] = 200
        self.work = bytearray(WORK)
        self.frame = 0
        self.advanced = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, bytes, int]] = {}
        self.made = 0
        self.writes = 0
        self.inside = 0
        self.sets: list[frozenset[Button]] = []  # outside control
        self.loads: list[str] = []  # outside control
        self.saves = 0  # outside control
        self.saved: list[str] = []  # the states saved outside control, in order
        self.fail_after: int | None = None
        self.fail_load: int | None = None
        self.fail_save: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", SIZE, True), MemoryRegion("WORK", WORK, True)),
            BUTTONS,
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self._tick()
            self.frame += 1
            self.advanced += 1

    def _caught(self) -> None:
        self.ram[COUNT] = (self.ram[COUNT] - 1) % 256
        self.ram[PHASE] = AWAY
        self.ram[AWAY_LEFT] = AWAY_FRAMES
        self.ram[DOOM] = 0

    def _tick(self) -> None:
        ram, at = self.ram, self.frame
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        ram[PAD] = mask
        self.work[0] = (at + 1) % 256
        if ram[PHASE] == AWAY:
            ram[AWAY_LEFT] -= 1
            if ram[AWAY_LEFT] == 0:
                ram[PHASE] = PLAY
            return
        if self.drain is not None:
            ram[COUNT] = (ram[COUNT] + self.drain(at, self.held)) % 256
        if ram[DOOM]:
            ram[DOOM] -= 1
            if ram[DOOM] == 0:
                self._caught()
                return
        if self.danger is not None and self.danger(at, self.held):
            self._caught()
            return
        ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        ram[CLOCK2] = (ram[CLOCK2] + 3) % 256

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        area = self.ram if region == "RAM" else self.work
        return bytes(area[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed
        if not self.inside:
            self.sets.append(pressed)

    def _do_save_state(self) -> StateHandle:
        if not self.inside:
            self.saves += 1
            if self.saves == self.fail_save:
                raise RuntimeError("the save failed")
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        if not self.inside:
            self.saved.append(handle.id)
        self.states[handle.id] = (bytes(self.ram), bytes(self.work), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        if not self.inside:
            self.loads.append(handle.id)
            if len(self.loads) == self.fail_load:
                raise RuntimeError("the load failed")
        ram, work, self.frame = self.states[handle.id]
        self.ram[:] = ram
        self.work[:] = work

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def state_at(self, frame: int, *, doom: int = 0) -> StateHandle:
        """A state of the test's own making: the game in play at ``frame``, a doom or not."""
        self.ram[PHASE], self.ram[AWAY_LEFT], self.ram[DOOM] = PLAY, 0, doom
        self.frame = frame
        return self.save_state()


def connected(**options: Any) -> Hunt:
    game = Hunt(**options)
    game.connect()
    return game


class Asked:
    """Every ``control`` the proof asks: what was held then, and the least alive."""

    def __init__(self) -> None:
        self.controls: list[tuple[frozenset[Button], int]] = []
        self.answer: Callable[..., Control | None] | None = None


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    found = Asked()
    ask = playing.control

    def control_spy(adapter: Any, opposed: Any, **options: Any) -> Control | None:
        found.controls.append((adapter.held, int(options.get("alive_least", -1))))
        adapter.inside += 1
        try:
            if found.answer is not None:
                return found.answer(adapter, opposed, **options)
            return ask(adapter, opposed, **options)
        finally:
            adapter.inside -= 1

    monkeypatch.setattr(setbacks, "control", control_spy)
    return found


def check(frame: int, held: bool) -> Check:
    return Check(frame, held, {"RAM": bytes(SIZE), "WORK": bytes(WORK)})


def by_hand(
    helds: Sequence[tuple[int, bool]],
    stretches: Sequence[tuple[int, int, StateHandle, StateHandle]],
    *,
    alive_least: int = 1,
) -> PlayRecord:
    """A record of the test's own: checks (play frame, in control) and stretches (before,
    after, state, earlier)."""
    return PlayRecord(
        tuple(check(f, h) for f, h in helds),
        tuple(Stretch(b, a, False, 0, s, e) for b, a, s, e in stretches),
        helds[-1][0] + 100,
        alive_least,
        False,
    )


def candidate(fell_at: Sequence[int], *, address: int = COUNT) -> SetbackCandidate:
    return SetbackCandidate("RAM", address, len(fell_at), 0, 0, 0, tuple(fell_at), 0, 200)


def prove(game: Hunt, record: PlayRecord, cand: SetbackCandidate, **options: Any) -> SetbackProof:
    moves = options.pop("moves", MOVES)
    return prove_setback(game, SIGN, record, cand, moves, **options)


def tally(proof: SetbackProof) -> tuple[int, int, int, int, int, int]:
    return (
        proof.tries,
        proof.kept_same,
        proof.kept_fell,
        proof.kept_rose,
        proof.lost,
        proof.frames,
    )


def try_sets(fixed: Sequence[Button]) -> list[frozenset[Button]]:
    """The buttons a try sets: its move at every multiple of ``MOVE_FRAMES``, then nothing."""
    return [frozenset(fixed)] * len(range(0, PROOF_STEP, MOVE_FRAMES)) + [frozenset()]


def plain(count: int) -> list[tuple[int, bool]]:
    """Checks every 100 play frames, all in control."""
    return [(100 * i, True) for i in range(count)]


# --- the constants and the types -----------------------------------------------------------------


def test_the_constants() -> None:
    assert (PROOF_STRETCHES, PROOF_PLACES, PROOF_STEP, PROOF_RANDOM) == (6, 2, 100, 12)
    assert {v.name for v in ProofVerdict} == {"PROVED", "REFUTED", "NOT_SHOWN"}


# --- AC 2: a count that falls when the character is caught, which doing nothing avoids -----------


def caught_by_up(frame: int, held: frozenset[Button]) -> bool:
    return UP in held


def test_ac2_proved_at_the_first_two_stretches_from_a_long_play(asked: Asked) -> None:
    game = connected(danger=caught_by_up)
    record = long_play(game, SIGN, MOVES, frames=3000, seed=1)
    assert record is not None
    found = setback_candidates(record)
    assert [(c.region, c.address) for c in found][:1] == [("RAM", COUNT)]
    cand = found[0]
    assert len(cand.fell_at) >= 3
    first, second, third = (record.stretches[i] for i in cand.fell_at[:3])
    game.loads.clear()
    game.sets.clear()
    asked.controls.clear()
    saves_before = game.saves
    proof = prove(game, record, cand)
    assert proof.verdict is ProofVerdict.PROVED
    assert proof.places == cand.fell_at[:2]
    # by hand: each step's first try (nothing) keeps control with the count the same
    steps = [
        (record.checks[s.after].frame - record.checks[s.before].frame + PROOF_STEP) // PROOF_STEP
        for s in (first, second)
    ]
    tries = sum(steps)
    assert tally(proof) == (tries, tries, 0, 0, 0, tries * PROOF_STEP)
    assert game.sets == try_sets(()) * tries + [frozenset()]
    assert game.saves - saves_before == tries
    # stopped at the second place: the third stretch never loaded
    earlier_ones = {first.state.id, first.earlier.id, second.state.id, second.earlier.id}
    for handle in (third.state, third.earlier):
        assert handle.id in earlier_ones or handle.id not in game.loads
    assert first.state.id in game.loads
    assert second.state.id in game.loads
    assert len(asked.controls) == tries
    assert set(game.states) == {s.id for s in record.states()}
    assert game.writes == 0
    record.release(game)


# --- AC 3: the order of a step's tries -----------------------------------------------------------


def doomed_record(game: Hunt, stretches: int = 1) -> PlayRecord:
    """Stretches each from checks at 100 and 200 to 300, both starts doomed at the first step."""
    helds: list[tuple[int, bool]] = []
    made = []
    for i in range(stretches):
        base = len(helds)
        helds += [(400 * i, True), (400 * i + 100, True), (400 * i + 200, False)]
        made.append(
            (
                base + 1,
                base + 3,
                game.state_at(400 * i + 100, doom=DOOMED),
                game.state_at(400 * i, doom=DOOMED),
            )
        )
    helds.append((400 * stretches, True))
    return by_hand(helds, made)


def expected_sets(seed: int, starts: int, moves: Sequence[Sequence[Button]]) -> list[Any]:
    rng = random.Random(seed)
    fixed = [()] + [m for m in moves if len(m) == 1]
    sets: list[Any] = []
    for _ in range(starts):
        for move in fixed:
            sets += try_sets(move)
        for _ in range(PROOF_RANDOM):
            for _ in range(0, PROOF_STEP, MOVE_FRAMES):
                sets.append(frozenset(rng.choice(moves)))
            sets.append(frozenset())
    return [*sets, frozenset()]


@pytest.mark.usefixtures("asked")
def test_ac3_nothing_then_each_one_button_move_then_the_random_tries() -> None:
    game = connected()
    record = doomed_record(game, stretches=2)
    proof = prove(game, record, candidate((0, 1)), seed=4)
    assert proof.verdict is ProofVerdict.NOT_SHOWN
    assert proof.tries == 4 * TRIES  # two stretches, two starts each, every try lost
    assert game.sets == expected_sets(4, 4, MOVES)
    # the fixed tries: each a whole try of one move, the two-button moves never among them
    for t, move in enumerate(FIXED):
        assert game.sets[t * 14 : (t + 1) * 14] == try_sets(move)
    fixed_moves = {game.sets[t * 14] for t in range(len(FIXED))}
    assert frozenset((LEFT, A)) not in fixed_moves
    assert frozenset((RIGHT, A)) not in fixed_moves


@pytest.mark.usefixtures("asked")
def test_ac3_another_seed_other_random_tries() -> None:
    one, other = connected(), connected()
    prove(one, doomed_record(one), candidate((0,)), seed=4)
    prove(other, doomed_record(other), candidate((0,)), seed=5)
    fixed = len(FIXED) * 14
    assert one.sets[:fixed] == other.sets[:fixed]
    assert one.sets[fixed:] != other.sets[fixed:]
    assert other.sets == expected_sets(5, 2, MOVES)


@pytest.mark.usefixtures("asked")
def test_ac3_a_two_button_move_is_never_a_fixed_try() -> None:
    game = connected()
    moves = ((LEFT, A), (RIGHT,), (UP, DOWN))
    prove(game, doomed_record(game), candidate((0,)), moves=moves)
    assert game.sets[: 2 * 14] == try_sets(()) + try_sets((RIGHT,))
    assert game.sets == expected_sets(0, 2, moves)


# --- AC 4: the state reached is the next step's start --------------------------------------------


def two_needs(frame: int, held: frozenset[Button]) -> bool:
    """Caught from 20 frames into the step at 400 unless Right is held, and from 20 frames into
    the step at 500 unless Down is held (``control``'s look at each step's start is safe)."""
    if 420 <= frame < 500:
        return RIGHT not in held
    if 520 <= frame < 600:
        return DOWN not in held
    return False


@pytest.mark.usefixtures("asked")
def test_ac4_the_state_after_the_one_passing_try_is_loaded_by_every_try_of_the_next_step() -> None:
    game = connected(danger=two_needs)
    start = game.state_at(400)
    earlier = game.state_at(100)
    record = by_hand(
        [(100, True), (400, True), (450, False), (500, True)], [(1, 3, start, earlier)]
    )
    made = len(game.saved)
    proof = prove(game, record, candidate((0,)))
    assert proof.verdict is ProofVerdict.NOT_SHOWN  # one place only
    assert proof.places == (0,)
    reached = game.saved[made:]  # the states the proof saved, in order
    assert len(reached) == 2
    # step 1: nothing, Left, Right (passes: the step ends at once, Up and Down never tried)
    # step 2, every try from the state Right reached: nothing, Left, Right, Up, Down (passes)
    assert game.loads == [start.id] * 3 + [reached[0]] * 5
    assert game.sets == (
        try_sets(())
        + try_sets((LEFT,))
        + try_sets((RIGHT,))
        + try_sets(())
        + try_sets((LEFT,))
        + try_sets((RIGHT,))
        + try_sets((UP,))
        + try_sets((DOWN,))
        + [frozenset()]
    )
    assert tally(proof) == (8, 2, 0, 0, 6, 800)
    assert earlier.id not in game.loads  # avoided from state: earlier not tried
    assert set(game.states) == {start.id, earlier.id}  # the proof's states let go


# --- AC 5: not avoidable from state, avoidable from earlier --------------------------------------


@pytest.mark.usefixtures("asked")
def test_ac5_state_first_then_earlier_each_window_by_hand() -> None:
    """Checks in control at 0, 100, 300, 400, 500 (away at 200): the last four in control at or
    before 500 are 100, 300, 400, 500, so earlier's check is 100 (three checks before, counting
    the one away, would be 200). After at 800: state's window 800 - 500 + 100 = 400 (4
    steps), earlier's 800 - 100 + 100 = 800 (8 steps)."""
    game = connected()
    state = game.state_at(500, doom=DOOMED)
    earlier = game.state_at(100)
    helds = [(0, True), (100, True), (200, False), (300, True), (400, True), (500, True)]
    helds += [(600, False), (700, False), (800, True)]
    record = by_hand(helds, [(5, 8, state, earlier)])
    made = len(game.saved)
    proof = prove(game, record, candidate((0,)))
    assert proof.places == (0,)
    # state: the first step loses every try; earlier: 8 steps, nothing passes each
    assert tally(proof) == (TRIES + 8, 8, 0, 0, TRIES, (TRIES + 8) * PROOF_STEP)
    assert game.loads[:TRIES] == [state.id] * TRIES
    assert game.loads[TRIES] == earlier.id
    assert game.loads[TRIES + 1 :] == game.saved[made : made + 7]  # each step from the last
    assert len(game.saved) == made + 8
    assert game.frame == 100 + 8 * PROOF_STEP  # the last try ended there (control puts back)


@pytest.mark.usefixtures("asked")
def test_ac5_fewer_than_four_in_control_before_earlier_is_the_first() -> None:
    """In control at 0 and 100 (before), away at 200, after at 300: earlier's check is 0, its
    window 300 - 0 + 100 = 400 (4 steps); state's 300 - 100 + 100 = 300."""
    game = connected()
    state = game.state_at(100, doom=DOOMED)
    earlier = game.state_at(0)
    record = by_hand([(0, True), (100, True), (200, False), (300, True)], [(1, 3, state, earlier)])
    proof = prove(game, record, candidate((0,)))
    assert proof.places == (0,)
    assert tally(proof) == (TRIES + 4, 4, 0, 0, TRIES, (TRIES + 4) * PROOF_STEP)


@pytest.mark.usefixtures("asked")
def test_ac5_a_stretch_closed_by_the_way_back() -> None:
    """Away at 12 checks from 300 to 1400, the way back's check in control at 1400 too: state's
    window 1400 - 200 + 100 = 1300 (13 steps), earlier's (check 0) 1500 (15 steps)."""
    helds = [(0, True), (100, True), (200, True)] + [(f, False) for f in range(300, 1500, 100)]
    helds += [(1400, True)]
    assert len(helds) == 16
    game = connected()
    state, earlier = game.state_at(200), game.state_at(0)
    proof = prove(game, by_hand(helds, [(2, 15, state, earlier)]), candidate((0,)))
    assert tally(proof) == (13, 13, 0, 0, 0, 1300)
    doomed = connected()
    state, earlier = doomed.state_at(200, doom=DOOMED), doomed.state_at(0)
    proof = prove(doomed, by_hand(helds, [(2, 15, state, earlier)]), candidate((0,)))
    assert proof.places == (0,)
    assert tally(proof) == (TRIES + 15, 15, 0, 0, TRIES, (TRIES + 15) * PROOF_STEP)


def test_ac5_earlier_is_four_checks_in_control_back() -> None:
    assert KEPT_BACK + 1 == 4


# --- AC 6 and 7: not shown -----------------------------------------------------------------------


@pytest.mark.usefixtures("asked")
def test_ac6_nothing_avoids_it_anywhere() -> None:
    game = connected()
    record = doomed_record(game, stretches=8)
    proof = prove(game, record, candidate(range(8)))
    assert proof.verdict is ProofVerdict.NOT_SHOWN
    assert proof.places == ()
    tries = PROOF_STRETCHES * 2 * TRIES
    assert tally(proof) == (tries, 0, 0, 0, tries, tries * PROOF_STEP)
    tried = {s.state.id for s in record.stretches[:6]} | {
        s.earlier.id for s in record.stretches[:6]
    }
    assert set(game.loads) == tried
    for late in record.stretches[6:]:
        assert late.state.id not in game.loads
        assert late.earlier.id not in game.loads


@pytest.mark.usefixtures("asked")
def test_ac7_avoided_at_one_stretch_only() -> None:
    game = connected()
    doomed = doomed_record(game, stretches=1)
    (first,) = doomed.stretches
    second = Stretch(4, 6, False, 0, game.state_at(500), game.state_at(400))
    helds = [(f, h) for f, h in ((c.frame, c.held) for c in doomed.checks)]
    helds += [(500, True), (600, False), (700, True)]
    record = by_hand(
        helds, [(1, 3, first.state, first.earlier), (4, 6, second.state, second.earlier)]
    )
    proof = prove(game, record, candidate((0, 1)))
    assert proof.verdict is ProofVerdict.NOT_SHOWN
    assert proof.places == (1,)
    # the first stretch: two starts, every try lost; the second: 700 - 500 + 100, 3 steps
    assert tally(proof) == (2 * TRIES + 3, 3, 0, 0, 2 * TRIES, (2 * TRIES + 3) * PROOF_STEP)


# --- AC 8: a value that changes while the lab is in control --------------------------------------


def runs_down(frame: int, held: frozenset[Button]) -> int:
    """At the middle of every step: down by one with nothing held, up with Left, the same with
    Right (or anything else)."""
    if frame % 100 != 50:
        return 0
    if not held:
        return -1
    return 1 if LEFT in held else 0


@pytest.mark.usefixtures("asked")
def test_ac8_kept_fell_and_kept_rose_never_end_a_step_refuted_with_two_places() -> None:
    game = connected(drain=runs_down)
    one = (game.state_at(100), game.state_at(0))
    two = (game.state_at(500), game.state_at(400))
    record = by_hand(
        [(0, True), (100, True), (200, False), (300, True), (400, True), (500, True), (600, True)],
        [(1, 3, *one), (5, 6, *two)],
    )
    proof = prove(game, record, candidate((0, 1)))
    # each step: nothing (fell), Left (rose), Right (same, the end of the step)
    steps = 3 + 2
    assert proof.places == (0, 1)
    assert tally(proof) == (3 * steps, steps, steps, steps, 0, 3 * steps * PROOF_STEP)
    assert proof.verdict is ProofVerdict.REFUTED
    assert game.sets[: 3 * 14] == try_sets(()) + try_sets((LEFT,)) + try_sets((RIGHT,))


def falls_once(frame: int, held: frozenset[Button]) -> int:
    """Down by one once, at 150, with nothing held."""
    return -1 if frame == 150 and not held else 0


@pytest.mark.parametrize(("after", "same", "verdict"), [(6, 10, "PROVED"), (5, 9, "REFUTED")])
@pytest.mark.usefixtures("asked")
def test_ac8_the_rule_s_edge(after: int, same: int, verdict: str) -> None:
    """Five steps at the first stretch (its first step: nothing falls, Left holds), and five or
    four at the second: kept_fell 1 against kept_same 10 is not refuted, against 9 it is."""
    game = connected(drain=falls_once)
    one = (game.state_at(100), game.state_at(0))
    two = (game.state_at(1000), game.state_at(900))
    helds = [(0, True), (100, True), (200, False), (500, True)]
    helds += [(900, True), (1000, True), (1100, False), (1000 + 100 * (after - 2), True)]
    helds = sorted(set(helds), key=lambda h: (h[0], h[1]))
    record = by_hand(helds, [(1, 3, *one), (5, len(helds) - 1, *two)])
    proof = prove(game, record, candidate((0, 1)))
    assert (proof.kept_fell, proof.kept_same) == (1, same)
    assert proof.places == (0, 1)
    assert proof.verdict.name == verdict
    share, whole = IN_CONTROL_SHARE
    assert (proof.kept_fell * whole > proof.kept_same * share) == (verdict == "REFUTED")


@pytest.mark.usefixtures("asked")
def test_ac8_a_value_that_runs_down_whatever_is_done() -> None:
    game = connected(drain=lambda frame, held: -1 if frame % 100 == 50 else 0)
    record = doomed_record(connected(), stretches=1)  # its frames only
    state, earlier = game.state_at(100), game.state_at(0)
    record = by_hand([(c.frame, c.held) for c in record.checks], [(1, 3, state, earlier)])
    proof = prove(game, record, candidate((0,)))
    assert tally(proof) == (2 * TRIES, 0, 2 * TRIES, 0, 0, 2 * TRIES * PROOF_STEP)
    assert proof.places == ()
    assert proof.verdict is ProofVerdict.REFUTED


# --- AC 9: control -------------------------------------------------------------------------------


def test_ac9_control_asked_once_a_try_with_nothing_held_and_the_least(asked: Asked) -> None:
    game = connected(danger=two_needs)
    start, earlier = game.state_at(400), game.state_at(100)
    record = by_hand(
        [(100, True), (400, True), (450, False), (500, True)],
        [(1, 3, start, earlier)],
        alive_least=2,
    )
    proof = prove(game, record, candidate((0,)))
    assert len(asked.controls) == proof.tries == 8
    assert asked.controls == [(frozenset(), 2)] * 8


def test_ac9_none_from_control_counts_as_lost(asked: Asked) -> None:
    asked.answer = lambda adapter, opposed, **options: None
    game = connected()
    state, earlier = game.state_at(100), game.state_at(0)
    record = by_hand([(0, True), (100, True), (200, False), (300, True)], [(1, 3, state, earlier)])
    proof = prove(game, record, candidate((0,)))
    assert tally(proof) == (2 * TRIES, 0, 0, 0, 2 * TRIES, 2 * TRIES * PROOF_STEP)
    assert proof.verdict is ProofVerdict.NOT_SHOWN


# --- AC 10: states, errors and refusals ----------------------------------------------------------


def avoidable(game: Hunt) -> PlayRecord:
    """Two stretches avoidable from state with one doomed first: every kind of call made."""
    one = (game.state_at(100, doom=DOOMED), game.state_at(0))
    two = (game.state_at(500), game.state_at(400))
    helds = [(0, True), (100, True), (200, False), (300, True), (400, True), (500, True)]
    helds += [(600, False), (700, True)]
    return by_hand(helds, [(1, 3, *one), (5, 7, *two)])


@pytest.mark.usefixtures("asked")
def test_ac10_the_proof_s_states_let_go_the_record_s_kept() -> None:
    game = connected()
    record = avoidable(game)
    proof = prove(game, record, candidate((0, 1)))
    assert proof.verdict is ProofVerdict.PROVED
    assert set(game.states) == {s.id for s in record.states()}
    assert game.held == frozenset()
    assert game.writes == 0
    assert game.write_log.is_clean


@pytest.mark.parametrize(
    "fail",
    [
        {"fail_load": 1},
        {"fail_load": 20},
        {"fail_load": 22},
        {"fail_after": 50},
        {"fail_after": 2000},
        {"fail_save": 2},
        {"fail_save": 6},
        {"control": 1},
        {"control": 22},
    ],
)
def test_ac10_an_error_part_way_lets_the_proof_s_states_go(
    asked: Asked, fail: dict[str, int]
) -> None:
    game = connected()
    record = avoidable(game)
    if "control" in fail:
        ask = playing.control
        calls = [0]

        def failing(adapter: Any, opposed: Any, **options: Any) -> Control | None:
            calls[0] += 1
            if calls[0] == fail["control"]:
                raise AdapterError("control failed")
            return ask(adapter, opposed, **options)

        asked.answer = failing
    else:
        for name, value in fail.items():
            # the saves are counted from the proof's first (the record's were made before)
            setattr(game, name, value + game.saves if name == "fail_save" else value)
    with pytest.raises(AdapterError):
        prove(game, record, candidate((0, 1)))
    assert set(game.states) == {s.id for s in record.states()}
    assert game.held == frozenset()
    assert game.writes == 0


REFUSED: dict[str, dict[str, Any]] = {
    "not a record": {"record": "record"},
    "no check": {"record": PlayRecord((), (), 0, 1, False)},
    "not a candidate": {"candidate": ("RAM", COUNT)},
    "no such area": {"candidate": SetbackCandidate("BUS", 0, 2, 0, 0, 0, (0, 1), 0, 1)},
    "address past the end": {"candidate": candidate((0, 1), address=SIZE)},
    "negative address": {"candidate": candidate((0, 1), address=-1)},
    "address not whole": {"candidate": SetbackCandidate("RAM", 1.0, 2, 0, 0, 0, (0, 1), 0, 1)},  # type: ignore[arg-type]
    "no such stretch": {"candidate": candidate((0, 2))},
    "negative stretch": {"candidate": candidate((-1, 0))},
    "stretch not whole": {"candidate": SetbackCandidate("RAM", COUNT, 2, 0, 0, 0, (0, True), 0, 1)},
    "fell_at not a tuple": {"candidate": SetbackCandidate("RAM", COUNT, 2, 0, 0, 0, [0, 1], 0, 1)},  # type: ignore[arg-type]
    "bad moves": {"moves": "Right"},
    "empty moves": {"moves": ()},
    "unknown button": {"moves": [(Button("Select"),)]},
    "bad seed": {"seed": 1.5},
    "seed a bool": {"seed": True},
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_ac10_each_refused_input_before_anything_is_played(case: str) -> None:
    game = connected()
    given: dict[str, Any] = {
        "record": avoidable(game),
        "candidate": candidate((0, 1)),
        "moves": MOVES,
        "seed": 0,
    }
    given.update(REFUSED[case])
    game.loads.clear()
    advanced, made = game.advanced, game.made
    with pytest.raises(InvalidValueError):
        prove_setback(
            game, SIGN, given["record"], given["candidate"], given["moves"], seed=given["seed"]
        )
    assert game.advanced == advanced
    assert game.made == made
    assert game.loads == []
    assert game.sets == []


def test_ac10_the_proof_types() -> None:
    game = connected()
    proof = prove(game, avoidable(game), candidate((0, 1)))
    assert isinstance(proof.places, tuple)
    assert all(type(v) is int for v in tally(proof))
    with pytest.raises(AttributeError):
        proof.tries = 3  # type: ignore[misc]


# --- AC 11: the log line -------------------------------------------------------------------------


def test_ac11_the_log_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game = connected()
    prove(game, avoidable(game), candidate((0, 1)))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("The proof")]
    assert lines == [
        f"The proof by avoiding of RAM 0x0005: PROVED at stretches [0, 1]; {TRIES + 7} tries "
        f"(7 kept the same, 0 fell, 0 rose, {TRIES} lost), {(TRIES + 7) * 100} frames"
    ]


# --- AC 12: the practice game, the lab's own way in ----------------------------------------------


def practice_proofs(seed: int) -> tuple[PracticeAdapter, PlayRecord, list[Any]]:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    names = [b.name for b in adapter.capabilities.buttons]
    dirs = [n for n in names if n.split()[-1] in ("Up", "Down", "Left", "Right")]
    acts = [n for n in names if n.split()[-1] in ("A", "B")]
    moves = [(Button(d),) for d in dirs] + [(Button(d), Button(b)) for b in acts for d in dirs]
    record = long_play(adapter, way.opposed, moves, frames=6000, seed=1)
    assert record is not None
    found = setback_candidates(record)
    proofs = [prove_setback(adapter, way.opposed, record, c, moves) for c in found]
    return adapter, record, [(c, p) for c, p in zip(found, proofs, strict=True)]


def test_ac12_the_practice_game_the_same_twice() -> None:
    first_game, first, first_proofs = practice_proofs(5)
    second_game, second, second_proofs = practice_proofs(5)
    assert first.checks == second.checks
    assert first_proofs == second_proofs
    for _, proof in first_proofs:
        assert isinstance(proof.verdict, ProofVerdict)
        assert proof.frames == proof.tries * PROOF_STEP
    first.release(first_game)
    second.release(second_game)
    assert first_game.write_log.is_clean
    assert second_game.write_log.is_clean


def test_the_module_text_says_the_rule() -> None:
    text = " ".join((setbacks.__doc__ or "").split())
    assert "T-748d3" in text
    assert "step by step" in text
    assert "Nothing is written" in text
    function = " ".join((setbacks.prove.__doc__ or "").split())
    assert "PROOF_STEP" in function
    assert "Refused before anything is played" in function
    long = " ".join((setbacks.long_play.__doc__ or "").split())
    assert "no button is held" in long
