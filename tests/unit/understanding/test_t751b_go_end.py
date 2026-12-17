"""T-751b: from the user's starting point, the long play goes back there when a go ends.

``long_play(..., start=)`` waits with nothing pressed when control stays away; when control
does not come back the go has ended: the memory is read once more (a check not in control),
the stretch is closed there as one that ended a go, and the game is put back at the starting
point. ``candidates`` counts a small fall across such a stretch, holds no rise or big fall
across it for or against the value, cuts the staircase there and leaves it out of ``fell_at``;
``find_setback(..., restart=True)`` plays every round so and the claims count the goes that
ended.

Every record here is made by hand in the test and every game is scripted in the test: nothing
in it is any real game's.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pytest
from hand_over import (
    COUNT,
    MOVES,
    PHASE,
    PLAY,
    SIGN,
    WAITING,
    FailedError,
    Goes,
)

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import (
    Frame,
    GoblinError,
    InvalidValueError,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    BACK_CHECK,
    BACK_PATIENCE,
    IN_CONTROL_SHARE,
    SETBACK,
    Check,
    Notebook,
    PlayRecord,
    PlayStart,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    Stretch,
    find_setback,
    setback_candidates,
    setback_place,
    setbacks,
)
from ai_goblin_gamer.understanding.setbacks import LONG_CHECK, LONG_LOST, MOVE_FRAMES, long_play
from ai_goblin_gamer.understanding.starting import SMALL_FALL

# --- a scripted game: ``Goes``, in the hand-over helper -------------------------------------


def connected(away: int = 150) -> Goes:
    game = Goes(away)
    game.connect()
    return game


def started(game: Goes) -> StateHandle:
    """The user's starting point, here: the moment the game is at."""
    return game.save_state()


# --- AC 1 ---------------------------------------------------------------------------------------


def test_ac1_a_go_that_ends_is_read_closed_as_ended_and_the_game_put_back() -> None:
    game = connected()
    start = started(game)
    at_start = (bytes(game.ram), game.frame)
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    try:
        assert not record.not_back
        assert record.frames == 6_000  # the play went on to its frames
        ended = [s for s in record.stretches if s.ended]
        assert len(ended) >= 2
        for stretch in ended:
            end = record.checks[stretch.after]
            assert not end.held
            # the go's end as it was before the game was put back: the count run out to 0
            assert end.memory["RAM"][COUNT] == 0
            assert end.memory["RAM"][PHASE] == WAITING
            assert (stretch.pressed, stretch.waited) == (False, BACK_PATIENCE)
            # then the game at the start, its frame of play the same: in control
            again = record.checks[stretch.after + 1]
            assert again.held
            assert again.frame == end.frame
            assert bytes(again.memory["RAM"]) == at_start[0]
        # control came back by itself at the other stretches, as before
        assert any(not s.ended for s in record.stretches)
        assert all(s.waited == 0 for s in record.stretches if not s.ended)
        assert game.loads.count(start.id) == len(ended)
        assert game.started_by_press == 0
    finally:
        record.release(game)


def test_ac1_the_game_is_at_the_start_after_the_go_ends() -> None:
    game = connected()
    start = started(game)
    at_start = (bytes(game.ram), game.frame)
    seen: list[tuple[bytes, int]] = []
    real = game._do_load_state

    def load(handle: StateHandle) -> None:
        real(handle)
        if handle == start:
            seen.append((bytes(game.ram), game.frame))

    game._do_load_state = load  # type: ignore[method-assign]
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    record.release(game)
    assert seen
    assert all(s == at_start for s in seen)


def test_ac1_control_back_during_the_wait_is_a_stretch_as_before() -> None:
    # away for longer than LONG_LOST checks: the play waits, and control comes back by itself
    away = LONG_LOST * LONG_CHECK + 2 * LONG_CHECK
    game = connected(away)
    game.ram[COUNT] = 200  # never runs out in this play
    start = started(game)
    record = long_play(game, SIGN, MOVES, frames=8_000, seed=1, start=start)
    assert record is not None
    try:
        assert record.stretches
        assert not any(s.ended for s in record.stretches)
        assert not any(s.pressed for s in record.stretches)
        waited = [s.waited for s in record.stretches]
        assert any(0 < w < BACK_PATIENCE for w in waited)
        assert all(w % BACK_CHECK == 0 for w in waited)
        assert start.id not in game.loads
        assert not record.not_back
    finally:
        record.release(game)


def test_ac1_a_start_where_control_does_not_hold_stops_the_play_after_the_first_go() -> None:
    game = connected()
    game.ram[PHASE] = WAITING  # the start: a go that has ended, waiting for a press
    start = started(game)
    game.ram[PHASE] = PLAY  # the play starts in play
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    try:
        assert record.not_back
        assert record.frames < 6_000
        # control came back by itself before the go ended; then the play stopped
        assert [s.ended for s in record.stretches][-1]
        assert sum(1 for s in record.stretches if s.ended) == 1
        assert not record.checks[-1].held
        assert game.loads.count(start.id) == 1  # put back there once, and not in control
    finally:
        record.release(game)


# --- AC 2 ---------------------------------------------------------------------------------------


class Draws:
    """``random.Random`` with every choice kept, for the test to compare."""

    made: ClassVar[list[list[Any]]] = []

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.drawn: list[Any] = []
        Draws.made.append(self.drawn)

    def choice(self, seq: Sequence[Any]) -> Any:
        found = self.rng.choice(seq)
        self.drawn.append(found)
        return found


def test_ac2_the_draws_are_the_same_with_and_without_a_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(setbacks, "random", SimpleNamespace(Random=Draws))
    Draws.made = []
    plain = connected()
    without = long_play(plain, SIGN, MOVES, frames=6_000, seed=5)
    assert without is not None
    without.release(plain)
    game = connected()
    start = started(game)
    with_start = long_play(game, SIGN, MOVES, frames=6_000, seed=5, start=start)
    assert with_start is not None
    with_start.release(game)
    assert any(s.ended for s in with_start.stretches)
    first, second = Draws.made
    assert len(first) == len(second) == 6_000 // MOVE_FRAMES
    assert first == second


def test_ac2_nothing_held_while_away_and_waiting_and_no_state_left() -> None:
    game = connected()
    start = started(game)
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    assert any(s.ended for s in record.stretches)
    assert game.a_waiting == 0
    assert game.started_by_press == 0
    # every wait of BACK_CHECK frames with nothing held
    assert all(held == frozenset() for count, held in game.advances if count == BACK_CHECK)
    assert set(game.states) == {s.id for s in record.states()} | {start.id}
    record.release(game)
    assert set(game.states) == {start.id}
    game.load_state(start)  # still loadable
    assert game.writes == 0
    assert len(game.write_log) == 0
    assert game.held == frozenset()


class Numbered(Goes):
    """``Goes``, telling which go each save state was made in (a go: from one load of the
    start to the next)."""

    def __init__(self, away: int = 150) -> None:
        super().__init__(away)
        self.start_id: str | None = None
        self.go = 0
        self.made_in: dict[str, int] = {}

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        self.made_in[handle.id] = self.go
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        if handle.id == self.start_id:
            self.go += 1


def test_ac2_no_state_of_an_ended_go_is_kept_into_the_next() -> None:
    """The states kept from a go that ended are let go at its end (none held by a stretch is
    kept): a stretch of a later go starts from states of its own go, never one before it."""
    game = Numbered()
    game.connect()
    start = started(game)
    game.start_id = start.id
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    assert sum(s.ended for s in record.stretches) >= 2
    after_an_end = [s for s in record.stretches if game.made_in[s.state.id] > 0 and not s.ended]
    assert after_an_end  # the play went on after a go ended and lost control again
    for stretch in record.stretches:
        assert game.made_in[stretch.earlier.id] == game.made_in[stretch.state.id], stretch
    record.release(game)
    assert set(game.states) == {start.id}


@pytest.mark.parametrize("where", ["wait", "load"])
def test_ac2_an_error_in_the_wait_or_the_load_lets_go_every_state_but_the_start(
    where: str,
) -> None:
    game = connected()
    start = started(game)

    def fail(name: str, args: tuple[Any, ...]) -> None:
        if where == "wait" and name == "advance" and args == (BACK_CHECK,):
            raise FailedError
        if where == "load" and name == "load" and args == (start.id,):
            raise FailedError

    game.fail = fail
    with pytest.raises(GoblinError) as raised:
        long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    game.fail = None
    assert isinstance(raised.value.__cause__, FailedError)  # the emulator's error, raised
    assert set(game.states) == {start.id}
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 3 ---------------------------------------------------------------------------------------


def test_ac3_ways_with_a_start_a_bad_start_and_a_bad_restart_are_refused() -> None:
    game = connected()
    start = started(game)
    way = SimpleNamespace()
    a_way = PlayStart(Frame(0), (), (), Frame(0), 20, 30)
    for bad in (
        lambda: long_play(game, SIGN, MOVES, frames=100, start=start, ways=(a_way,)),
        lambda: long_play(game, SIGN, MOVES, frames=100, start="g1"),  # type: ignore[arg-type]
        lambda: long_play(game, SIGN, MOVES, frames=100, start=way),  # type: ignore[arg-type]
        lambda: find_setback(game, SIGN, MOVES, rounds=(100,), restart=1),  # type: ignore[arg-type]
        lambda: find_setback(game, SIGN, MOVES, rounds=(100,), restart=None),  # type: ignore[arg-type]
    ):
        with pytest.raises(InvalidValueError):
            bad()
    assert game.frame == 0
    assert game.advances == []
    assert set(game.states) == {start.id}


# --- AC 4: records made by hand -----------------------------------------------------------------

AWAY_ = "away"  # a check away; its stretch closes at the next check in control
PRESS = "press"  # a check away in a stretch the lab pressed its way back at


def end(value: int) -> tuple[str, int]:
    """The go's end: a check not in control with byte 0 at ``value``; the next number is the
    check at the starting point."""
    return ("end", value)


def story(*tokens: int | str | tuple[str, int], size: int = 2) -> PlayRecord:
    """A record of one area "RAM": each number a check in control with byte 0 at that value
    (the other bytes 0); each ``AWAY_`` or ``PRESS`` a check away with the last value; each
    ``end(v)`` the go's end. Stretches as the long play makes them."""
    checks: list[Check] = []
    stretches: list[Stretch] = []
    handle = StateHandle("kept")
    last_held: int | None = None
    opened: int | None = None
    pressed = False
    value = 0
    for token in tokens:
        index = len(checks)
        if isinstance(token, tuple):
            value = token[1]
            checks.append(Check(index * 100, False, {"RAM": bytes([value] + [0] * (size - 1))}))
            if opened is None and last_held is not None:
                opened = last_held
            if opened is not None:
                stretches.append(Stretch(opened, index, False, 1800, handle, handle, ended=True))
            opened, last_held, pressed = None, None, False
            continue
        if isinstance(token, str):
            checks.append(Check(index * 100, False, {"RAM": bytes([value] + [0] * (size - 1))}))
            if opened is None and last_held is not None:
                opened = last_held
            pressed = pressed or token == PRESS
            continue
        value = token
        checks.append(Check(index * 100, True, {"RAM": bytes([value] + [0] * (size - 1))}))
        if opened is not None:
            stretches.append(Stretch(opened, index, pressed, 0, handle, handle))
            opened, pressed = None, False
        last_held = index
    return PlayRecord(tuple(checks), tuple(stretches), len(checks) * 100, 1, False)


def candidate(**fields: Any) -> SetbackCandidate:
    whole: dict[str, Any] = {
        "region": "RAM",
        "address": 0,
        "rises": 0,
        "big_falls": 0,
        "in_control": 0,
        "ended_falls": 0,
    }
    whole.update(fields)
    return SetbackCandidate(**whole)


def only(record: PlayRecord) -> SetbackCandidate:
    found = setback_candidates(record)
    assert len(found) == 1, found
    return found[0]


def test_ac4a_a_fall_by_itself_and_one_at_a_go_end_are_a_candidate() -> None:
    record = story(3, AWAY_, 2, AWAY_, end(1), 3)
    assert [s.ended for s in record.stretches] == [False, True]
    assert only(record) == candidate(
        falls=2,
        ended_falls=1,
        fell_at=(0,),
        lowest=1,
        highest=3,
        fell_from=3,  # T-751d
    )


def test_ac4b_falls_only_at_two_goes_ends_are_none() -> None:
    record = story(1, AWAY_, end(0), 1, AWAY_, end(0), 1)
    assert [s.ended for s in record.stretches] == [True, True]
    assert setback_candidates(record) == ()


def test_ac4c_the_staircase_does_not_run_on_into_the_next_go() -> None:
    # a fall by itself, the go ends with no change, and the next go starts where it ended
    record = story(3, AWAY_, 2, AWAY_, end(2), 2, AWAY_, 1)
    assert [s.ended for s in record.stretches] == [False, True, False]
    assert setback_candidates(record) == ()
    # the same with control back by itself in place of the go's end is a staircase
    assert only(story(3, AWAY_, 2, AWAY_, 2, AWAY_, 1)).falls == 2


def goes_with(change: int, count: int = 10) -> list[int | str | tuple[str, int]]:
    """``count`` goes from 5, each ending with the value at ``change`` (a rise or big fall)."""
    tokens: list[int | str | tuple[str, int]] = []
    for _ in range(count):
        tokens += [5, AWAY_, end(change)]
    return tokens


@pytest.mark.parametrize("at_end", [60, 5 - SMALL_FALL - 1 + 10], ids=["rise", "big fall"])
def test_ac4d_a_rise_or_big_fall_at_a_go_end_is_on_neither_side(at_end: int) -> None:
    if at_end < 5:
        at_end = 0  # a fall of 5 from 5 is small; a big fall needs a higher start
    start = 40 if at_end == 0 else 5
    tokens: list[int | str | tuple[str, int]] = []
    for _ in range(10):
        tokens += [start, AWAY_, end(at_end)]
    staircase: list[int | str | tuple[str, int]] = [start, AWAY_, start - 1, AWAY_, start - 2]
    assert IN_CONTROL_SHARE == (1, 10)
    found = only(story(*tokens, *staircase))
    assert (found.falls, found.ended_falls, found.fell_at) == (2, 0, (10, 11))
    assert (found.rises, found.big_falls) == ((10, 0) if at_end > start else (0, 10))
    # one change in control: (1 + 0) * 10 > 2 * 1, not kept; were the ten on the side for, it
    # would be (1 * 10 <= 12); were they against, the value without it would not be kept either
    moved: list[int | str | tuple[str, int]] = [start, start + 1, AWAY_, start, AWAY_, start - 1]
    assert setback_candidates(story(*tokens, *moved)) == ()


def test_ac4e_a_rise_across_a_stretch_control_came_back_from_counts_against() -> None:
    assert setback_candidates(story(5, AWAY_, 4, AWAY_, 3, AWAY_, 6)) == ()
    assert only(story(5, AWAY_, 4, AWAY_, 3)).falls == 2


def main_rule(record: PlayRecord) -> tuple[SetbackCandidate, ...]:
    """``candidates`` as on ``main`` before T-751b (T-748d7's rule), on the whole table."""
    if not record.checks or not record.stretches:
        return ()
    held = np.array([c.held for c in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    by_itself = np.array([not s.pressed for s in record.stretches], dtype=bool)[:, None]
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, SetbackCandidate]] = []
    for order, name in enumerate(record.checks[0].memory):
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8) for c in record.checks]
        ).astype(np.int16)
        if values.shape[1] == 0:
            continue

        # Updated on purpose by T-754c: 0 then 255 is -1, and a change that is not then a small
        # fall onto the first check's value is none; the lines were:
        #     in_control = (values[1:] != values[:-1])[steps].sum(axis=0)
        #     step_change = (values[1:] - values[:-1])[steps]
        #     change = afters - befores
        def wrapped_and_reset(
            b: npt.NDArray[np.int16], a: npt.NDArray[np.int16], start: npt.NDArray[np.int16]
        ) -> npt.NDArray[np.int16]:
            c = np.where((b == 0) & (a == 255), -1, a - b)
            again = (c != 0) & ~((c < 0) & (c >= -SMALL_FALL)) & (a == start)
            return np.where(again, 0, c).astype(np.int16)

        step_change = wrapped_and_reset(values[:-1][steps], values[1:][steps], values[0])
        in_control = (step_change != 0).sum(axis=0)
        # Updated on purpose by T-754a (plan change 2): the small falls in control
        small_in = ((step_change < 0) & (step_change >= -SMALL_FALL)).sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = wrapped_and_reset(befores, afters, values[0])
        small = (change < 0) & (change >= -SMALL_FALL) & by_itself
        falls = small.sum(axis=0)
        rises = (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        other = (((change > 0) | (change < -SMALL_FALL)) & by_itself).sum(axis=0)
        new_go = ((change != 0) & ~by_itself).sum(axis=0)
        # Updated on purpose by T-754a (plan change 2); the line was:
        # kept = (falls >= 2) & ((in_control + other) * whole <= (falls + new_go) * share)
        against = np.where(small_in <= falls, in_control - small_in, in_control) + other
        kept = (falls >= 2) & (against * whole <= (falls + new_go) * share)
        # the staircase as on main
        last_small = np.zeros(values.shape[1], dtype=bool)
        last_after = np.zeros(values.shape[1], dtype=np.int16)
        stairs = np.zeros(values.shape[1], dtype=bool)
        for before, after, fell in zip(befores, afters, small, strict=True):
            changed = before != after
            stairs |= fell & last_small & (last_after == before)
            last_small = np.where(changed, fell, last_small)
            last_after = np.where(changed, after, last_after)
        kept &= stairs
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for address in np.flatnonzero(kept).tolist():
            found.append(
                (
                    order,
                    SetbackCandidate(
                        name,
                        address,
                        int(falls[address]),
                        int(rises[address]),
                        int(big_falls[address]),
                        int(in_control[address]),
                        tuple(np.flatnonzero(small[:, address]).tolist()),
                        int(lowest[address]),
                        int(highest[address]),
                        # Updated on purpose by T-754a (plan change 2): the new field
                        fell_in_control=int(small_in[address]),
                    ),
                )
            )
    found.sort(key=lambda item: (-item[1].falls, item[1].in_control, item[0], item[1].address))
    return tuple(c for _, c in found)


def random_record(seed: int) -> PlayRecord:
    """A random record with no stretch that ended a go: values stay, fall a little, rise or
    fall far, in control and away; some stretches pressed."""
    rng = random.Random(seed)
    count = rng.randint(2, 80)
    tokens_held = [rng.random() < 0.6 for _ in range(count)]
    size = rng.randint(1, 8)
    values = [rng.randint(60, 200) for _ in range(size)]
    checks: list[Check] = []
    stretches: list[Stretch] = []
    handle = StateHandle("kept")
    last_held: int | None = None
    opened: int | None = None
    pressed = False
    for index, held in enumerate(tokens_held):
        chance = 0.03 if held else 0.35
        for i in range(size):
            if rng.random() < chance:
                values[i] = max(0, min(255, values[i] + rng.choice((-1, -1, -2, -20, 3))))
        checks.append(Check(index * 100, held, {"RAM": bytes(values)}))
        if held:
            if opened is not None:
                stretches.append(Stretch(opened, index, pressed, 0, handle, handle))
                opened = None
            last_held = index
        elif opened is None and last_held is not None:
            opened, pressed = last_held, rng.random() < 0.2
    return PlayRecord(tuple(checks), tuple(stretches), count * 100, 1, False)


@pytest.mark.parametrize("seed", range(60))
def test_ac4f_with_no_go_end_the_rule_is_mains(seed: int) -> None:
    record = random_record(seed)
    assert not any(s.ended for s in record.stretches)
    found = setback_candidates(record)
    # T-751d: fell_from is new; main's rule has none
    assert tuple(dataclasses.replace(c, fell_from=0) for c in found) == main_rule(record)
    assert all(c.ended_falls == 0 for c in found)
    for c in found:  # the highest value before a fall control came back from
        tops = [
            record.checks[record.stretches[i].before].memory["RAM"][c.address] for i in c.fell_at
        ]
        assert c.fell_from == max(tops)


def test_ac4f_the_random_records_give_candidates_and_none() -> None:
    found = [main_rule(random_record(seed)) for seed in range(60)]
    assert sum(1 for f in found if f) >= 5
    assert sum(1 for f in found if not f) >= 5


# --- AC 5 ---------------------------------------------------------------------------------------


def test_ac5_the_proof_tries_only_stretches_control_came_back_from() -> None:
    game = connected()
    start = started(game)
    record = long_play(game, SIGN, MOVES, frames=6_000, seed=3, start=start)
    assert record is not None
    try:
        best = setback_candidates(record)[0]
        assert (best.region, best.address) == ("RAM", COUNT)
        assert best.ended_falls >= 1
        ended = {i for i, s in enumerate(record.stretches) if s.ended}
        assert not ended & set(best.fell_at)
        game.loads.clear()
        proof = setbacks.prove(game, SIGN, record, best, MOVES)
        assert proof.verdict is ProofVerdict.PROVED
        tried = set(game.loads)
        assert not tried & {record.stretches[i].state.id for i in ended}
        assert tried & {record.stretches[i].state.id for i in best.fell_at}
    finally:
        record.release(game)


def test_ac5_find_setback_from_a_start_hands_it_on_and_proves_the_count() -> None:
    game = connected()
    found = find_setback(game, SIGN, MOVES, rounds=(6_000, 6_000), restart=True)
    assert found is not None
    played = found.rounds[0]
    assert played.ended >= 1
    assert played.by_press == 0
    assert found.found is not None
    best, proof = found.found
    assert (best.region, best.address, proof.verdict) == ("RAM", COUNT, ProofVerdict.PROVED)
    assert game.started_by_press == 0
    assert game.a_waiting == 0
    assert game.states == {}
    assert game.writes == 0
    claim = found.claim()
    assert f"and at {best.ended_falls:,} of the {played.ended:,} times a go ended" in claim


# --- AC 6: the claims ---------------------------------------------------------------------------

COUNT_CANDIDATE = SetbackCandidate("RAM", COUNT, 11, 2, 0, 1, (0, 1, 3, 5), 190, 200, 4)


def round_of(**fields: Any) -> SetbackRound:
    whole: dict[str, Any] = {
        "frames": 60_000,
        "seed": 0,
        "played": 60_000,
        "checks": 600,
        "stretches": 20,
        "by_press": 3,
        "not_back": False,
        "candidates": (COUNT_CANDIDATE,),
        "proofs": (SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200),),
        "ended": 5,
    }
    whole.update(fields)
    return SetbackRound(**whole)


def test_ac6_found_with_goes_ended() -> None:
    # S = 20 - 3 - 5 = 12, G = 5, F = 11 - 4 = 7, E = 4
    assert SetbackSearch((round_of(),)).claim() == (
        "RAM 0x0003 goes down at a setback: in a long play of 60,000 frames it fell at 7 of the "
        "12 times the game gave control back by itself and at 4 of the 5 times a go ended, and "
        "changed 1 times while in control; avoiding the setback at 2 of them kept it the same"
    )


def test_ac6_found_with_no_go_ended_is_as_before() -> None:
    plain = SetbackCandidate("RAM", COUNT, 11, 2, 0, 1, (0, 1, 3, 5), 190, 200)
    played = round_of(ended=0, candidates=(plain,))
    assert SetbackSearch((played,)).claim() == (
        "RAM 0x0003 goes down at a setback: in a long play of 60,000 frames it fell at 11 of the "
        "17 times the game gave control back by itself and changed 1 times while in control; "
        "avoiding the setback at 2 of them kept it the same"
    )


def test_ac6_no_candidate_with_goes_ended() -> None:
    # S = 12, G = 5, T = 17
    played = round_of(candidates=(), proofs=())
    assert SetbackSearch((played,)).claim() == (
        "not found: no value fell at two or more of the 17 times the lab lost control (12 times "
        "the game gave control back by itself, 5 times a go ended) in 60,000 frames of play"
    )
    assert SetbackSearch((played,)).to_finding().claim == SetbackSearch((played,)).claim()


def test_ac6_no_candidate_with_no_go_ended_is_as_before() -> None:
    played = round_of(candidates=(), proofs=(), ended=0)
    assert SetbackSearch((played,)).claim() == (
        "not found: no value fell at two or more of the 17 times the game gave control back by "
        "itself in 60,000 frames of play"
    )


def test_ac6_the_other_wordings_stay() -> None:
    never = round_of(stretches=0, by_press=0, ended=0, candidates=(), proofs=())
    assert SetbackSearch((never,)).claim() == (
        "not found: the lab never lost control in 60,000 frames of play"
    )
    shown = round_of(
        proofs=(SetbackProof(ProofVerdict.NOT_SHOWN, (0,), 12, 6, 0, 0, 6, 1_200),),
    )
    assert SetbackSearch((shown,)).claim() == (
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them"
    )


# --- T-751d AC 1: the highest value it fell from with control given back --------------------


@pytest.mark.parametrize(
    ("tokens", "fell_from", "highest"),
    [
        # a count 2, 1, 0 that shows 255 after a go's end, then a new go from 2
        ((2, AWAY_, 1, AWAY_, 0, AWAY_, end(255), 2, AWAY_, 1), 2, 255),
        # a fall at a go's end from 6 does not count
        ((6, AWAY_, end(5), 3, AWAY_, 2, AWAY_, 1), 3, 6),
        # a fall across a pressed stretch from 6 does not count
        ((6, PRESS, 3, AWAY_, 2, AWAY_, 1), 3, 6),
        # 9, reached only by a rise (at a go's end), does not count
        ((3, AWAY_, 2, AWAY_, 1, AWAY_, end(9)), 3, 9),
    ],
    ids=["255 after the go's end", "a fall at a go's end", "a pressed fall", "a rise"],
)
def test_t751d_ac1_fell_from_is_the_highest_value_before_a_fall_control_came_back_from(
    tokens: tuple[int | str | tuple[str, int], ...], fell_from: int, highest: int
) -> None:
    found = only(story(*tokens))
    assert (found.fell_from, found.highest) == (fell_from, highest)


def test_t751d_ac1_fell_from_is_the_last_field_and_0_by_default() -> None:
    # Updated on purpose by T-754a (plan change 2): fell_in_control is now the last field; was:
    # assert list(SetbackCandidate.__dataclass_fields__)[-1] == "fell_from"
    assert list(SetbackCandidate.__dataclass_fields__)[-2:] == ["fell_from", "fell_in_control"]
    assert SetbackCandidate("RAM", 0, 2, 0, 0, 0, (0, 1), 0, 3).fell_from == 0


# --- T-751d AC 2: the first go's end and every go's end of the round's long play --------------

TWO_GOES = (3, AWAY_, 2, AWAY_, AWAY_, end(1), 3, AWAY_, 2, AWAY_, end(1), 3)


def test_t751d_ac2_the_first_go_end_and_the_go_ends_of_a_record() -> None:
    # checks 0 to 11 at 0, 100, ... 1,100: a fall by itself (0 to 2), a go ended (2 to 5), a fall
    # by itself (6 to 8), a go ended (8 to 10)
    record = story(*TWO_GOES)
    assert [(s.before, s.after, s.ended) for s in record.stretches] == [
        (0, 2, False),
        (2, 5, True),
        (6, 8, False),
        (8, 10, True),
    ]
    assert setbacks._goes(record) == ((200, 500, 1), (500, 1_000))
    assert setbacks._goes(story(3, AWAY_, 2, AWAY_, 1)) == (None, ())
    # a pressed stretch before the first go's end is not one control came back from by itself
    assert setbacks._goes(story(3, PRESS, 3, AWAY_, 2, AWAY_, end(1), 3)) == ((400, 600, 1), (600,))


def test_t751d_ac2_the_round_and_the_finding_keep_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    game = connected()
    kept = game.save_state()  # the stretches' states, held by the record until it is let go
    record = story(*TWO_GOES)
    record = PlayRecord(
        record.checks,
        tuple(
            Stretch(s.before, s.after, s.pressed, s.waited, kept, kept, s.ended)
            for s in record.stretches
        ),
        60_000,
        1,
        False,
    )
    plays: list[dict[str, Any]] = []

    def played(*_args: Any, **kwargs: Any) -> PlayRecord:
        plays.append(kwargs)
        return record

    proof = SetbackProof(ProofVerdict.PROVED, (0, 2), 12, 6, 0, 0, 6, 1_200)
    monkeypatch.setattr(setbacks, "long_play", played)
    monkeypatch.setattr(setbacks, "prove", lambda *_a, **_k: proof)
    found = find_setback(game, SIGN, MOVES, rounds=(60_000,), seed=4, restart=True)
    assert found is not None
    (played_round,) = found.rounds
    assert (played_round.first_end, played_round.go_ends) == ((200, 500, 1), (500, 1_000))
    assert plays[0]["seed"] == 4
    # Updated on purpose by T-752b (plan step 2: Round gains a new last field ``also``);
    # was: assert list(SetbackRound.__dataclass_fields__)[-2:] == ["first_end", "go_ends"]
    assert list(SetbackRound.__dataclass_fields__)[-3:] == ["first_end", "go_ends", "also"]
    finding = found.to_finding()
    details = finding.evidence[0].details
    assert {k: details[k] for k in ("seed", "fell_from", "ended", "first_end", "go_ends")} == {
        "seed": 4,
        "fell_from": 3,
        "ended": 2,
        "first_end": (200, 500, 1),
        "go_ends": (500, 1_000),
    }
    assert finding.claim == found.claim()  # its words don't change
    book = Notebook(game.game_id())
    book.record(finding)
    place = setback_place(book)
    assert place is not None
    assert place[1] == details
    with GameStore(tmp_path, game.game_id()) as store:
        book.save(store)
        again = Notebook.load(store)
    back = again.get(SETBACK)
    assert back is not None
    assert back.evidence[0].details == details
    again_place = setback_place(again)
    assert again_place is not None
    assert again_place[1]["first_end"] == (200, 500, 1)
    assert again_place[1]["go_ends"] == (500, 1_000)


def test_t751d_ac2_a_round_with_no_go_ended_has_none() -> None:
    game = connected()
    found = find_setback(game, SIGN, MOVES, rounds=(200,), restart=True)
    assert found is not None
    assert found.rounds[0].ended == 0
    assert (found.rounds[0].first_end, found.rounds[0].go_ends) == (None, ())
