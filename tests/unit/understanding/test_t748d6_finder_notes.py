"""T-748d6 step 4b (AC 8a), from T-748d5's build and check: a round whose long play stopped
because nothing got the lab back into play says so in the "not found" claim; and tests that pin
what T-748d5's check found not pinned (the ways back handed to the second round, ``prove``'s
seed, ``Round.played`` of a play that stopped, the claim's count of changes in control,
``setback_place`` of a finding not confirmed, the finder's moves made with what buttons do
together).

Every game here is scripted in the test; nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.player import moves as real_moves
from ai_goblin_gamer.understanding import (
    Confidence,
    Notebook,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    find_setback,
    setback_place,
    setbacks,
)

GAME = GameId("TEST", "crc32", "0748d6b1")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "A"))
LEFT, RIGHT, UP, A = BUTTONS
# The bytes: what part of the game it is in, the place Right and Left steer, a clock that runs
# in play, the count that falls by one when the character is caught, the frames left away.
PHASE, PLACE, CLOCK, COUNT, AWAY_LEFT = range(5)
SIZE = 8
PLAY, AWAY, WAITING = range(3)
AWAY_FRAMES = 150
GO = 3  # "goes" (T-748d7): the count at the start of each go
SIGN = (("RAM", PLACE, "Right", "Left"),)
# The finder's moves here never hold A: only the way back's search presses it.
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (LEFT, UP), (RIGHT, UP))


class Caught(EmulatorAdapter):
    """In play from frame 0: Right raises ``PLACE`` and Left lowers it, one a frame, and the
    clock runs. Holding Up gets the character caught: ``COUNT`` falls by one and the pad steers
    nothing for ``AWAY_FRAMES`` frames. Then, by ``back``: "itself", play again; "press", it
    waits until A is held; "never", it never comes back; "goes" (T-748d7), the count starts at
    ``GO`` and the game comes back by itself, but when the count has run out to 0 the go has
    ended: it waits until A is held, and the next go starts with the count at ``GO``."""

    def __init__(self, back: str = "itself") -> None:
        super().__init__()
        self.back = back
        self.ram = bytearray(SIZE)
        self.ram[PLACE], self.ram[COUNT] = 100, GO if back == "goes" else 200
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.writes = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), BUTTONS)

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
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[PHASE] == WAITING:
            if A in self.held:
                ram[PHASE] = PLAY
                if self.back == "goes":
                    ram[COUNT] = GO  # a new go
            return
        if ram[PHASE] == AWAY:
            if self.back == "never":
                return
            ram[AWAY_LEFT] -= 1
            if ram[AWAY_LEFT] == 0:
                ram[PHASE] = PLAY if self.back == "itself" else WAITING
                if self.back == "goes":
                    ram[PHASE] = WAITING if ram[COUNT] == 0 else PLAY
            return
        if UP in self.held:
            ram[COUNT] = (ram[COUNT] - 1) % 256
            ram[PHASE], ram[AWAY_LEFT] = AWAY, AWAY_FRAMES
            return
        ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
        ram[CLOCK] = (ram[CLOCK] + 1) % 256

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
        handle = StateHandle(f"c{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(back: str = "itself") -> Caught:
    game = Caught(back)
    game.connect()
    return game


class Seen:
    """Every long play (its ways handed) and record, and every proof (its seed and verdict)."""

    def __init__(self) -> None:
        self.ways: list[tuple[Any, ...]] = []
        self.records: list[Any] = []
        self.seeds: list[object] = []
        self.verdicts: list[ProofVerdict] = []


def spied(monkeypatch: pytest.MonkeyPatch, *, first_round_shows_nothing: bool) -> Seen:
    """Spies on ``long_play`` and ``prove``; with ``first_round_shows_nothing``, every proof of
    the first round is made ``NOT_SHOWN`` so that a second round is played."""
    seen = Seen()
    play, prove = setbacks.long_play, setbacks.prove

    def play_spy(adapter: Any, opposed: Any, moves: Any, **options: Any) -> Any:
        seen.ways.append(tuple(options.get("ways", ())))
        record = play(adapter, opposed, moves, **options)
        seen.records.append(record)
        return record

    def prove_spy(
        adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any
    ) -> Any:
        seen.seeds.append(k.get("seed", "not given"))
        proof = prove(adapter, opposed, record, candidate, *a, **k)
        if first_round_shows_nothing and len(seen.records) == 1:
            proof = dataclasses.replace(proof, verdict=ProofVerdict.NOT_SHOWN)
        seen.verdicts.append(proof.verdict)
        return proof

    monkeypatch.setattr(setbacks, "long_play", play_spy)
    monkeypatch.setattr(setbacks, "prove", prove_spy)
    return seen


# --- (i) the claim of a round that stopped -------------------------------------------------------


def test_a_round_that_stopped_says_so_in_the_claim_and_played_is_the_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = spied(monkeypatch, first_round_shows_nothing=False)
    game = connected("never")
    found = find_setback(game, SIGN, MOVES, rounds=(20_000,))
    assert found is not None
    (played,) = found.rounds
    (record,) = seen.records
    assert record.not_back is True
    assert played.not_back is True
    # Round.played is the record's frames, short of the frames asked for (T-748d5's check)
    assert played.played == record.frames
    assert played.played < played.frames == 20_000
    assert played.candidates == ()
    stretches = played.stretches
    assert stretches == len(record.stretches)
    if stretches == 0:
        why = f"the lab never lost control in {played.played:,} frames of play"
    else:
        why = (
            # Updated on purpose by T-748d7: the claim counts the times the game gave control
            # back by itself. Old lines:
            # f"no value fell at two or more of the {stretches:,} times the lab lost control in "
            # f"{played.played:,} frames of play"
            f"no value fell at two or more of the {stretches - played.by_press:,} times the "
            f"game gave control back by itself in {played.played:,} frames of play"
        )
    assert found.claim() == (
        f"not found: {why}; the long play stopped after {played.played:,} frames: nothing got "
        "the lab back into play"
    )
    finding = found.to_finding()
    assert finding.claim == found.claim()
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.evidence[0].details["not_back"] is True
    assert game.states == {}
    assert game.writes == 0


def by_hand(**round_fields: Any) -> SetbackSearch:
    """A search of one round with one candidate (RAM 0x0003), of the test's own."""
    candidate = SetbackCandidate("RAM", COUNT, 3, 2, 0, 9, (0, 1, 2), 190, 200)
    proof = SetbackProof(ProofVerdict.NOT_SHOWN, (), 10, 0, 0, 0, 10, 1_000)
    fields: dict[str, Any] = {
        "frames": 60_000,
        "seed": 0,
        "played": 41_234,
        "checks": 413,
        "stretches": 5,
        "by_press": 1,
        "not_back": True,
        "candidates": (candidate,),
        "proofs": (proof,),
    }
    fields.update(round_fields)
    return SetbackSearch((SetbackRound(**fields),))


def test_the_stopped_claim_by_hand_for_each_kind_and_not_when_it_did_not_stop() -> None:
    tail = "; the long play stopped after 41,234 frames: nothing got the lab back into play"
    assert by_hand().claim() == (
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        f"show which one counts them{tail}"
    )
    # Updated on purpose by T-748d7: 5 stretches, 1 by a press: 4 by itself. Old lines:
    # assert by_hand(candidates=(), proofs=()).claim() == (
    #     "not found: no value fell at two or more of the 5 times the lab lost control in 41,234 "
    #     f"frames of play{tail}"
    # )
    assert by_hand(candidates=(), proofs=()).claim() == (
        "not found: no value fell at two or more of the 4 times the game gave control back by "
        f"itself in 41,234 frames of play{tail}"
    )
    assert by_hand(stretches=0, candidates=(), proofs=()).claim() == (
        f"not found: the lab never lost control in 41,234 frames of play{tail}"
    )
    assert by_hand(not_back=False).claim() == (
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them"
    )
    # an earlier round that stopped is not the last round's reason
    first = by_hand().rounds[0]
    last = dataclasses.replace(first, not_back=False, seed=1)
    assert "stopped" not in SetbackSearch((first, last)).claim()


# --- (ii) what T-748d5's check found not pinned ---------------------------------------------------


def test_the_second_round_is_given_the_ways_back_the_first_ended_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = spied(monkeypatch, first_round_shows_nothing=True)
    # Updated on purpose by T-748d7 (plan change 1): the count's falls are ones the game comes
    # back from by itself, and a press is needed only where a go ends (under T-748d7's rule a
    # game that needs a press after every catch has no candidate). The old line:
    # game = connected("press")
    game = connected("goes")
    found = find_setback(game, SIGN, MOVES, rounds=(6_000, 6_000))
    assert found is not None
    assert len(seen.records) == 2
    for record in seen.records:  # both kinds of stretch in both rounds
        assert {s.pressed for s in record.stretches} == {False, True}
    kept = seen.records[0].ways
    assert kept  # the first round needed a press to get back, and kept the way
    assert seen.ways == [(), tuple(kept)]
    assert found.found is not None  # the second round proved it
    assert game.states == {}
    assert game.writes == 0


def test_prove_is_given_the_finders_seed_in_every_round(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = spied(monkeypatch, first_round_shows_nothing=True)
    game = connected()
    found = find_setback(game, SIGN, MOVES, rounds=(3_000, 3_000), seed=7)
    assert found is not None
    assert len(found.rounds) == 2
    assert len(seen.seeds) >= 2
    assert seen.seeds == [7] * len(seen.seeds)


def test_the_claim_counts_the_changes_in_control_not_the_rises() -> None:
    candidate = SetbackCandidate("RAM", COUNT, 4, 2, 0, 9, (0, 1, 2, 3), 190, 200)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    played = SetbackRound(60_000, 0, 60_000, 600, 6, 1, False, (candidate,), (proof,))
    assert candidate.in_control != candidate.rises
    # Updated on purpose by T-748d7: 6 stretches, 1 by a press: 5 by itself. Old lines:
    # assert SetbackSearch((played,)).claim() == (
    #     "RAM 0x0003 goes down at a setback: in a long play of 60,000 frames it fell at 4 of the "
    #     "6 times the lab lost control and changed 9 times while in control; avoiding the setback "
    #     "at 2 of them kept it the same"
    # )
    assert SetbackSearch((played,)).claim() == (
        "RAM 0x0003 goes down at a setback: in a long play of 60,000 frames it fell at 4 of the "
        "5 times the game gave control back by itself and changed 9 times while in control; "
        "avoiding the setback at 2 of them kept it the same"
    )


def test_setback_place_is_none_for_a_finding_not_confirmed() -> None:
    candidate = SetbackCandidate("RAM", COUNT, 4, 0, 0, 0, (0, 1, 2, 3), 190, 200)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    played = SetbackRound(60_000, 0, 60_000, 600, 6, 1, False, (candidate,), (proof,))
    finding = SetbackSearch((played,)).to_finding()
    book = Notebook(GAME)
    book.record(finding)
    assert setback_place(book) is not None
    others = [c for c in Confidence if c is not Confidence.CONFIRMED]
    assert others
    for confidence in others:
        book = Notebook(GAME)
        book.record(dataclasses.replace(finding, confidence=confidence))
        assert setback_place(book) is None


def test_the_finders_moves_are_made_with_what_buttons_do_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learned = object()  # what the lab learned of buttons together, as the notebook gives it
    asked: list[dict[str, Any]] = []

    def moves_spy(buttons: Any, frames: int, **options: Any) -> Any:
        asked.append({"frames": frames, **options})
        return real_moves(buttons, frames, leave_out=options.get("leave_out", ()))

    handed: list[Any] = []

    def find_spy(adapter: Any, opposed: Any, moves: Any, **options: Any) -> None:
        handed.append(moves)

    monkeypatch.setattr(demonstration, "learned_together", lambda book: learned)
    monkeypatch.setattr(demonstration, "moves", moves_spy)
    monkeypatch.setattr(demonstration, "find_setback", find_spy)
    game = connected()
    nows: list[str] = []
    state = SimpleNamespace(
        adapter=game,
        notebook=Notebook(GAME),
        now=nows.append,
        settings=SimpleNamespace(setback_rounds=(1_000,)),
    )
    said = demonstration._find_setback(state)  # type: ignore[arg-type]
    assert said == demonstration.SETBACK_NOT_LOOKED
    assert len(asked) == 1
    assert asked[0]["together"] is learned
    assert asked[0]["frames"] == 1
    assert len(handed) == 1
