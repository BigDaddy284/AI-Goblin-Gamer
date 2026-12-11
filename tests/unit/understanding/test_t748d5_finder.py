"""T-748d5: the setback finder. From the start of play the lab plays a long while with its own
moves, picks the values that fall at its setbacks, proves the first it can by avoiding the
setback, and keeps the result as a finding with its evidence (``find_setback``); a longer round
when the first proves nothing. ``long_play`` says how far along it is (``progress``).

Every game here is scripted in the test; nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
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
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    FIND_ROUNDS,
    FIND_TRIED,
    LONG_CHECK,
    SETBACK,
    Confidence,
    EvidenceKind,
    Finding,
    Notebook,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    find_setback,
    long_play,
    setback_candidates,
    setback_place,
    setbacks,
)
from ai_goblin_gamer.understanding.setbacks import LONG_TOLD

GAME = GameId("TEST", "crc32", "0748d501")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down", "A"))
LEFT, RIGHT, UP, DOWN, A = BUTTONS
# The bytes: what part of the game it is in, the pad as last read, the place Right and Left
# steer, a clock that runs in play, the count that falls by one when the character is caught,
# the frames left away.
PHASE, PAD, PLACE, CLOCK, COUNT, AWAY_LEFT = range(6)
SIZE = 8
PLAY, AWAY = range(2)
AWAY_FRAMES = 150
SIGN = (("RAM", PLACE, "Right", "Left"),)
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (LEFT, A), (DOWN,), (RIGHT, A))
COUNT_NAMED = f"RAM 0x{COUNT:04X}"
Danger = Callable[[int, frozenset[Button]], bool]


class Falls(EmulatorAdapter):
    """A scripted game in play from frame 0. In play Right raises ``PLACE`` and Left lowers it,
    one a frame, and the clock runs. ``danger(frame, held)`` true: the character is caught at
    that game frame in play: ``COUNT`` falls by one (unless ``counts`` is False) and the game is
    away from play for ``AWAY_FRAMES`` frames (the pad steers nothing, the clock stops), then
    back by itself. Every write is counted; ``fail_after``: advancing fails after that many
    more frames."""

    def __init__(self, danger: Danger | None = None, *, counts: bool = True) -> None:
        super().__init__()
        self.danger, self.counts = danger, counts
        self.ram = bytearray(SIZE)
        self.ram[PLACE] = 100
        self.ram[COUNT] = 200
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.writes = 0
        self.fail_after: int | None = None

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
            if self.fail_after is not None:
                if self.fail_after == 0:
                    raise RuntimeError("the game stopped answering")
                self.fail_after -= 1
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        ram[PAD] = sum(1 << BUTTONS.index(b) for b in self.held)
        if ram[PHASE] == AWAY:
            ram[AWAY_LEFT] -= 1
            if ram[AWAY_LEFT] == 0:
                ram[PHASE] = PLAY
            return
        if self.danger is not None and self.danger(self.frame, self.held):
            if self.counts:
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
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(danger: Danger | None = None, **options: Any) -> Falls:
    game = Falls(danger, **options)
    game.connect()
    return game


def by_up(frame: int, held: frozenset[Button]) -> bool:
    """Caught whenever Up is held: doing nothing avoids it."""
    return UP in held


def by_up_late(frame: int, held: frozenset[Button]) -> bool:
    """Caught when Up is held from game frame 2,000 on."""
    return UP in held and frame >= 2000


def every_700(frame: int, held: frozenset[Button]) -> bool:
    """Caught at every 700th frame whatever is done: nothing avoids it."""
    return frame % 700 == 699


class Spies:
    """Every long play (its frames, seed, ways handed, and the game's frame and memory when it
    was asked) and every proof (its candidate)."""

    def __init__(self) -> None:
        self.plays: list[dict[str, Any]] = []
        self.proofs: list[SetbackCandidate] = []
        self.records: list[Any] = []


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> Spies:
    seen = Spies()
    play, prove = setbacks.long_play, setbacks.prove

    def play_spy(adapter: Any, opposed: Any, moves: Any, **options: Any) -> Any:
        seen.plays.append(
            {
                "frames": options["frames"],
                "seed": options["seed"],
                "ways": tuple(options.get("ways", ())),
                "at": (adapter.frame, bytes(adapter.ram)),
                "held": adapter.held,
                "moves": tuple(moves),
            }
        )
        record = play(adapter, opposed, moves, **options)
        seen.records.append(record)
        return record

    def prove_spy(
        adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any
    ) -> Any:
        seen.proofs.append(candidate)
        return prove(adapter, opposed, record, candidate, *a, **k)

    monkeypatch.setattr(setbacks, "long_play", play_spy)
    monkeypatch.setattr(setbacks, "prove", prove_spy)
    return seen


def search(game: Falls, **options: Any) -> SetbackSearch | None:
    return find_setback(game, SIGN, options.pop("moves", MOVES), **options)


def shown(proof: SetbackProof) -> SetbackProof:
    """A proof of the test's own that showed nothing."""
    return SetbackProof(ProofVerdict.NOT_SHOWN, (), 17, 0, 0, 0, 17, 1700)


# --- the constants and the types -----------------------------------------------------------------


def test_the_constants() -> None:
    assert SETBACK == "the value that goes down at a setback"
    assert FIND_ROUNDS == (60_000, 300_000)
    assert FIND_TRIED == 4
    assert LONG_TOLD == 50
    assert {f.name for f in dataclasses.fields(SetbackRound)} == {
        "frames",
        "seed",
        "played",
        "checks",
        "stretches",
        "by_press",
        "not_back",
        "candidates",
        "proofs",
        "ended",  # T-751b (plan step 2: Round gains a last field ``ended``); was not there
        "first_end",  # Updated on purpose by T-751d (plan step 2): new last fields
        "go_ends",
        "also",  # Updated on purpose by T-752b (plan step 2): a new last field; was not there
    }
    assert [f.name for f in dataclasses.fields(SetbackSearch)] == ["rounds"]


# --- AC 1: long_play's progress ------------------------------------------------------------------


def told_by_hand(record: Any) -> list[tuple[int, int]]:
    """What progress must be told, from the record: at each multiple of ``LONG_TOLD`` the
    checks reach (the first check whose count reaches it), the frame of that check and the
    stretches closed by then; and at the end."""
    told: list[tuple[int, int]] = []
    reached = 0
    checks = record.checks
    i = 0
    while i < len(checks):
        # a way back makes two checks at the same frame: they are told as one
        last = i
        while last + 1 < len(checks) and checks[last + 1].frame == checks[i].frame:
            last += 1
        count = last + 1
        if count // LONG_TOLD > reached:
            reached = count // LONG_TOLD
            closed = sum(1 for s in record.stretches if s.after <= last)
            told.append((checks[i].frame, closed))
        i = last + 1
    told.append((record.frames, len(record.stretches)))
    return told


def same_record(a: Any, b: Any) -> bool:
    return (
        [(c.frame, c.held, dict(c.memory)) for c in a.checks]
        == [(c.frame, c.held, dict(c.memory)) for c in b.checks]
        and [(s.before, s.after, s.pressed, s.waited) for s in a.stretches]
        == [(s.before, s.after, s.pressed, s.waited) for s in b.stretches]
        and (a.frames, a.alive_least, a.not_back) == (b.frames, b.alive_least, b.not_back)
    )


def test_ac1_told_at_checks_50_100_and_at_the_end_the_record_the_same() -> None:
    plain = connected(by_up)
    without = long_play(plain, SIGN, MOVES, frames=12_345, seed=2)
    game = connected(by_up)
    told: list[tuple[int, int]] = []
    record = long_play(game, SIGN, MOVES, frames=12_345, seed=2, progress=lambda *a: told.append(a))
    assert record is not None
    assert without is not None
    assert len(record.stretches) >= 5  # the play lost control: the stretches are counted
    assert same_record(record, without)
    assert told == told_by_hand(record)
    # by hand, the first: the 50th check is at play frame 4,900 (one every 100 from 0), unless
    # a way back made two checks before it
    assert told[0][0] <= (LONG_TOLD - 1) * LONG_CHECK
    assert told[-1] == (12_345, len(record.stretches))
    record.release(game)
    without.release(plain)


def test_ac1_a_short_play_is_told_only_at_the_end() -> None:
    game = connected()
    told: list[tuple[int, int]] = []
    record = long_play(game, SIGN, MOVES, frames=4_900, seed=0, progress=lambda *a: told.append(a))
    assert record is not None
    assert len(record.checks) == 49
    assert told == [(4_900, 0)]
    told.clear()
    record = long_play(game, SIGN, MOVES, frames=4_901, seed=0, progress=lambda *a: told.append(a))
    assert record is not None
    assert len(record.checks) == 50
    assert told == [(4_900, 0), (4_901, 0)]


def test_ac1_an_error_in_progress_stops_the_play_states_let_go() -> None:
    game = connected(by_up)

    def boom(frames: int, stretches: int) -> None:
        raise RuntimeError("the window went away")

    with pytest.raises(RuntimeError, match="window went away"):
        long_play(game, SIGN, MOVES, frames=6_000, seed=2, progress=boom)
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


def test_ac1_progress_must_be_a_function() -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        long_play(game, SIGN, MOVES, frames=100, progress="yes")  # type: ignore[arg-type]
    assert game.frame == 0


# --- AC 2: found in the first round --------------------------------------------------------------


def test_ac2_found_in_the_first_round_the_second_never_played(spies: Spies) -> None:
    game = connected(by_up)
    game.advance_frames(37)  # the moment it is called at is not the game's first
    at = (game.frame, bytes(game.ram))
    found = search(game, rounds=(3_000, 5_000), seed=1)
    assert found is not None
    assert [p["frames"] for p in spies.plays] == [3_000]  # the second round never played
    assert len(found.rounds) == 1
    first = found.rounds[0]
    assert first.candidates[0].address == COUNT
    assert len(first.proofs) == 1
    assert first.proofs[0].verdict is ProofVerdict.PROVED
    assert found.found == (first.candidates[0], first.proofs[0])
    assert spies.plays[0]["at"] == at
    assert spies.plays[0]["seed"] == 1
    assert spies.plays[0]["ways"] == ()
    # back at the moment it was called at, no state left over, no button held, nothing written
    assert (game.frame, bytes(game.ram)) == at
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


# --- AC 3: nothing in the first round, found in the second ---------------------------------------


def test_ac3_found_in_the_second_round_from_the_same_moment(spies: Spies) -> None:
    game = connected(by_up_late)
    at = (game.frame, bytes(game.ram))
    found = search(game, rounds=(1_000, 4_000), seed=5)
    assert found is not None
    assert [(p["frames"], p["seed"]) for p in spies.plays] == [(1_000, 5), (4_000, 6)]
    assert [p["at"] for p in spies.plays] == [at, at]  # the state loaded: the same moment
    assert [p["held"] for p in spies.plays] == [frozenset(), frozenset()]
    assert spies.plays[1]["ways"] == spies.records[0].ways  # handed on
    first, second = found.rounds
    assert (first.frames, first.seed, first.played, first.stretches) == (1_000, 5, 1_000, 0)
    assert first.candidates == ()
    assert first.proofs == ()
    assert (second.frames, second.seed, second.played) == (4_000, 6, 4_000)
    assert second.stretches >= 2
    assert second.checks == len(spies.records[1].checks)
    assert second.by_press == sum(1 for s in spies.records[1].stretches if s.pressed)
    assert second.not_back is False
    assert found.found is not None
    assert found.found[0].address == COUNT
    assert (game.frame, bytes(game.ram)) == at
    assert game.states == {}


# --- AC 4: the candidates tried, in order --------------------------------------------------------


def test_ac4_the_first_not_shown_the_second_proved(
    spies: Spies, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = setbacks.candidates
    decoy: list[SetbackCandidate] = []

    # Updated on purpose by T-752b (plan step 2): candidates takes ``first`` too;
    # was: def two(record: Any) -> ...: found = real(record)
    def two(record: Any, first: Any = ()) -> tuple[SetbackCandidate, ...]:
        found = real(record, first)
        decoy.append(dataclasses.replace(found[0], address=PLACE))
        return (decoy[-1], *found)

    monkeypatch.setattr(setbacks, "candidates", two)
    prove = setbacks.prove

    def first_not_shown(
        adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any
    ) -> Any:
        proof = prove(adapter, opposed, record, candidate, *a, **k)
        return shown(proof) if candidate.address == PLACE else proof

    monkeypatch.setattr(setbacks, "prove", first_not_shown)
    game = connected(by_up)
    found = search(game, rounds=(3_000,))
    assert found is not None
    (only,) = found.rounds
    assert [c.address for c in only.candidates[:2]] == [PLACE, COUNT]
    assert [p.verdict for p in only.proofs] == [ProofVerdict.NOT_SHOWN, ProofVerdict.PROVED]
    assert [c.address for c in spies.proofs] == [PLACE, COUNT]
    assert found.found == (only.candidates[1], only.proofs[1])
    assert game.states == {}


def test_ac4_six_candidates_none_proved_only_the_first_four_tried(
    spies: Spies, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = setbacks.candidates

    # Updated on purpose by T-752b (plan step 2): candidates takes ``first`` too;
    # was: def six(record: Any) -> ...: first = real(record)[0]
    def six(record: Any, areas: Any = ()) -> tuple[SetbackCandidate, ...]:
        first = real(record, areas)[0]
        return tuple(dataclasses.replace(first, address=a) for a in range(6))

    monkeypatch.setattr(setbacks, "candidates", six)
    prove = setbacks.prove

    def none(adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any) -> Any:
        return shown(prove(adapter, opposed, record, candidate, *a, **k))

    monkeypatch.setattr(setbacks, "prove", none)
    game = connected(by_up)
    found = search(game, rounds=(3_000, 3_500))
    assert found is not None
    assert [len(r.proofs) for r in found.rounds] == [FIND_TRIED, FIND_TRIED]
    assert [len(r.candidates) for r in found.rounds] == [6, 6]
    assert [c.address for c in spies.proofs] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert found.found is None
    assert found.claim() == (
        "not found: 6 values fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them"
    )
    assert game.states == {}


# --- AC 5: each "not found" ----------------------------------------------------------------------


def not_found(found: SetbackSearch | None, claim: str) -> Finding:
    assert found is not None
    assert found.found is None
    assert found.claim() == claim
    finding = found.to_finding()
    assert finding.subject == SETBACK
    assert finding.claim == claim
    assert finding.confidence is Confidence.UNKNOWN
    assert len(finding.evidence) == len(found.rounds)
    for evidence, played in zip(finding.evidence, found.rounds, strict=True):
        assert evidence.kind is EvidenceKind.RECORDING
        assert evidence.supports is False
        details = evidence.details
        assert (details["frames"], details["seed"], details["played"]) == (
            played.frames,
            played.seed,
            played.played,
        )
        assert (details["checks"], details["stretches"], details["by_press"]) == (
            played.checks,
            played.stretches,
            played.by_press,
        )
        assert details["not_back"] is played.not_back
        assert len(details["candidates"]) == len(played.candidates)
        assert [p["verdict"] for p in details["proofs"]] == [p.verdict.name for p in played.proofs]
        assert [p["tries"] for p in details["proofs"]] == [p.tries for p in played.proofs]
    book = Notebook(GAME)
    book.record(finding)  # the notebook takes it
    assert book.get(SETBACK) == finding
    assert setback_place(book) is None
    return finding


def test_ac5_never_lost_control() -> None:
    game = connected()
    found = search(game, rounds=(1_000, 1_500))
    not_found(found, "not found: the lab never lost control in 1,500 frames of play")
    assert found is not None
    assert [r.stretches for r in found.rounds] == [0, 0]


def test_ac5_no_candidate() -> None:
    game = connected(by_up, counts=False)
    found = search(game, rounds=(3_000,))
    assert found is not None
    stretches = found.rounds[0].stretches
    assert stretches >= 2
    # Updated on purpose by T-748d7: the claim counts the times the game gave control back by
    # itself (S = stretches - by_press). Old lines:
    # not_found(
    #     found,
    #     f"not found: no value fell at two or more of the {stretches} times the lab lost control "
    #     "in 3,000 frames of play",
    # )
    by_itself = stretches - found.rounds[0].by_press
    not_found(
        found,
        f"not found: no value fell at two or more of the {by_itself} times the game gave control "
        "back by itself in 3,000 frames of play",
    )


def test_ac5_none_proved() -> None:
    game = connected(every_700)
    found = search(game, rounds=(6_000,))
    assert found is not None
    (only,) = found.rounds
    assert [c.address for c in only.candidates] == [COUNT]
    assert [p.verdict for p in only.proofs] == [ProofVerdict.NOT_SHOWN]
    not_found(
        found,
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        "show which one counts them",
    )


def test_ac5_one_refuted(monkeypatch: pytest.MonkeyPatch) -> None:
    prove = setbacks.prove

    def refuted(adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any) -> Any:
        proof = prove(adapter, opposed, record, candidate, *a, **k)
        return dataclasses.replace(proof, verdict=ProofVerdict.REFUTED)

    monkeypatch.setattr(setbacks, "prove", refuted)
    game = connected(by_up)
    found = search(game, rounds=(3_000,))
    assert found is not None
    count = len(found.rounds[0].candidates)
    assert count == 1
    finding = not_found(
        found,
        "not found: 1 value fell when the lab lost control, but avoiding the setback did not "
        f"show which one counts them; {COUNT_NAMED} also fell while the lab kept control",
    )
    assert finding.evidence[0].details["proofs"][0]["verdict"] == "REFUTED"


# --- AC 6: found: the finding --------------------------------------------------------------------


def test_ac6_the_finding_by_hand_kept_and_given_back(tmp_path: Path) -> None:
    game = connected(by_up)
    found = search(game, rounds=(3_000,))
    assert found is not None
    assert found.found is not None
    cand, proof = found.found
    played = found.rounds[0]
    finding = found.to_finding()
    assert finding.subject == SETBACK
    # Updated on purpose by T-748d7: S = stretches - by_press. Old lines:
    # assert finding.claim == (
    #     f"{COUNT_NAMED} goes down at a setback: in a long play of 3,000 frames it fell at "
    #     f"{cand.falls} of the {played.stretches} times the lab lost control and changed "
    #     f"{cand.in_control} times while in control; avoiding the setback at 2 of them kept it "
    #     "the same"
    # )
    assert finding.claim == (
        f"{COUNT_NAMED} goes down at a setback: in a long play of 3,000 frames it fell at "
        f"{cand.falls} of the {played.stretches - played.by_press} times the game gave control "
        f"back by itself and changed {cand.in_control} times while in control; avoiding the "
        "setback at 2 of them kept it the same"
    )
    assert finding.confidence is Confidence.CONFIRMED
    recording, experiment = finding.evidence
    assert recording.kind is EvidenceKind.RECORDING
    assert recording.supports
    assert dict(recording.details) == {
        "named": COUNT_NAMED,
        "region": "RAM",
        "address": COUNT,
        "size": 1,
        "min": cand.lowest,
        "max": cand.highest,
        "falls": cand.falls,
        "rises": cand.rises,
        "big_falls": cand.big_falls,
        "in_control": cand.in_control,
        "frames": 3_000,
        "checks": played.checks,
        "stretches": played.stretches,
        "by_press": played.by_press,
        # Updated on purpose by T-751d (plan step 2): the five new keys
        "seed": played.seed,
        "fell_from": cand.fell_from,
        "ended": played.ended,
        "first_end": played.first_end,
        "go_ends": played.go_ends,
        "also": (),  # Updated on purpose by T-752b (plan step 2): the new key, empty with no tie
    }
    assert cand.highest == 200
    assert cand.lowest <= 200 - cand.falls  # a fall in a stretch still open at the end counts
    assert experiment.kind is EvidenceKind.EXPERIMENT
    assert experiment.supports
    assert experiment.trials == proof.tries
    assert dict(experiment.details) == {
        "places": proof.places,
        "tries": proof.tries,
        "kept_same": proof.kept_same,
        "kept_fell": proof.kept_fell,
        "kept_rose": proof.kept_rose,
        "lost": proof.lost,
        "frames": proof.frames,
    }
    assert proof.frames == proof.tries * 100
    book = Notebook(GAME)
    book.record(finding)
    with GameStore(tmp_path, GAME) as store:
        book.save(store)
        again = Notebook.load(store)
    assert again.get(SETBACK) == finding
    place = setback_place(again)
    assert place is not None
    assert place[0] == COUNT_NAMED
    assert (place[1]["region"], place[1]["address"], place[1]["size"]) == ("RAM", COUNT, 1)


def test_ac6_imported_or_damaged_gives_none() -> None:
    game = connected(by_up)
    found = search(game, rounds=(3_000,))
    assert found is not None
    finding = found.to_finding()
    book = Notebook(GAME)
    book.record(dataclasses.replace(finding, imported=True))
    assert setback_place(book) is None
    recording, experiment = finding.evidence
    for broken in (
        {k: v for k, v in recording.details.items() if k != "address"},
        {**recording.details, "address": "0x0004"},
        {**recording.details, "named": 4},
        {**recording.details, "size": True},
    ):
        damaged = dataclasses.replace(recording, details=broken)
        book = Notebook(GAME)
        book.record(dataclasses.replace(finding, evidence=(damaged, experiment)))
        assert setback_place(book) is None
    assert setback_place(Notebook(GAME)) is None
    with pytest.raises(InvalidValueError):
        setback_place("book")  # type: ignore[arg-type]


# --- AC 7: refused, no sign, errors --------------------------------------------------------------


def test_ac7_no_usable_sign_none_nothing_played(spies: Spies) -> None:
    game = connected(by_up)
    found = find_setback(game, (), MOVES, rounds=(1_000,))
    assert found is None
    assert game.frame == 0
    assert game.states == {}
    assert spies.proofs == []
    assert game.writes == 0


@pytest.mark.parametrize(
    "rounds",
    [(), [], (0,), (1_000, 0), (-5,), (1.5,), (True,), ("1000",), "1000", None, 1000, b"x"],
)
def test_ac7_bad_rounds_refused_before_anything(rounds: object, spies: Spies) -> None:
    game = connected(by_up)
    with pytest.raises(InvalidValueError):
        find_setback(game, SIGN, MOVES, rounds=rounds)  # type: ignore[arg-type]
    assert (game.frame, game.made, spies.plays) == (0, 0, [])


@pytest.mark.parametrize(
    "case", ["moves empty", "moves text", "unknown button", "seed", "seed bool", "progress"]
)
def test_ac7_bad_moves_seed_progress_refused_before_anything(case: str, spies: Spies) -> None:
    game = connected(by_up)
    options: dict[str, Any] = {"rounds": (1_000,)}
    moves: Any = MOVES
    if case == "moves empty":
        moves = ()
    elif case == "moves text":
        moves = "Left"
    elif case == "unknown button":
        moves = ((Button("Turbo"),),)
    elif case == "seed":
        options["seed"] = 1.0
    elif case == "seed bool":
        options["seed"] = True
    else:
        options["progress"] = "say"
    with pytest.raises(InvalidValueError):
        find_setback(game, SIGN, moves, **options)
    assert (game.frame, game.made, spies.plays) == (0, 0, [])


def test_ac7_an_error_in_a_play_puts_everything_back() -> None:
    game = connected(by_up)
    game.advance_frames(11)
    at = (game.frame, bytes(game.ram))
    game.fail_after = 2_500
    with pytest.raises(AdapterError, match="stopped answering"):
        search(game, rounds=(3_000,))
    game.fail_after = None
    assert (game.frame, bytes(game.ram)) == at
    assert game.states == {}
    assert game.held == frozenset()
    assert game.writes == 0


def test_ac7_an_error_in_a_proof_releases_the_record(
    spies: Spies, monkeypatch: pytest.MonkeyPatch
) -> None:
    prove = setbacks.prove

    def fails(adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any) -> Any:
        spies.proofs.append(candidate)
        adapter.set_buttons((UP,))
        adapter.advance_frames(30)
        raise RuntimeError("the proof broke")

    monkeypatch.setattr(setbacks, "prove", fails)
    game = connected(by_up)
    at = (game.frame, bytes(game.ram))
    with pytest.raises(RuntimeError, match="proof broke"):
        search(game, rounds=(3_000,))
    assert len(spies.records) == 1
    assert spies.records[0].stretches  # the record held states, now let go
    assert game.states == {}
    assert (game.frame, bytes(game.ram)) == at
    assert game.held == frozenset()
    assert game.writes == 0
    del prove


# --- AC 8: what the finder says as it goes -------------------------------------------------------


def test_ac8_the_progress_texts_of_two_rounds_with_one_proof(spies: Spies) -> None:
    game = connected(by_up_late)
    said: list[str] = []
    found = search(game, rounds=(1_000, 6_000), progress=said.append)
    assert found is not None
    second = spies.records[1]
    cand = found.rounds[1].candidates[0]
    middle = told_by_hand(second)[:-1]
    assert len(middle) == 1  # the 50th check, before the end
    frame, lost = middle[0]
    stretches = len(second.stretches)
    assert said == [
        "long play 1 of 2: 1,000 frames",
        "long play 1 of 2: 1,000 of 1,000 frames, control lost 0 times",
        "long play 2 of 2: 6,000 frames",
        f"long play 2 of 2: {frame:,} of 6,000 frames, control lost {lost} times",
        f"long play 2 of 2: 6,000 of 6,000 frames, control lost {stretches} times",
        f"proving {COUNT_NAMED} (fell at {cand.falls} of {stretches} times control was lost)",
    ]
    assert len(found.rounds[1].proofs) == 1


def test_ac8_thousands_are_written_with_separators() -> None:
    game = connected()
    said: list[str] = []
    search(game, rounds=(12_000,), progress=said.append)
    assert said[0] == "long play 1 of 1: 12,000 frames"
    assert said[1].startswith("long play 1 of 1: 4,900 of 12,000 frames, control lost 0 times")
    assert said[-1] == "long play 1 of 1: 12,000 of 12,000 frames, control lost 0 times"


def test_the_candidates_are_the_records_own() -> None:
    """The finder's candidates are the lab's ``candidates`` of the round's record."""
    game = connected(by_up)
    record = long_play(game, SIGN, MOVES, frames=3_000, seed=0)
    assert record is not None
    mine = setback_candidates(record)
    record.release(game)
    found = search(connected(by_up), rounds=(3_000,))
    assert found is not None
    assert found.rounds[0].candidates == mine
