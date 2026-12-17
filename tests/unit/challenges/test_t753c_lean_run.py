"""T-753c: a counted run keeps, for every frame, only the memory it is judged on.

The game here is the tests' own: a small area (SMALL) holds the level, health and a timer;
a large one (BIG, 100,000 bytes) changes a byte every frame and is named by no finding; a
third writable area (EXTRA) and an area that can't be written (ROM) stand beside them.
Two levels of 60 frames; a hazard when the timer reaches 10, 30 and 50 takes one health
unless Down is held. The run's and the replay's recordings keep the named areas only; the
check that thinking ahead came back to the same moment still compares every writable area.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunMoment,
    play_counted_run,
    prove_counted_run,
    watching_runs,
)
from ai_goblin_gamer.challenges import runs as runs_module
from ai_goblin_gamer.challenges.runs import judged_areas
from ai_goblin_gamer.cheats import CheatEngine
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
from ai_goblin_gamer.ui.end_card import NOT_NAMED, EndCard, count_hits, end_card
from ai_goblin_gamer.ui.run_strip import StripTracker
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    watch_role,
)

GAME = GameId("TEST", "crc32", "0753c0c0")
LEVEL, HEALTH, TIMER = range(3)
LENGTH = 60
BIG_SIZE = 100_000
DOWN, RIGHT = Button("Down"), Button("Right")
AREAS = (
    MemoryRegion("SMALL", 16, writable=True),
    MemoryRegion("BIG", BIG_SIZE, writable=True),
    MemoryRegion("EXTRA", 16, writable=True),
    MemoryRegion("ROM", 8, writable=False),
)
EVERY = ("SMALL", "BIG", "EXTRA")  # what a counted run recorded before T-753c


class Lean(EmulatorAdapter):
    def __init__(self, areas: tuple[MemoryRegion, ...] = AREAS) -> None:
        super().__init__()
        self.areas = areas
        self.mem = {a.name: bytearray(a.size) for a in areas}
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[dict[str, bytes], int]] = {}
        self.reads: list[tuple[str, int, int]] = []
        self._reset()

    def _reset(self) -> None:
        for data in self.mem.values():
            data[:] = bytes(len(data))
        if "SMALL" in self.mem:
            self.mem["SMALL"][LEVEL], self.mem["SMALL"][HEALTH] = 1, 5
        self.frame = 0
        self.held = frozenset()

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), self.areas, (DOWN, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            small = self.mem.get("SMALL")
            if small is not None:
                small[TIMER] += 1
                if small[TIMER] % 20 == 10 and DOWN not in self.held:
                    small[HEALTH] = max(small[HEALTH] - 1, 0)
                if small[TIMER] >= LENGTH:
                    small[TIMER] = 0
                    small[LEVEL] = min(small[LEVEL] + 1, 200)
            big = self.mem.get("BIG")
            if big is not None:
                big[(self.frame * 7) % (BIG_SIZE - 1)] ^= 0x5A
                big[BIG_SIZE - 1] = self.frame & 0xFF  # a byte that changes every frame

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append((region, address, length))
        return bytes(self.mem[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.mem[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = ({k: bytes(v) for k, v in self.mem.items()}, self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        mem, self.frame = self.states[handle.id]
        for name, data in mem.items():
            self.mem[name][:] = data

    def _do_power_on(self) -> None:
        self._reset()


def connected(areas: tuple[MemoryRegion, ...] = AREAS) -> Lean:
    game = Lean(areas)
    game.connect()
    return game


def finding(
    subject: str,
    details: dict[str, Any],
    level: Confidence = Confidence.CONFIRMED,
    claim: str = "seen",
) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def small(address: int, **extra: object) -> dict[str, Any]:
    return {"region": "SMALL", "address": address, "size": 1, "order": None, **extra}


def level_finding() -> Finding:
    details = small(LEVEL, value_subject="SMALL 0x0000", after=2)
    return finding(END_OF_LEVEL, details, Confidence.HIGH, "a level ends when SMALL 0x0000 goes up")


def health_finding(region: str = "SMALL", level: Confidence = Confidence.CONFIRMED) -> Finding:
    details = {**small(HEALTH, named="SMALL 0x0001", role=Role.HEALTH.value), "region": region}
    return finding(Role.HEALTH.subject, details, level, "SMALL 0x0001 is health")


def lab_notebook(health: Finding | None = None) -> Notebook:
    book = Notebook(GAME)
    book.record(level_finding())
    book.record(health if health is not None else health_finding())
    return book


def careful(record: FrameRecord) -> Iterable[Button] | None:
    return (DOWN, RIGHT)


def careless(record: FrameRecord) -> Iterable[Button] | None:
    return (RIGHT,)


class HitOnce:
    """Takes the first hazard, then dodges the rest."""

    def __init__(self, game: Lean) -> None:
        self.game = game

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        return (DOWN, RIGHT) if self.game.mem["SMALL"][HEALTH] < 5 else (RIGHT,)


NO_DAMAGE = Challenge("no damage", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
NO_REWINDS = Challenge(
    "no damage, no rewinds", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_REWINDS))
)
FINISH_ONLY = Challenge("finish the first level", Finish.LEVEL)


def run_and_prove(
    game: Lean, notebook: Notebook, challenge: Challenge, player: object, **kwargs: Any
) -> tuple[CountedRun, list[FrameRecord]]:
    """Play and prove from power-on; returns the proven run and the replay's records."""
    engine = CheatEngine(game)
    run = play_counted_run(game, engine, notebook, challenge, player, **kwargs)  # type: ignore[arg-type]
    replayed: list[FrameRecord] = []
    proven = prove_counted_run(game, engine, notebook, run, watch=replayed.append)
    return proven, replayed


@pytest.fixture
def every_area(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record every area as before T-753c (for comparison)."""
    monkeypatch.setattr(runs_module, "judged_areas", lambda adapter, _book: EVERY)


# --- AC 1: the named areas, in the emulator's order ------------------------------------------


def test_ac1_the_run_and_the_replay_keep_the_named_areas_only() -> None:
    game = connected()
    run, replayed = run_and_prove(game, lab_notebook(), NO_DAMAGE, careful)
    assert run.proven
    assert judged_areas(game, lab_notebook()) == ("SMALL",)
    assert run.record is not None
    recording = run.record.recording
    assert recording.regions == ("SMALL",)
    assert all(tuple(r.memory) == ("SMALL",) for r in recording.records)
    assert len(replayed) == len(run.inputs)
    assert all(tuple(r.memory) == ("SMALL",) for r in replayed)


def test_ac1_the_emulators_order_not_the_notebooks() -> None:
    game = connected()
    book = Notebook(GAME)
    # Subjects sort EXTRA's finding before SMALL's: the emulator's order still wins.
    book.record(finding("a value", {"region": "EXTRA", "address": 0}))
    book.record(finding("b value", {"region": "SMALL", "address": 0}))
    assert judged_areas(game, book) == ("SMALL", "EXTRA")
    book.record(finding("c value", {"region": "BIG", "address": 9}))
    assert judged_areas(game, book) == ("SMALL", "BIG", "EXTRA")


def test_ac1_a_region_in_a_nested_detail_is_counted() -> None:
    game = connected()
    book = lab_notebook()
    also = {"kind": "setback", "also": ({"named": "EXTRA 0x0003", "region": "EXTRA"},)}
    book.record(finding("tied", also))
    assert judged_areas(game, book) == ("SMALL", "EXTRA")
    deeper = Notebook(GAME)
    deeper.record(finding("deep", {"place": {"inner": [{"x": 1}, {"region": "BIG"}]}}))
    assert judged_areas(game, deeper) == ("BIG",)
    # A region only in a contradicting piece of evidence, or under an older evidence, counts too:
    # any evidence of any finding.
    mixed = Notebook(GAME)
    evidence = (
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details={"a": 1}),
        Evidence(
            EvidenceKind.RECORDING,
            "not so",
            frames=(Frame(2),),
            supports=False,
            details={"region": "EXTRA"},
        ),
    )
    mixed.record(Finding("mixed", "seen", Confidence.GUESS, evidence))
    assert judged_areas(game, mixed) == ("EXTRA",)


def test_ac1_a_nested_region_reaches_the_recording() -> None:
    game = connected()
    book = lab_notebook()
    book.record(finding("tied", {"also": ({"region": "EXTRA", "address": 3},)}))
    run, replayed = run_and_prove(game, book, NO_DAMAGE, careful)
    assert run.record is not None
    assert run.record.recording.regions == ("SMALL", "EXTRA")
    assert all(tuple(r.memory) == ("SMALL", "EXTRA") for r in replayed)


def test_ac1_an_unknown_area_or_a_name_that_isnt_text_is_left_out() -> None:
    game = connected()
    book = lab_notebook()
    book.record(finding("elsewhere", {"region": "WRAM", "address": 1}))
    book.record(finding("odd", {"region": 7, "more": {"region": ["SMALL"]}}))
    assert judged_areas(game, book) == ("SMALL",)


@pytest.mark.parametrize(
    "book",
    [
        Notebook(GAME),
        "no region",
        "unknown only",
    ],
)
def test_ac1_a_notebook_naming_none_records_todays_areas(book: object) -> None:
    game = connected()
    notebook = Notebook(GAME)
    if book == "no region":
        notebook.record(finding("plain", {"address": 1, "kind": "x"}))
    elif book == "unknown only":
        notebook.record(finding("elsewhere", {"region": "WRAM"}))
    assert judged_areas(game, notebook) == EVERY  # the writable ones, ROM left out
    run = play_counted_run(game, CheatEngine(game), notebook, FINISH_ONLY, careful, max_frames=5)
    assert run.record is not None
    assert run.record.recording.regions == EVERY


def test_ac1_with_no_writable_area_every_area_is_todays() -> None:
    areas = (MemoryRegion("SMALL", 16), MemoryRegion("ROM", 8))
    game = connected(areas)
    assert judged_areas(game, Notebook(GAME)) == ("SMALL", "ROM")
    assert judged_areas(game, lab_notebook()) == ("SMALL",)


def test_ac1_judged_areas_needs_a_notebook() -> None:
    with pytest.raises(InvalidValueError, match="Notebook"):
        judged_areas(connected(), "a notebook")  # type: ignore[arg-type]


# --- AC 2: the same verdicts and proofs as with every area recorded ---------------------------


def _both(
    notebook: Notebook, challenge: Challenge, player: object, monkeypatch: pytest.MonkeyPatch
) -> tuple[CountedRun, CountedRun]:
    lean, _ = run_and_prove(connected(), notebook, challenge, player)
    with monkeypatch.context() as patched:
        patched.setattr(runs_module, "judged_areas", lambda adapter, _book: EVERY)
        whole, _ = run_and_prove(connected(), notebook, challenge, player)
    assert lean.record is not None
    assert whole.record is not None
    assert lean.record.recording.regions != whole.record.recording.regions
    assert whole.record.recording.regions == EVERY
    return lean, whole


def _same(lean: CountedRun, whole: CountedRun) -> None:
    assert lean.verdict == whole.verdict
    assert lean.proof == whole.proof
    assert lean.inputs == whole.inputs
    assert lean.rewinds == whole.rewinds
    assert lean.looked_ahead == whole.looked_ahead
    assert lean.start == whole.start
    assert lean.start_frame == whole.start_frame


def test_ac2_a_passing_run_and_its_proof_as_with_every_area(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lean, whole = _both(lab_notebook(), NO_DAMAGE, careful, monkeypatch)
    _same(lean, whole)
    assert lean.verdict.outcome is Outcome.PASSED
    assert lean.proven
    assert lean.verdict.frame == Frame(LENGTH)
    assert lean.proof is not None
    assert lean.proof.reason == (
        f"{LENGTH} inputs replayed from power-on with no state loaded and nothing written; "
        "the referee gave the same verdict (passed)"
    )


def test_ac2_a_failing_run_as_with_every_area(monkeypatch: pytest.MonkeyPatch) -> None:
    lean, whole = _both(lab_notebook(), NO_DAMAGE, careless, monkeypatch)
    _same(lean, whole)
    assert lean.verdict.outcome is Outcome.FAILED
    assert lean.verdict.frame == Frame(10)
    assert lean.verdict.reason == "at frame 10: health (SMALL 0x0001) went down from 5 to 4"
    assert lean.proof is not None
    assert lean.proof.holds  # the same failure on replay


def test_ac2_a_run_that_cant_be_judged_as_with_every_area(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = lab_notebook(health_finding(level=Confidence.MEDIUM))
    lean, whole = _both(book, NO_DAMAGE, careful, monkeypatch)
    _same(lean, whole)
    assert lean.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert lean.verdict.reason == (
        "no damage: health is only medium, not confirmed (SMALL 0x0001 is health)"
    )


# --- AC 3: the same-moment check is as strong as before ---------------------------------------


class ComesBackChanged:
    """At frame 20 it thinks ahead: loads a state of the same frame whose only difference is a
    byte of the large area no finding names (or, with ``changed`` False, none at all)."""

    def __init__(self, game: Lean, *, changed: bool = True, at: int = 20) -> None:
        self.game, self.changed, self.at = game, changed, at

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        if record.frame == Frame(self.at):
            handle = self.game.save_state()
            self.game.advance_frames(3)  # an imagined future
            mem, frame = self.game.states[handle.id]
            if self.changed:
                big = bytearray(mem["BIG"])
                big[50_001] ^= 1  # never touched by the game itself
                mem = {**mem, "BIG": bytes(big)}
            self.game.states[handle.id] = (mem, frame)
            self.game.load_state(handle)
            assert self.game.current_frame() == record.frame
        return (DOWN, RIGHT)


def test_ac3_a_byte_of_the_large_unnamed_area_different_is_a_rewind() -> None:
    game = connected()
    player = ComesBackChanged(game)
    run = play_counted_run(game, CheatEngine(game), lab_notebook(), NO_REWINDS, player)
    assert run.rewinds == (Frame(20),)
    assert run.looked_ahead == (Frame(20),)
    assert len(run.inputs) == 20  # the run ends there
    assert run.verdict.outcome is Outcome.FAILED
    assert run.record is not None
    assert run.record.rewinds == (Frame(20),)
    assert run.record.recording.regions == ("SMALL",)  # BIG wasn't kept, yet it was compared


def test_ac3_as_today_with_every_area_recorded(every_area: None) -> None:
    game = connected()
    run = play_counted_run(
        game, CheatEngine(game), lab_notebook(), NO_REWINDS, ComesBackChanged(game)
    )
    assert run.rewinds == (Frame(20),)
    assert len(run.inputs) == 20


def test_ac3_coming_back_to_exactly_the_same_moment_is_not_a_rewind() -> None:
    game = connected()
    player = ComesBackChanged(game, changed=False)
    run = play_counted_run(game, CheatEngine(game), lab_notebook(), NO_REWINDS, player)
    assert run.rewinds == ()
    assert run.looked_ahead == (Frame(20),)
    assert run.passed


def test_ac3_the_latest_reading_is_renewed_after_every_step() -> None:
    """BIG's last byte changes every frame: a reading held from before would end the run with a
    rewind at its second frame; a look ahead late in the run compares with the latest."""
    game = connected()
    player = ComesBackChanged(game, changed=False, at=45)
    run = play_counted_run(game, CheatEngine(game), lab_notebook(), NO_REWINDS, player)
    assert run.rewinds == ()
    assert run.looked_ahead == (Frame(45),)
    assert len(run.inputs) == LENGTH
    assert run.passed
    changed = connected()
    run = play_counted_run(
        changed, CheatEngine(changed), lab_notebook(), NO_REWINDS, ComesBackChanged(changed, at=45)
    )
    assert run.rewinds == (Frame(45),)


def test_ac3_every_writable_area_is_read_whole_after_each_step() -> None:
    game = connected()
    run = play_counted_run(game, CheatEngine(game), lab_notebook(), NO_DAMAGE, careful)
    whole_big = [r for r in game.reads if r == ("BIG", 0, BIG_SIZE)]
    whole_extra = [r for r in game.reads if r == ("EXTRA", 0, 16)]
    whole_small = [r for r in game.reads if r == ("SMALL", 0, 16)]
    # After the first record and after each step: read once to hold (SMALL by the recorder,
    # its reading held); before each step: compared.
    steps = len(run.inputs)
    assert len(whole_big) == len(whole_extra) == len(whole_small) == 1 + steps + steps
    assert len(game.reads) == 3 * (1 + 2 * steps)  # nothing else read, nothing read twice
    assert not any(r[0] == "ROM" for r in game.reads)  # not writable: not recorded before either


def test_ac3_the_reads_are_as_many_as_with_every_area_recorded(every_area: None) -> None:
    game = connected()
    run = play_counted_run(game, CheatEngine(game), lab_notebook(), NO_DAMAGE, careful)
    assert len(game.reads) == 3 * (1 + 2 * len(run.inputs))


# --- AC 4: a value in an area the recording doesn't hold --------------------------------------


def test_ac4_a_rule_whose_value_isnt_recorded_cant_be_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = lab_notebook(health_finding(region="WRAM"))
    game = connected()
    assert judged_areas(game, book) == ("SMALL",)  # WRAM isn't the emulator's: left out
    lean, whole = _both(book, NO_DAMAGE, careless, monkeypatch)
    _same(lean, whole)
    assert lean.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert lean.verdict.reason == "health's memory (WRAM) wasn't recorded"  # today's words
    assert not lean.passed


# --- AC 5: the memory held ---------------------------------------------------------------------


def _kept(records: Iterable[FrameRecord]) -> int:
    return sum(len(data) for record in records for data in record.memory.values())


def test_ac5_two_thousand_frames_keep_only_the_named_areas_bytes() -> None:
    game = connected()
    book = Notebook(GAME)
    book.record(health_finding())  # no level value: the run goes on to max_frames
    run, replayed = run_and_prove(game, book, FINISH_ONLY, careful, max_frames=2_000)
    assert len(run.inputs) == 2_000
    assert run.rewinds == ()
    assert run.record is not None
    records = run.record.recording.records
    assert len(records) == 2_001
    assert _kept(records) == 2_001 * 16  # SMALL alone, not 2,001 x 100,032
    assert len(replayed) == 2_000
    assert _kept(replayed) == 2_000 * 16
    assert run.proof is not None
    assert run.proof.holds


def test_ac5_with_every_area_recorded_the_large_area_was_kept(every_area: None) -> None:
    game = connected()
    book = Notebook(GAME)
    book.record(health_finding())
    run = play_counted_run(game, CheatEngine(game), book, FINISH_ONLY, careful, max_frames=50)
    assert run.record is not None
    assert _kept(run.record.recording.records) == 51 * (16 + BIG_SIZE + 16)


# --- AC 6: the end card, the watch function and the interface ---------------------------------


def test_ac6_the_end_card_watch_and_run_strip_with_the_smaller_records() -> None:
    game = connected()
    book = lab_notebook()
    moments: list[RunMoment] = []
    watched: list[FrameRecord] = []
    engine = CheatEngine(game)
    with watching_runs(moments.append):
        run = play_counted_run(game, engine, book, FINISH_ONLY, HitOnce(game), watch=watched.append)
        run = prove_counted_run(game, engine, book, run)
    assert run.proven
    assert game.mem["SMALL"][HEALTH] == 4  # one hit taken, the rest dodged
    card = end_card(run, book)
    # T-755c: a challenge with no no-damage rule counts lives lost, and this notebook names no
    # lives. Before: assert card == EndCard(FINISH_ONLY.name, len(run.inputs), 1, "health")
    card_why = EndCard(FINISH_ONLY.name, len(run.inputs), None, why=NOT_NAMED, lives_lost=True)
    assert card == card_why
    health = watch_role(book, Role.HEALTH)
    assert health is not None
    assert run.record is not None
    assert count_hits(run.record.recording.records, health) == 1  # the count, on smaller records
    assert len(watched) == len(run.inputs)
    assert all(tuple(r.memory) == ("SMALL",) for r in watched)
    assert [m.replay for m in moments] == [False] * (LENGTH + 1) + [True] * (LENGTH + 1)
    assert all(tuple(m.record.memory) == ("SMALL",) for m in moments)
    tracker = StripTracker()
    strips = [tracker.see(m, book) for m in moments[: LENGTH + 1]]
    # T-755c: no health counter with no no-damage rule. Before: assert ... health_lost == 1
    assert strips[-1].health_lost is None
    assert strips[-1].shows_health is False
    assert strips[-1].frames == LENGTH
