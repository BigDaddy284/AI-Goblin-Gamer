"""What running out costs (T-512b2c, A-016), and steady countdowns; bounded (T-719)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatKind,
    RunOutOutcome,
    cheat_id,
    check_limits,
    find_running_out_costs,
    try_cheat,
)
from ai_goblin_gamer.cheats.running_out import (
    MOST_RUN_OUTS,
    RUN_OUT_FRAMES,
    RUN_OUT_LIMITS,
    run_out_order,
)
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.player import explore_inputs
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    Candidate,
    CandidateKind,
    Confidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    allowed_confidence,
    learn_controls,
    map_game,
    reach_play,
    value_places,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN, steady_countdown
from ai_goblin_gamer.understanding.relationships import Support
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512b2c00")
PAD, HEALTH, LIVES, TIMER, COINS, DYING = range(6)
DEATH = 12  # frames
NAMES = {a: f"RAM 0x{a:04X}" for a in range(8)}


class Drain(EmulatorAdapter):
    """Nothing hurts in this play, so health never runs out unless the lab makes it. At 0
    health (or 0 time) the player dies: a short death, then a life goes and health and time
    refill. Time counts down one step every 4 frames."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.ram[HEALTH], self.ram[LIVES], self.ram[TIMER], self.ram[COINS] = 3, 5, 200, 2
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if self.frame % 4 == 3 and ram[TIMER] > 0:
                ram[TIMER] -= 1
            if ram[DYING]:
                ram[DYING] -= 1
                if not ram[DYING]:
                    ram[LIVES] = max(ram[LIVES] - 1, 0)
                    ram[HEALTH], ram[TIMER] = 3, 200
            elif ram[HEALTH] == 0 or ram[TIMER] == 0:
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
        self.ram[:] = bytes(8)
        self.frame = 0


def value(address: int, low: int, high: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED, "RAM", address, 1, None, "moves", (), 100, {"min": low, "max": high}
    ).to_finding()


def notebook(*extra: Finding) -> Notebook:
    """What watching gave: health only ever seen full, time counting down, coins; lives was
    never seen to move, so it isn't a known value yet."""
    book = Notebook(GAME)
    for finding in (value(HEALTH, 3, 3), value(TIMER, 150, 200), value(COINS, 2, 2), *extra):
        book.record(finding)
    return book


def connected() -> Drain:
    game = Drain()
    game.connect()
    return game


PLAY: list[list[Button]] = [[] for _ in range(120)]


def test_running_out_of_health_costs_a_life() -> None:
    game, book = connected(), notebook()
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    by_cheat = {(r.value_subject, r.cheat.data[0]): r for r in results}
    at_zero = by_cheat[(NAMES[HEALTH], 0)]
    assert at_zero.outcome is RunOutOutcome.COSTS
    assert at_zero.costs == (NAMES[LIVES],)
    assert by_cheat[(NAMES[HEALTH], 3)].outcome is RunOutOutcome.NOTHING  # its lowest seen
    finding = at_zero.finding
    assert finding is not None
    assert finding.confidence is Confidence.CONFIRMED
    assert [e.with_cheats for e in finding.evidence] == [True, False]  # both halves (A-016)
    assert not finding.found_with_cheats
    lives = book.get(NAMES[LIVES])  # never seen moving in play: now a known value
    assert lives is not None
    assert lives.claim.startswith("it held still in play and went down only when RAM 0x")
    assert {e.kind for e in lives.evidence} == {EvidenceKind.EXPERIMENT}
    health_role, lives_role = book.get(Role.HEALTH.subject), book.get(Role.LIVES.subject)
    assert health_role is not None
    assert lives_role is not None
    assert (
        health_role.claim
        == f"{NAMES[HEALTH]} is health: when it runs out, {NAMES[LIVES]} goes down"
    )
    assert health_role.confidence is Confidence.CONFIRMED
    assert lives_role.claim.startswith(f"{NAMES[LIVES]} is lives")


def test_a_clock_that_costs_a_life_is_not_health() -> None:
    game, book = connected(), notebook()
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    timer = [r for r in results if r.value_subject == NAMES[TIMER] and r.cheat.data[0] == 0]
    assert timer[0].costs == (NAMES[LIVES],)  # true: time running out costs a life
    countdown = book.get(f"{COUNTDOWN}{NAMES[TIMER]}")
    assert countdown is not None
    assert "every 4 frames" in countdown.claim
    health_role = book.get(Role.HEALTH.subject)
    assert health_role is not None
    assert health_role.claim.startswith(f"{NAMES[HEALTH]} is health")


def test_holding_a_value_that_costs_nothing_records_nothing() -> None:
    game, book = connected(), notebook()
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    coins = [r for r in results if r.value_subject == NAMES[COINS]]
    assert {r.outcome for r in coins} == {RunOutOutcome.NOTHING}
    assert all(r.finding is None for r in coins)
    assert not [
        f for f in book if f.subject.startswith("relationship: ") and NAMES[COINS] in f.subject
    ]


def test_a_watched_coincidence_is_contradicted_by_the_experiment() -> None:
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=3) for k in range(2))
    watched = Relationship(
        RelationKind.AT_LIMIT,
        ((NAMES[COINS], "goes down"),),
        None,
        NAMES[HEALTH],
        "lowest",
        3,
        supports,
    ).to_finding()
    game, book = connected(), notebook(watched)
    find_running_out_costs(game, CheatEngine(game), book, PLAY)
    after = book.get(watched.subject)
    assert after is not None
    assert after.contradicted


def test_the_game_is_put_back_and_every_write_logged() -> None:
    game, book = connected(), notebook()
    game.advance_frames(2)
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    engine = CheatEngine(game)
    find_running_out_costs(game, engine, book, PLAY)
    assert not engine.any_on
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert set(game.states) == states
    assert all(w.source.startswith("cheat:") for w in game.write_log.records)


def test_pad_copies_are_not_held() -> None:
    copy = Finding(
        f"{INPUT_COPY}{NAMES[COINS]}",
        "every button changes it",
        Confidence.MEDIUM,
        value(COINS, 2, 2).evidence,
    )
    game, book = connected(), notebook(copy)
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    assert NAMES[COINS] not in {r.value_subject for r in results}


@pytest.mark.parametrize(
    "kwargs", [{"repeats": 1}, {"repeats": True}, {"inputs": []}, {"inputs": "AA"}]
)
def test_bad_arguments_refused(kwargs: dict[str, object]) -> None:
    game = connected()
    arguments: dict[str, object] = {"inputs": PLAY, **kwargs}
    inputs = arguments.pop("inputs")
    with pytest.raises(InvalidValueError):
        find_running_out_costs(game, CheatEngine(game), notebook(), inputs, **arguments)  # type: ignore[arg-type]


def test_steady_and_unsteady_falls() -> None:
    game = connected()
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    for _ in range(40):
        recorder.step([])
    play = recorder.recording
    place = {"region": "RAM", "address": TIMER, "size": 1, "order": None}
    assert steady_countdown([play], place) == 4
    game.ram[HEALTH] = 9
    recorder = Recorder(game, ["RAM"], screen=False)
    recorder.start()
    for k in range(40):
        if k in (3, 4, 20, 33):  # falls at uneven moments: something happening
            game.ram[HEALTH] -= 1
        recorder.step([])
    health = {"region": "RAM", "address": HEALTH, "size": 1, "order": None}
    assert steady_countdown([recorder.recording], health) is None


@pytest.mark.parametrize("seed", [13, 99, 7])
def test_practice_game_health_and_lives_named(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    frames = 900
    plays = [explore_inputs(adapter, book, frames) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=frames, plays=2), inputs=plays)
    engine = CheatEngine(adapter)
    check_limits(adapter, engine, book, frames=120)
    find_running_out_costs(adapter, engine, book, plays[0])
    copies = {f.subject.removeprefix(INPUT_COPY) for f in book if f.subject.startswith(INPUT_COPY)}
    named: dict[Role, object] = {}
    places: dict[Role, Mapping[str, Any]] = {}
    for role in (Role.HEALTH, Role.LIVES):
        finding = book.get(role.subject)
        assert finding is not None
        assert finding.confidence is Confidence.CONFIRMED, finding.claim
        assert any(e.kind is EvidenceKind.EXPERIMENT for e in finding.evidence)
        named[role] = finding.evidence[0].details["named"]
        places[role] = finding.evidence[0].details
    assert named[Role.HEALTH] != named[Role.LIVES]
    assert not set(named.values()) & copies
    assert not engine.any_on
    # A fresh experiment: holding the named health at 0 costs the named lives, and the same
    # play without the hold doesn't.
    health, lives = places[Role.HEALTH], places[Role.LIVES]
    hold = Cheat(
        "fresh",
        CheatKind.HOLD,
        health["region"],
        health["address"],
        bytes(health["size"]),
        str(named[Role.HEALTH]),
        "hold it at 0",
    )
    start = adapter.save_state()

    def lowest_lives(cheat: bool) -> tuple[int, int]:
        adapter.load_state(start)
        if cheat:
            engine.switch_on(hold)
        recorder = Recorder(adapter, [lives["region"]], screen=False)
        recorder.start()
        for held in plays[0]:
            recorder.step(held)
        engine.all_off()
        seen = [r.memory[lives["region"]][lives["address"]] for r in recorder.recording.records]
        return seen[0], min(seen)

    first, low = lowest_lives(cheat=False)
    assert low == first
    first, low = lowest_lives(cheat=True)
    assert low < first
    adapter.load_state(start)
    adapter.release_state(start)


def test_experiments_let_go_of_their_save_states() -> None:
    # Regression (found in T-512b2c): trying a cheat, checking a watched link and mapping
    # used to keep the start state they made.
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=3) for k in range(2))
    watched = Relationship(
        RelationKind.AT_LIMIT,
        ((NAMES[LIVES], "goes down"),),
        None,
        NAMES[HEALTH],
        "lowest",
        3,
        supports,
    ).to_finding()
    game, book = connected(), notebook(value(LIVES, 5, 5), watched)
    engine = CheatEngine(game)
    cheat = Cheat("hold", CheatKind.HOLD, "RAM", HEALTH, bytes([1]), NAMES[HEALTH], "hold it at 1")
    try_cheat(game, engine, cheat, frames=10)
    assert game.states == {}
    check_limits(game, engine, book, frames=30)
    assert game.states == {}
    map_game(game, Notebook(GAME), MappingSettings(play_frames=40, plays=2))
    assert game.states == {}


def test_t4_a_big_change_at_a_limit_is_neither_contradicted_nor_read() -> None:
    """T-711 T4 (AC 4): a watched "many values change at once when health is at 3": holding
    health there costs nothing, but the big change is not a value that goes down, so it is not
    looked up, not read, and not contradicted; every read is as without it."""
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=3) for k in range(2))
    watched = Relationship(
        RelationKind.AT_LIMIT, BIG_CHANGE, None, NAMES[HEALTH], "lowest", 3, supports
    ).to_finding()

    def reads_of(book: Notebook) -> list[tuple[str, int, int]]:
        game = connected()
        reads: list[tuple[str, int, int]] = []
        real = game._do_read_memory

        def counted(region: str, address: int, length: int) -> bytes:
            reads.append((region, address, length))
            return real(region, address, length)

        game._do_read_memory = counted  # type: ignore[method-assign]
        find_running_out_costs(game, CheatEngine(game), book, PLAY)
        return reads

    book = notebook(watched)
    assert reads_of(book) == reads_of(notebook())
    after = book.get(watched.subject)
    assert after == watched
    assert not after.contradicted


# --- T-717: any region name makes valid cheat ids -----------------------------------------------

ODD = "Odd (name) #2 / x"


class NamedDrain(Drain):
    """The same game, its memory area given another name."""

    def __init__(self, region: str) -> None:
        super().__init__()
        self.region = region

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion(self.region, 8, True),), (Button("A"),)
        )


def plain(text: str, region: str) -> str:
    """``text`` with the area's name, where it names a place, put the same way for any name."""
    return re.sub(rf"{re.escape(region)}(?= 0x)", "AREA", text)


Found = tuple[
    list[tuple[str, int, bytes, RunOutOutcome, tuple[str, ...], str]], dict[str, tuple[str, str]]
]


def found_with(region: str) -> Found:
    game = NamedDrain(region)
    game.connect()
    book = Notebook(GAME)
    for address, low, high in ((HEALTH, 3, 3), (TIMER, 150, 200), (COINS, 2, 2)):
        book.record(
            Candidate(
                CandidateKind.BOUNDED,
                region,
                address,
                1,
                None,
                "moves",
                (),
                100,
                {"min": low, "max": high},
            ).to_finding()
        )
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    assert results
    for r in results:
        assert r.cheat.id == cheat_id("runout", region, r.cheat.address, r.cheat.data[0])
        assert len(r.cheat.id) <= 48
    claims = {plain(f.subject, region): (f.confidence.value, plain(f.claim, region)) for f in book}
    seen = [
        (
            plain(r.value_subject, region),
            r.cheat.address,
            r.cheat.data,
            r.outcome,
            tuple(plain(c, region) for c in r.costs),
            plain(r.reason, region),
        )
        for r in results
    ]
    return seen, claims


def test_t4_an_odd_region_name_finds_what_a_plain_one_finds() -> None:
    odd, odd_claims = found_with(ODD)
    ram, ram_claims = found_with("ram")
    assert odd == ram
    assert odd_claims == ram_claims
    assert any(outcome is RunOutOutcome.COSTS for *_, outcome, _, _ in odd)
    assert "role: health" in odd_claims


# --- T-719: the running-out stage is ordered, bounded and says where it is ---------------------


def hold(subject: str, value: int) -> tuple[Cheat, int]:
    """A hold as ``_holds`` makes it, for ``run_out_order``."""
    cheat = Cheat(
        f"runout-{subject}-{value}",
        CheatKind.HOLD,
        "RAM",
        0,
        bytes([value]),
        subject,
        f"keep {subject} at {value}",
    )
    return cheat, value


def test_t1_run_out_order_written_out_by_hand_for_six_holds() -> None:
    """T1 (AC 1): fewer changes first (missing: 0); ties by fewer different values (missing:
    max - min + 1); the hold at 0 after the hold at the lowest seen of the same value."""
    places: dict[str, Mapping[str, Any]] = {
        "a": {"changes": 5, "distinct": 3, "min": 2, "max": 9},
        "b": {"changes": 5, "distinct": 2, "min": 0, "max": 7},
        "c": {"min": 1, "max": 4},  # no changes: 0; no distinct: 4 - 1 + 1 = 4
        "d": {"changes": 0, "min": 0, "max": 1},  # no distinct: 1 - 0 + 1 = 2
    }
    holds = [hold("a", 2), hold("a", 0), hold("b", 0), hold("c", 1), hold("c", 0), hold("d", 0)]
    order = [(c.finding, v) for c, v in run_out_order(holds, places)]
    assert order == [("d", 0), ("c", 1), ("c", 0), ("b", 0), ("a", 2), ("a", 0)]
    assert run_out_order(list(reversed(holds)), places) == run_out_order(holds, places)


def test_t1_run_out_order_with_no_count_of_values_last_and_ties_by_subject() -> None:
    """T1 (AC 1): a value with neither ``distinct`` nor ``min`` and ``max`` comes after those
    that have one; whole ties go by subject; a hold whose value has no place at all counts as
    no changes and no count of values."""
    places: dict[str, Mapping[str, Any]] = {
        "e": {"changes": 1, "min": 2},  # no count of values
        "f": {"changes": 1, "distinct": 200, "min": 3, "max": 250},
        "h": {"changes": 1, "distinct": 2, "min": 1, "max": 2},
        "g": {"changes": 1, "distinct": 2, "min": 1, "max": 2},
        "x": {"changes": 0, "distinct": 1, "min": 5, "max": 5},
    }
    holds = [hold("e", 2), hold("f", 3), hold("h", 1), hold("g", 1), hold("x", 5), hold("z", 4)]
    order = [c.finding for c, _ in run_out_order(holds, places)]
    assert order == ["x", "z", "g", "h", "f", "e"]


SIXTY = 60
FUEL, SPARE = 0, 1  # the value that runs out, and the one it costs (both among the sixty)
SIXTY_PLAY: list[list[Button]] = [[] for _ in range(120)]


class Sixty(EmulatorAdapter):
    """Sixty values in 64 bytes, defined here (no game facts). FUEL goes down by one at frames
    40 and 80 (5, 4, 3); while it is at 0, SPARE goes down every 10th frame; SPARE never moves
    otherwise; the 58 others count up by one every frame. Every frame advanced is counted."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(64)
        self.ram[FUEL], self.ram[SPARE] = 5, 7
        for address in range(2, SIXTY):
            self.ram[address] = address  # each from its own start, never 0
        self.frame = 0
        self.played = 0
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 64, True),), (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            self.frame += 1
            self.played += 1
            if self.frame % 40 == 0 and self.frame <= 80 and ram[FUEL] > 0:
                ram[FUEL] -= 1
            if ram[FUEL] == 0 and self.frame % 10 == 0 and ram[SPARE] > 0:
                ram[SPARE] -= 1
            for address in range(2, SIXTY):
                ram[address] = (ram[address] + 1) % 256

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
        self.ram[:] = bytes(64)
        self.frame = 0


def counted(address: int, low: int, high: int, changes: int, distinct: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED,
        "RAM",
        address,
        1,
        None,
        "moves",
        (),
        120,
        {"min": low, "max": high, "changes": changes, "distinct": distinct},
    ).to_finding()


def sixty_notebook() -> Notebook:
    """What watching 120 frames of play gave: FUEL changed twice and took 3 values, SPARE
    never changed, each of the others changed every frame."""
    book = Notebook(GAME)
    book.record(counted(FUEL, 3, 5, 2, 3))
    book.record(counted(SPARE, 7, 7, 0, 1))
    for address in range(2, SIXTY):
        book.record(counted(address, address, address + 120, 120, 121))
    return book


def sixty() -> Sixty:
    game = Sixty()
    game.connect()
    return game


def holds_of(book: Notebook) -> int:
    """How many holds the values make, worked out here: one at the lowest seen, and one at 0
    when the lowest seen is above 0."""
    lows = [f.evidence[0].details["min"] for f in book if f.subject.startswith("RAM 0x")]
    return sum(2 if low > 0 else 1 for low in lows)


def test_t2_the_costly_value_is_found_within_forty_holds() -> None:
    """T2 (AC 2): with most=40 the value that costs another is found, 40 holds are tried, the
    limits finding says the true numbers, and the frames played are within the bound."""
    game, book = sixty(), sixty_notebook()
    results = find_running_out_costs(game, CheatEngine(game), book, SIXTY_PLAY, most=40)
    assert len(results) == 40
    holds = holds_of(book)
    assert holds == 120  # every one of the sixty has its lowest seen above 0
    costly = [r for r in results if r.outcome is RunOutOutcome.COSTS]
    assert [(r.value_subject, r.cheat.data, r.costs) for r in costly] == [
        (NAMES[FUEL], bytes([0]), (NAMES[SPARE],))
    ]
    finding = book.get(RUN_OUT_LIMITS)
    assert finding is not None
    assert finding.claim == (
        f"tried 40 of {holds} holds, the values that changed least first; {holds - 40} not tried"
    )
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert finding.confidence is allowed_confidence((evidence,))
    assert evidence.details["holds"] == holds
    assert evidence.details["tried"] == 40
    assert evidence.details["not_tried"] == holds - 40
    # The frames: each hold's cheat is tested (60 frames, or the play if shorter, without and
    # with it, twice each) and then the play is played twice without and twice with it; the
    # countdown watch plays it once.
    play = len(SIXTY_PLAY)
    per_hold = 2 * 2 * min(play, 60) + 2 * 2 * play
    assert game.played <= 40 * per_hold + play
    assert game.played > 39 * (2 * 2 * min(play, 60))  # every one of the 40 was tried


def test_t3_a_clock_that_passes_the_bound_after_the_fifth_hold_stops_it() -> None:
    """T3 (AC 3): exactly 5 holds are tried and the finding says so."""
    game, book = sixty(), sixty_notebook()
    begun: list[str] = []

    def clock() -> float:
        return 0.0 if len(begun) < 5 else 601.0  # the bound passes once the 5th has begun

    results = find_running_out_costs(
        game, CheatEngine(game), book, SIXTY_PLAY, seconds=600.0, clock=clock, progress=begun.append
    )
    assert len(results) == 5
    assert len(begun) == 5
    holds = holds_of(book)
    finding = book.get(RUN_OUT_LIMITS)
    assert finding is not None
    assert finding.claim == (
        f"tried 5 of {holds} holds, the values that changed least first; {holds - 5} not tried"
    )


def test_t4_every_hold_tried_records_no_limits_and_replaces_an_earlier_one() -> None:
    """T4 (AC 4): no limits finding when every hold was tried; one kept from before (here, from
    a search cut short) is replaced by one that says every hold was tried."""
    game, book = connected(), notebook()
    holds = holds_of(notebook())
    assert holds == 6  # health at 3 and 0, time at 150 and 0, coins at 2 and 0
    results = find_running_out_costs(game, CheatEngine(game), book, PLAY)
    assert len(results) == holds
    assert book.get(RUN_OUT_LIMITS) is None
    game, book = connected(), notebook()
    find_running_out_costs(game, CheatEngine(game), book, PLAY, most=2)
    cut = book.get(RUN_OUT_LIMITS)
    assert cut is not None
    assert (
        cut.claim == f"tried 2 of {holds} holds, the values that changed least first; 4 not tried"
    )
    find_running_out_costs(game, CheatEngine(game), book, PLAY)
    after = book.get(RUN_OUT_LIMITS)
    assert after is not None
    assert after.claim == f"tried every hold, {holds} of {holds}"
    assert after.confidence is allowed_confidence(after.evidence)


class Pressed(Drain):
    """The same game, keeping every set of buttons the lab pressed, with the number of frames
    played before it, and counting the frames."""

    def __init__(self) -> None:
        super().__init__()
        self.pressed: list[tuple[int, frozenset[Button]]] = []
        self.played = 0

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.pressed.append((self.played, pressed))

    def _do_advance_frames(self, count: int) -> None:
        self.played += count
        super()._do_advance_frames(count)


def frames_for(watch: int, play: int, holds: int, failed: int = 0) -> int:
    """The frames the stage plays, worked out here: the countdown watch plays all ``watch``
    frames of the inputs once (T-719's plan change); each hold's cheat is tested on 60 frames
    (or ``play``, if shorter) without and with it, twice each; each that works is then played
    on ``play`` frames twice with it.

    Updated on purpose by T-741 (Part B1): the plays without a cheat, ``play`` frames twice,
    are played once per search (when there is a hold), not by each hold that works. Before
    T-741 this was ``watch + holds * 2 * 2 * min(play, 60) + (holds - failed) * 2 * 2 * play``.
    """
    without = 2 * play if holds else 0
    return watch + without + holds * 2 * 2 * min(play, 60) + (holds - failed) * 2 * play


def test_t5_only_the_first_frames_of_the_inputs_are_played() -> None:
    """T5 (AC 5): with 120 frames of inputs and ``frames=50``, each hold plays only the first
    50: the button held from frame 50 on is pressed only in the countdown watch, which comes
    first and plays all 120, and the frames are those of 50 per hold."""
    game, book = Pressed(), notebook()
    game.connect()
    inputs = [[] if k < 50 else [Button("A")] for k in range(120)]
    results = find_running_out_costs(game, CheatEngine(game), book, inputs, frames=50)
    with_a = [played for played, p in game.pressed if Button("A") in p]
    assert with_a  # the countdown watch played them
    assert max(with_a) < 120  # and nothing after it did
    assert len(results) == 6
    failed = sum(1 for r in results if r.reason == "the cheat didn't hold it")
    assert game.played == frames_for(120, 50, len(results), failed)


def test_t5_fewer_inputs_than_frames_plays_them_all() -> None:
    """T5 (AC 5): 30 frames of inputs, the last with a button held, and the default bound of
    300: all 30 are played by every hold, the last one too."""
    game, book = Pressed(), notebook()
    game.connect()
    inputs: list[list[Button]] = [[] for _ in range(29)] + [[Button("A")]]
    results = find_running_out_costs(game, CheatEngine(game), book, inputs)
    assert RUN_OUT_FRAMES == 300
    with_a = [played for played, p in game.pressed if Button("A") in p]
    assert any(played >= 30 for played in with_a)  # a hold's play pressed it, not only the watch
    failed = sum(1 for r in results if r.reason == "the cheat didn't hold it")
    assert game.played == frames_for(30, 30, len(results), failed)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": 0},
        {"frames": True},
        {"frames": 1.5},
        {"most": 0},
        {"most": False},
        {"seconds": 0},
        {"seconds": -1.0},
        {"seconds": float("nan")},
        {"seconds": float("inf")},
        {"seconds": "600"},
        {"seconds": True},
        {"clock": 3},
    ],
)
def test_t719_bad_bounds_refused(kwargs: dict[str, object]) -> None:
    """Step 3: bad ``frames``, ``most`` and ``seconds`` (and a clock that can't be read) are
    refused before anything is played."""
    game = Pressed()
    game.connect()
    with pytest.raises(InvalidValueError):
        find_running_out_costs(game, CheatEngine(game), notebook(), PLAY, **kwargs)  # type: ignore[arg-type]
    assert game.played == 0


def practice_notebook(seed: int) -> tuple[PracticeAdapter, Notebook, list[list[Button]]]:
    """The practice game mapped as in ``test_practice_game_health_and_lives_named``."""
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    frames = 900
    plays = [explore_inputs(adapter, book, frames) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=frames, plays=2), inputs=plays)
    check_limits(adapter, CheatEngine(adapter), book, frames=120)
    return adapter, book, [list(p) for p in plays[0]]


def test_t6_progress_says_every_value_in_order_on_the_practice_game() -> None:
    """T6 (AC 6): "value K of N: <subject>" before each hold, K from 1, N the holds tried
    (at most 40), in the order the holds are tried: the values that changed least first."""
    adapter, book, play = practice_notebook(13)
    places = value_places(book)
    told: list[str] = []
    results = find_running_out_costs(
        adapter, CheatEngine(adapter), book, play, progress=told.append
    )
    assert results
    shown = len(results)
    assert shown <= MOST_RUN_OUTS
    assert told == [f"value {k} of {shown}: {r.value_subject}" for k, r in enumerate(results, 1)]
    changes = [places[r.value_subject].get("changes", 0) for r in results]
    assert changes == sorted(changes)


def test_t6_progress_that_isnt_callable_is_refused() -> None:
    game = Pressed()
    game.connect()
    for bad in (3, "loudly"):
        with pytest.raises(InvalidValueError):
            find_running_out_costs(game, CheatEngine(game), notebook(), PLAY, progress=bad)  # type: ignore[arg-type]
    assert game.played == 0


def test_t6_progress_that_raises_stops_the_stage_with_the_game_put_back() -> None:
    """T6 (AC 6): raising at the 3rd hold stops the stage there; the game is back at its start
    and every cheat is off: the engine has none on, nothing runs before a frame, and the write
    log gains nothing when the game plays on."""
    game, book = Pressed(), notebook()
    game.connect()
    game.advance_frames(2)
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    engine = CheatEngine(game)
    told: list[str] = []

    def tell(text: str) -> None:
        told.append(text)
        if len(told) == 3:
            raise InvalidValueError("the window closed")

    with pytest.raises(InvalidValueError, match="the window closed"):
        find_running_out_costs(game, engine, book, PLAY, progress=tell)
    assert len(told) == 3
    assert game.write_log.records  # the first two holds wrote
    assert all(w.source.startswith("cheat:runout") for w in game.write_log.records)
    assert not engine.any_on
    assert not game.frame_hooks
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert set(game.states) == states
    off = engine.all_off()
    game.advance_frames(30)
    engine.verify_off(off)  # nothing written since: no hold is still on
