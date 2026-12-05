"""What running out costs (T-512b2c, A-016), and steady countdowns."""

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
    learn_controls,
    map_game,
    reach_play,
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
