"""Checking "at its limit" relationships before naming roles (T-512b2b)."""

from __future__ import annotations

import re

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, CheckOutcome, cheat_id, check_limits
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
    Candidate,
    CandidateKind,
    Confidence,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    learn_controls,
    map_game,
    reach_play,
    record_roles,
)
from ai_goblin_gamer.understanding.relationships import Support
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512b2b00")
PAD, HEALTH, LIVES, ANIM, OTHER, DYING = range(6)
NAMES = {a: f"RAM 0x{a:04X}" for a in range(5)}


class Limits(EmulatorAdapter):
    """Health at 0 costs a life the next frame and refills; an animation counter cycles;
    OTHER never moves. (A set-once cheat is judged to work when its value is still there
    after a frame; a game that refills in the same frame leaves the check "can't tell".)"""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.ram[HEALTH], self.ram[LIVES], self.ram[OTHER] = 3, 3, 5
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
            ram[ANIM] = (ram[ANIM] + 1) % 4
            if ram[DYING]:
                ram[LIVES] = max(ram[LIVES] - 1, 0)
                ram[HEALTH], ram[DYING] = 3, 0
            elif ram[HEALTH] == 0:
                ram[DYING] = 1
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


def value(address: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED, "RAM", address, 1, None, "moves", (), 100, {"min": 0, "max": 5}
    ).to_finding()


def seen_at_limit(source: int, target: int) -> Finding:
    """What watching found: ``target`` went down whenever ``source`` was at 0 (twice)."""
    supports = tuple(
        Support((Frame(10 * (k + 1)),), f"seen at {10 * (k + 1)}", value=0) for k in range(2)
    )
    return Relationship(
        RelationKind.AT_LIMIT,
        ((NAMES[target], "goes down"),),
        None,
        NAMES[source],
        "lowest",
        0,
        supports,
    ).to_finding()


def notebook(*links: Finding) -> Notebook:
    book = Notebook(GAME)
    for address in (HEALTH, LIVES, ANIM, OTHER):
        book.record(value(address))
    for link in links:
        book.record(link)
    return book


def connected() -> Limits:
    game = Limits()
    game.connect()
    # At frame 0 the counter is already 0, so setting it there would change nothing and the
    # cheat couldn't be shown to work; checks start one frame in.
    game.advance_frames(1)
    return game


def named(book: Notebook, role: Role) -> str | None:
    finding = book.get(role.subject)
    if finding is None or finding.confidence is Confidence.UNKNOWN:
        return None
    return str(finding.evidence[0].details["named"])


def test_the_true_link_is_confirmed_and_the_coincidence_contradicted() -> None:
    game = connected()
    true_link, coincidence = seen_at_limit(HEALTH, LIVES), seen_at_limit(ANIM, OTHER)
    book = notebook(true_link, coincidence)
    engine = CheatEngine(game)
    checks = {c.finding.subject: c.outcome for c in check_limits(game, engine, book, frames=10)}
    assert checks == {
        true_link.subject: CheckOutcome.CONFIRMED,
        coincidence.subject: CheckOutcome.CONTRADICTED,
    }
    assert named(book, Role.HEALTH) == NAMES[HEALTH]
    assert named(book, Role.LIVES) == NAMES[LIVES]
    health = book.get(Role.HEALTH.subject)
    assert health is not None
    assert health.confidence is Confidence.CONFIRMED


def test_a_role_named_from_a_coincidence_is_withdrawn() -> None:
    game = connected()
    book = notebook(seen_at_limit(ANIM, OTHER))
    record_roles(book)
    assert named(book, Role.HEALTH) == NAMES[ANIM]  # watching alone named it
    check_limits(game, CheatEngine(game), book, frames=10)
    assert named(book, Role.HEALTH) is None
    assert named(book, Role.LIVES) is None
    health = book.get(Role.HEALTH.subject)
    assert health is not None
    assert health.claim.startswith("not found")


def test_checked_imported_or_cheat_found_links_are_left_alone() -> None:
    game = connected()
    engine = CheatEngine(game)
    book = notebook(seen_at_limit(HEALTH, LIVES))
    first = check_limits(game, engine, book, frames=10)
    assert len(first) == 1
    assert check_limits(game, engine, book, frames=10) == ()  # already checked
    cheat_found = seen_at_limit(ANIM, OTHER).marked_with_cheats()
    book.record(cheat_found)
    assert check_limits(game, engine, book, frames=10) == ()


def test_the_game_is_put_back_and_every_write_logged() -> None:
    game = connected()
    game.advance_frames(3)
    frame, ram = game.current_frame(), bytes(game.ram)
    engine = CheatEngine(game)
    check_limits(game, engine, notebook(seen_at_limit(HEALTH, LIVES)), frames=10)
    assert not engine.any_on
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert len(game.write_log) > 0
    assert all(w.source.startswith("cheat:") for w in game.write_log.records)


@pytest.mark.parametrize("bad", [{"frames": 0}, {"repeats": 1}, {"frames": True}])
def test_bad_arguments_refused(bad: dict[str, object]) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        check_limits(game, CheatEngine(game), notebook(), **bad)  # type: ignore[arg-type]


def test_a_notebook_is_required() -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        check_limits(game, CheatEngine(game), "notebook")  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_no_role_rests_on_a_contradiction(seed: int) -> None:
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
    for role in Role:
        finding = book.get(role.subject)
        assert finding is not None
        for evidence in finding.evidence:
            via = evidence.details.get("via")
            if isinstance(via, str):
                link = book.get(via)
                assert link is not None
                assert not link.contradicted, f"{role.value} rests on {via}"


# --- T-717: any region name makes valid cheat ids -----------------------------------------------

ODD = "Odd (name) #2 / x"


class NamedLimits(Limits):
    """The same game, its memory area given another name."""

    def __init__(self, region: str) -> None:
        super().__init__()
        self.region = region

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion(self.region, 8, True),), (Button("A"),)
        )


Checked = tuple[
    list[tuple[str, str, str]], list[tuple[str, int, bytes, Frame]], dict[str, tuple[str, str]]
]


def checked_with(region: str) -> Checked:
    def plain(text: str) -> str:
        return re.sub(rf"{re.escape(region)}(?= 0x)", "AREA", text)

    def place(address: int) -> str:
        return f"{region} 0x{address:04X}"

    slug = "odd-name-2-x" if region == ODD else "ram"
    game = NamedLimits(region)
    game.connect()
    game.advance_frames(1)
    book = Notebook(GAME)
    for address in (HEALTH, LIVES, ANIM, OTHER):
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
                {"min": 0, "max": 5},
            ).to_finding()
        )
    for source, target in ((HEALTH, LIVES), (ANIM, OTHER)):
        supports = tuple(
            Support((Frame(10 * (k + 1)),), f"seen at {10 * (k + 1)}", value=0) for k in range(2)
        )
        book.record(
            Relationship(
                RelationKind.AT_LIMIT,
                ((place(target), "goes down"),),
                None,
                place(source),
                "lowest",
                0,
                supports,
            ).to_finding()
        )
    engine = CheatEngine(game)
    checks = check_limits(game, engine, book, frames=10)
    assert len(checks) == 2
    writes = game.write_log.records
    assert writes
    for write in writes:  # the set-once cheats each check made and wrote with
        assert write.region == region
        assert write.source == f"cheat:{cheat_id('set', region, write.address, write.data[0])}"
    assert len({w.source for w in writes}) == 2
    seen = sorted((plain(c.finding.subject), c.outcome.value, plain(c.reason)) for c in checks)
    written = [(w.source.replace(slug, "AREA"), w.address, w.data, w.frame) for w in writes]
    claims = {plain(f.subject): (f.confidence.value, plain(f.claim)) for f in book}
    return seen, written, claims


def test_t5_an_odd_region_name_checks_what_a_plain_one_checks() -> None:
    odd, odd_written, odd_claims = checked_with(ODD)
    ram, ram_written, ram_claims = checked_with("ram")
    assert odd == ram
    assert odd_written == ram_written
    assert odd_claims == ram_claims
    assert {outcome for _, outcome, _ in odd} == {
        CheckOutcome.CONFIRMED.value,
        CheckOutcome.CONTRADICTED.value,
    }
    assert odd_claims["role: health"][1].startswith("AREA 0x0001 is health")


# --- T-719: testing limits with cheats says "check K of N" ---------------------------------------


def test_t6_progress_says_every_check_in_order_on_the_practice_game() -> None:
    """T6 (AC 6): "check K of N: <subject>" before each check, K from 1, N the checks made,
    in the order they are made."""
    adapter = PracticeAdapter(13)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    frames = 900
    plays = [explore_inputs(adapter, book, frames) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=frames, plays=2), inputs=plays)
    told: list[str] = []
    checks = check_limits(adapter, CheatEngine(adapter), book, frames=120, progress=told.append)
    assert len(checks) >= 2
    assert told == [
        f"check {k} of {len(checks)}: {c.finding.subject}" for k, c in enumerate(checks, 1)
    ]


@pytest.mark.parametrize("bad", [3, "loudly", True])
def test_t6_progress_that_isnt_callable_is_refused(bad: object) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        check_limits(
            game,
            CheatEngine(game),
            notebook(seen_at_limit(HEALTH, LIVES)),
            frames=10,
            progress=bad,  # type: ignore[arg-type]
        )
    assert len(game.write_log) == 0


def test_t6_progress_that_raises_stops_the_checks_with_the_game_put_back() -> None:
    """T6 (AC 6): raising before the 2nd check stops there; the game is back at its start and
    every cheat is off: the engine has none on, nothing runs before a frame, and the write log
    gains nothing when the game plays on."""
    game = connected()
    game.advance_frames(3)
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    engine = CheatEngine(game)
    book = notebook(seen_at_limit(HEALTH, LIVES), seen_at_limit(ANIM, OTHER))
    told: list[str] = []

    def tell(text: str) -> None:
        told.append(text)
        if len(told) == 2:
            raise InvalidValueError("the window closed")

    with pytest.raises(InvalidValueError, match="the window closed"):
        check_limits(game, engine, book, frames=10, progress=tell)
    assert [t.split(":")[0] for t in told] == ["check 1 of 2", "check 2 of 2"]
    assert game.write_log.records  # the first check wrote
    assert all(w.source.startswith("cheat:set") for w in game.write_log.records)
    assert not engine.any_on
    assert not game.frame_hooks
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert set(game.states) == states
    off = engine.all_off()
    game.advance_frames(30)
    engine.verify_off(off)  # nothing written since
