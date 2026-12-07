"""T-741 Part B (AC 3, 4 and 5): the running-out search plays the plays without a cheat once,
tries the holds in the play sign's areas first, and is bounded at 300 holds and 1,200 s.

``main_search`` below is ``find_running_out_costs`` as it was on ``main`` before T-741 (its
``_try`` and ``_record_countdowns`` with it), kept here only as the reference: each hold
played its own plays without the cheat. The search must give exactly what it gives.

Every game here is scripted in the test; nothing in it is any real game's. ``Spend`` has a
16-byte area "RAM" and one button. Health (byte 0, 3) at 0 starts a death: byte 13 counts 12
frames down, then a life goes (byte 12, from 5) and health is 3 again. Time (byte 1, 200) goes
down one every 4 frames; at 0 it is a death too, and time is 200 again. With coins (byte 2) at
0, energy (byte 11, 9) goes down one every 8 frames. Bytes 3 to 9 are values that cost nothing.
With ``noisy``, byte 14 is set each frame to the number of states loaded so far, so no two
plays repeat.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, CheatStatus, RunOut, RunOutOutcome
from ai_goblin_gamer.cheats import running_out as running_out_module
from ai_goblin_gamer.cheats.relationship_checks import _fingerprint, _plays
from ai_goblin_gamer.cheats.running_out import (
    MOST_RUN_OUTS,
    RUN_OUT_FRAMES,
    RUN_OUT_SECONDS,
    find_running_out_costs,
    run_out_order,
)
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    GoblinError,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Finding,
    Notebook,
    record_roles,
    value_places,
)
from ai_goblin_gamer.understanding.countdowns import countdown_findings

GAME = GameId("TEST", "crc32", "00000741")
HEALTH, TIME, COINS = 0, 1, 2
ENERGY, LIVES, DYING, NOISE = 11, 12, 13, 14
DEATH = 12
A = Button("A")


class Spend(EmulatorAdapter):
    """See the module's notes."""

    def __init__(self, *, noisy: bool = False) -> None:
        super().__init__()
        self.noisy = noisy
        self.ram = bytearray(16)
        self.ram[HEALTH], self.ram[TIME], self.ram[COINS] = 3, 200, 2
        self.ram[ENERGY], self.ram[LIVES] = 9, 5
        for address in range(3, 10):
            self.ram[address] = address
        self.frame = 0
        self.loads = 0
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.played = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), (A,))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.played += count
        for _ in range(count):
            ram = self.ram
            if self.frame % 4 == 3 and ram[TIME] > 0:
                ram[TIME] -= 1
            if ram[COINS] == 0 and self.frame % 8 == 7 and ram[ENERGY] > 0:
                ram[ENERGY] -= 1
            if ram[DYING]:
                ram[DYING] -= 1
                if not ram[DYING]:
                    ram[LIVES] = max(ram[LIVES] - 1, 0)
                    ram[HEALTH], ram[TIME] = 3, 200
            elif ram[HEALTH] == 0 or ram[TIME] == 0:
                ram[DYING] = DEATH
            if self.noisy:
                ram[NOISE] = self.loads % 256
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
        self.loads += 1
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame = 0


def value(address: int, low: int, high: int, region: str = "RAM") -> Finding:
    return Candidate(
        CandidateKind.BOUNDED, region, address, 1, None, "moves", (), 100, {"min": low, "max": high}
    ).to_finding()


def notebook() -> Notebook:
    """What watching gave: health and coins only ever seen at their start, time counting down,
    seven more values; lives and energy were never seen to move."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 3, 3))
    book.record(value(TIME, 150, 200))
    book.record(value(COINS, 2, 2))
    for address in range(3, 10):
        book.record(value(address, address, address + 2))
    return book


PLAY: list[list[Button]] = [[A] if k % 10 < 3 else [] for k in range(80)]


def game(**options: Any) -> Spend:
    made = Spend(**options)
    made.connect()
    return made


# --- the reference: the search as on main before T-741 -------------------------------------------


def main_search(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    inputs: Sequence[Iterable[Button]],
    *,
    repeats: int = 2,
    frames: int = RUN_OUT_FRAMES,
    most: int = 40,
) -> tuple[RunOut, ...]:
    """``find_running_out_costs`` as on main (its checks of the arguments and its clock and
    progress left out: they are unchanged), with main's ``_try`` and ``_record_countdowns``."""
    watched = [list(held) for held in inputs]
    steps = watched[:frames]
    places = value_places(notebook)
    regions = sorted({str(p["region"]) for p in places.values()})
    results: list[RunOut] = []
    setup = running_out_module._Setup(steps, repeats, places, regions)
    countdown = Experiment(adapter, regions, screen=False, keep=False)
    try:
        play = countdown.run(watched, "watching the pace of falls").recording
    finally:
        with contextlib.suppress(GoblinError):
            countdown.close()
    for finding in countdown_findings([play], places):
        notebook.record(finding)
    holds = run_out_order(running_out_module._holds(notebook, places), places)
    for cheat, low in holds:
        if len(results) >= most:
            break
        results.append(main_try(adapter, engine, notebook, cheat, low, setup))
    running_out_module._record_limits(notebook, len(results), len(holds), repeats, most, 600.0)
    record_roles(notebook)
    return tuple(results)


def main_try(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Any,
    low: int,
    setup: Any,
) -> RunOut:
    """``running_out._try`` as on main before T-741, word for word but for this docstring."""
    m = running_out_module
    subject = cheat.finding
    steps, repeats, places, regions = setup.steps, setup.repeats, setup.places, setup.regions
    try_cheat = vars(m)["try_cheat"]  # the module's, so a test's stand-in is used here too
    tested = try_cheat(adapter, engine, cheat, frames=min(len(steps), 60), repeats=repeats)
    if tested.cheat.status is not CheatStatus.WORKS:
        return RunOut(subject, cheat, RunOutOutcome.CANT_TELL, (), "the cheat didn't hold it")
    experiment = Experiment(adapter, regions, screen=False, keep=False)
    try:
        without, with_ = _plays(
            adapter, engine, tested.cheat, experiment, steps, repeats, regions, False
        )
    finally:
        with contextlib.suppress(GoblinError):
            engine.all_off()
        with contextlib.suppress(GoblinError):
            experiment.close()
    for plays in (without, with_):
        if len({_fingerprint(p) for p in plays}) != 1:
            return RunOut(subject, cheat, RunOutOutcome.CANT_TELL, (), "the plays didn't repeat")
    held = set(range(cheat.address, cheat.address + len(cheat.data)))
    costs_at: list[tuple[str, int]] = []
    for region in regions:
        with_down = set.intersection(*m._spent_bytes(with_, region))
        without_down = set.union(*m._down_bytes(without, region))
        skip = held if region == cheat.region else set()
        costs_at += [(region, a) for a in sorted(with_down - without_down - skip)]
    costs = tuple(m._subject_of(region, a, places) for region, a in costs_at)
    m._contradict_watched(notebook, subject, low, costs, len(with_))
    for (region, address), name in zip(costs_at, costs, strict=True):
        if name not in places:
            found = m._value_finding(name, region, address, with_, without, subject)
            if found is not None:
                notebook.record(found)
    if not costs:
        return RunOut(subject, cheat, RunOutOutcome.NOTHING, (), "nothing went down only with it")
    finding = m._finding(subject, low, costs, len(steps), repeats, experiment.start.id)
    notebook.record(finding)
    return RunOut(
        subject, cheat, RunOutOutcome.COSTS, costs, f"{', '.join(costs)} went down", finding
    )


class Labels:
    """Counts the trials run by label, through every ``Experiment``: those of the whole play
    (80 frames) only, as the search's plays without a cheat are (the cheat's own test plays
    60 frames, also labelled "without")."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: Counter[str] = Counter()
        real = Experiment.run

        def run(experiment: Experiment, steps: Any, label: str = "") -> Any:
            steps = list(steps)
            if len(steps) == len(PLAY):
                self.seen[label] += 1
            return real(experiment, steps, label)

        monkeypatch.setattr(Experiment, "run", run)


def both(
    **options: Any,
) -> tuple[tuple[RunOut, ...], Notebook, Spend, tuple[RunOut, ...], Notebook, Spend]:
    """The search as now and as on main, each on a fresh game and notebook."""
    new_game, new_book = game(**options), notebook()
    new = find_running_out_costs(new_game, CheatEngine(new_game), new_book, PLAY, most=40)
    old_game, old_book = game(**options), notebook()
    old = main_search(old_game, CheatEngine(old_game), old_book, PLAY)
    return new, new_book, new_game, old, old_book, old_game


# --- AC 3: the plays without a cheat played once, everything else as on main ---------------------


def test_ac3_every_run_out_and_finding_as_on_main_for_twenty_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = Labels(monkeypatch)
    new_game, new_book = game(), notebook()
    new = find_running_out_costs(new_game, CheatEngine(new_game), new_book, PLAY)
    without_now = labels.seen["without"]
    labels.seen.clear()
    old_game, old_book = game(), notebook()
    old = main_search(old_game, CheatEngine(old_game), old_book, PLAY)
    without_main = labels.seen["without"]
    assert len(new) == 20  # ten values, each held at its lowest seen and at 0
    assert new == old
    assert list(new_book) == list(old_book)
    outcomes = Counter(r.outcome for r in new)
    assert outcomes[RunOutOutcome.COSTS] == 3  # health, time and coins at 0
    assert outcomes[RunOutOutcome.NOTHING] == 17
    assert {r.costs for r in new if r.costs} == {("RAM 0x000C",), ("RAM 0x000B",)}
    assert new_book.get("RAM 0x000C") is not None  # lives and energy: values found this way
    assert new_book.get("RAM 0x000B") is not None
    # Played once per search, not once per hold.
    assert without_now == 2
    assert without_main == 2 * 20
    # The game is put back and the states let go, as on main.
    assert (bytes(new_game.ram), new_game.frame) == (bytes(old_game.ram), old_game.frame)
    assert new_game.states == old_game.states == {}
    assert new_game.played < old_game.played


def test_ac3_plays_that_do_not_repeat_make_every_hold_cant_tell_as_on_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = Labels(monkeypatch)
    new, new_book, _, old, old_book, _ = both(noisy=True)
    assert new == old
    assert list(new_book) == list(old_book)
    assert len(new) == 20
    assert {r.reason for r in new} == {"the plays didn't repeat"}
    assert labels.seen["without"] == 2 + 2 * 20  # once here, once per hold on main


def test_ac3_a_hold_that_starts_elsewhere_plays_them_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """From the 15th hold on, the cheat's test leaves the game 7 frames further on (as a game
    that doesn't go back exactly would): the plays without the cheat from the first moment are
    not used there, they are played again for each such hold, and everything is as on main
    with the same cheat's test."""
    real = vars(running_out_module)["try_cheat"]
    tested = Counter[str]()

    def drifting(adapter: EmulatorAdapter, *args: Any, **kw: Any) -> Any:
        result = real(adapter, *args, **kw)
        tested[type(adapter).__name__] += 1
        if tested[type(adapter).__name__] >= 15:
            adapter.advance_frames(7)
        return result

    monkeypatch.setattr(running_out_module, "try_cheat", drifting)
    labels = Labels(monkeypatch)
    new_game, new_book = game(), notebook()
    new = find_running_out_costs(new_game, CheatEngine(new_game), new_book, PLAY)
    without_now = labels.seen["without"]
    tested.clear()
    old_game, old_book = game(), notebook()
    old = main_search(old_game, CheatEngine(old_game), old_book, PLAY)
    assert new == old
    assert list(new_book) == list(old_book)
    assert without_now == 2 + 2 * 6  # once for the first 14 holds, then for each of 6 more


def test_ac3_no_hold_plays_no_plays_without_a_cheat(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = Labels(monkeypatch)
    spend = game()
    book = Notebook(GAME)
    assert find_running_out_costs(spend, CheatEngine(spend), book, PLAY) == ()
    assert labels.seen == Counter({"watching the pace of falls": 1})
    assert spend.played == len(PLAY)


# --- AC 4: the holds in the play sign's areas first ----------------------------------------------


def two_areas() -> tuple[list[tuple[Any, int]], dict[str, Any]]:
    book = Notebook(GAME)
    for finding in (
        value(4, 1, 1, "Work"),
        value(2, 5, 9, "RAM"),
        value(9, 0, 0, "Work"),
        value(7, 2, 3, "RAM"),
        value(1, 4, 4, "Other"),
    ):
        book.record(finding)
    places = value_places(book)
    return running_out_module._holds(book, places), places


def test_ac4_first_regions_come_first_each_group_in_the_order_as_now() -> None:
    holds, places = two_areas()
    plain = run_out_order(holds, places)
    for first in (["RAM"], ("RAM",), {"RAM"}, iter(["RAM"]), ["RAM", "Nowhere"]):
        ordered = run_out_order(holds, places, first_regions=first)
        assert [c.region for c, _ in ordered] == ["RAM"] * 4 + [
            c.region for c, _ in plain if c.region != "RAM"
        ]
        assert ordered == [h for h in plain if h[0].region == "RAM"] + [
            h for h in plain if h[0].region != "RAM"
        ]
    both_first = run_out_order(holds, places, first_regions=["Work", "Other"])
    assert both_first == [h for h in plain if h[0].region != "RAM"] + [
        h for h in plain if h[0].region == "RAM"
    ]
    assert run_out_order(holds, places, first_regions=[]) == plain
    assert run_out_order(holds, places, first_regions=["Nowhere"]) == plain
    assert run_out_order(holds, places, first_regions=["RAM", "Work", "Other"]) == plain
    assert plain[0][0].region != "RAM"  # so putting RAM first changes the order


@pytest.mark.parametrize("bad", ["RAM", b"RAM", 7, None, [1], ["RAM", None]])
def test_ac4_bad_first_regions_refused(bad: Any) -> None:
    holds, places = two_areas()
    with pytest.raises(InvalidValueError, match="first_regions"):
        run_out_order(holds, places, first_regions=bad)
    spend = game()
    with pytest.raises(InvalidValueError, match="first_regions"):
        find_running_out_costs(spend, CheatEngine(spend), notebook(), PLAY, first_regions=bad)


def test_ac4_the_search_tries_first_regions_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``most=2``, the two holds tried are the first two in the given areas' group."""
    seen: list[tuple[Any, ...]] = []
    real = run_out_order

    def spy(holds: Any, places: Any, **kw: Any) -> Any:
        seen.append(tuple(sorted(kw.get("first_regions", ()))))
        return real(holds, places, **kw)

    monkeypatch.setattr(running_out_module, "run_out_order", spy)
    spend = game()
    find_running_out_costs(spend, CheatEngine(spend), notebook(), PLAY, first_regions=["RAM"])
    spend = game()
    find_running_out_costs(spend, CheatEngine(spend), notebook(), PLAY)
    assert seen == [("RAM",), ()]


# --- AC 5: the bounds ----------------------------------------------------------------------------


def test_ac5_the_bounds_are_300_holds_and_1200_seconds() -> None:
    # Before T-741: MOST_RUN_OUTS 40, RUN_OUT_SECONDS 600.0.
    assert MOST_RUN_OUTS == 300
    assert RUN_OUT_SECONDS == 1200.0
    assert find_running_out_costs.__kwdefaults__ is not None
    assert find_running_out_costs.__kwdefaults__["most"] == 300
    assert find_running_out_costs.__kwdefaults__["seconds"] == 1200.0
