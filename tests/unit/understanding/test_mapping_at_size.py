"""The naming step at the user's sizes (T-711): bounded in time and in what it records.

The scripted emulator below is defined here and holds no fact of any game: three memory
areas of 2,048, 2,048 and 256 bytes, of which about 1,000 bytes change, in five ways chosen
only for their shape: clocks; values that change rarely, a few together; values that follow
the buttons; values that change many at once at a few moments (three moments in a play at
which 300 values change together, with a scene cut); and values that change at seeded random
moments. Every change is a function of the frame number and the buttons held, so a save state
(the frame and the bytes) puts it back exactly.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, find_running_out_costs
from ai_goblin_gamer.cheats.running_out import MOST_RUN_OUTS, RUN_OUT_LIMITS, _holds
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    MOST_EVENT_FINDINGS,
    MOST_KINDS,
    MOST_RELATIONSHIP_FINDINGS,
    SEARCH_LIMITS,
    Candidate,
    Confidence,
    EvidenceKind,
    MappingReport,
    MappingSettings,
    Notebook,
    RelationshipSearch,
    map_game,
    relationship_search,
    value_places,
)
from ai_goblin_gamer.understanding import mapping as mapping_module
from ai_goblin_gamer.understanding.relationships import Observation

GAME = GameId("TEST", "crc32", "07110000")
SIZES = (("Work", 2048), ("Spare", 2048), ("Small", 256))
BUTTONS = tuple(Button(b) for b in ("A", "B", "Up", "Down", "Left", "Right"))
CYCLE = 3000  # the scripted moments repeat every this many frames
# The many-at-once moments, at uneven gaps (values that changed at even gaps would look like
# clocks), each with its own step: three of them in a play of 900 frames from frame 0.
MANY_AT = {150: 1, 420: 2, 760: 3}


class AtSize(EmulatorAdapter):
    """About 1,000 changing bytes, laid out by a seeded draw (``seed``)."""

    def __init__(self, seed: int = 0, *, scale: float = 1.0) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.regions = tuple((name, max(16, int(size * scale))) for name, size in SIZES)
        total = sum(size for _, size in self.regions)
        places = rng.sample(range(total), total)  # every byte's place, drawn once
        taken = 0

        def take(count: int) -> npt.NDArray[np.int64]:
            nonlocal taken
            count = int(count * scale)
            chosen = np.array(sorted(places[taken : taken + count]), dtype=np.int64)
            taken += count
            return chosen

        self.clocks = take(16)  # one up every 1 to 8 frames
        self.periods = np.array([rng.randint(1, 8) for _ in self.clocks], dtype=np.int64)
        self.noise = take(100)  # a new value every frame
        self.noise_table = np.array(
            [[rng.randrange(256) for _ in self.noise] for _ in range(97)], dtype=np.uint8
        )
        # Values that follow the buttons: each button moves its own group of bytes while held.
        self.followers = {b: take(64 // len(BUTTONS)) for b in BUTTONS}
        # Values that change rarely, a few together: 50 groups of 4, each at 4 scripted moments.
        self.rare: dict[int, list[npt.NDArray[np.int64]]] = {}
        for _ in range(50):
            group = take(4)
            for moment in rng.sample(range(CYCLE), 4):
                self.rare.setdefault(moment, []).append(group)
        self.many = take(300)  # 300 values that change together at a few moments
        # Values that change at seeded random moments: each about 9 times in a cycle.
        self.random: dict[int, list[int]] = {}
        for place in take(320).tolist():
            for moment in rng.sample(range(CYCLE), 9):
                self.random.setdefault(moment, []).append(place)
        self.start = bytes(rng.randrange(256) for _ in range(total))
        self.memory = np.frombuffer(self.start, dtype=np.uint8).copy()
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[int, bytes]] = {}
        self.made = 0

    @property
    def changing(self) -> int:
        """How many bytes the script moves."""
        return (
            len(self.clocks)
            + len(self.noise)
            + sum(len(g) for g in self.followers.values())
            + 50 * 4
            + len(self.many)
            + len(set(p for places in self.random.values() for p in places))
        )

    def _step(self) -> None:
        self.frame += 1
        f, mem = self.frame, self.memory
        due = self.clocks[(f % self.periods) == 0]
        mem[due] += 1
        mem[self.noise] = self.noise_table[f % len(self.noise_table)]
        for button in self.held:
            mem[self.followers[button]] += 1
        for group in self.rare.get(f % CYCLE, ()):
            mem[group] += 3
        step = MANY_AT.get(f % CYCLE)
        if step is not None:
            mem[self.many] += step
        places = self.random.get(f % CYCLE)
        if places:
            mem[places] += 7

    def _do_connect(self) -> Capabilities:
        regions = tuple(MemoryRegion(name, size, writable=True) for name, size in self.regions)
        return Capabilities(frozenset(Capability), regions, BUTTONS)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._step()

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _offset(self, region: str) -> int:
        offset = 0
        for name, size in self.regions:
            if name == region:
                return offset
            offset += size
        raise KeyError(region)  # pragma: no cover - the adapter refuses unknown regions

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        start = self._offset(region) + address
        return self.memory[start : start + length].tobytes()

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        start = self._offset(region) + address
        self.memory[start : start + len(data)] = np.frombuffer(data, dtype=np.uint8)

    def _do_screen(self) -> ScreenImage:
        # A scene cut at each many-at-once moment: the shade follows how many there have been.
        passed = sum(1 for at in MANY_AT if at <= self.frame % CYCLE)
        return ScreenImage(4, 4, bytes([passed * 90 % 256]) * 48)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (self.frame, self.memory.tobytes())
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.frame, data = self.states[handle.id]
        self.memory = np.frombuffer(data, dtype=np.uint8).copy()

    def _do_release_state(self, handle: StateHandle) -> None:
        self.states.pop(handle.id, None)


# --- The run: map_game on it with plays=2, play_frames=900 (once for the module) ---------------

AT_SIZE = MappingSettings(plays=2, play_frames=900)
MOST_SECONDS = 120  # AC 1, in CI. Measured on the build machine: 287.9 s on main under the
# profiler; on T-711 17.0 s under the profiler, 10.1 s without (11.1 s on Python 3.11).


@dataclass(frozen=True)
class Run:
    game: AtSize
    report: MappingReport
    notebook: Notebook
    seconds: float
    observations: tuple[Observation, ...]  # what the relationship search was handed


@pytest.fixture(scope="module")
def run() -> Run:
    game = AtSize(0)
    game.connect()
    seen: list[Observation] = []
    real = relationship_search

    def watched(
        observations: Iterable[Observation], candidates: Iterable[Candidate], **kwargs: Any
    ) -> RelationshipSearch:
        chosen = tuple(observations)
        seen.extend(chosen)
        return real(chosen, candidates, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mapping_module, "relationship_search", watched)
        notebook = Notebook(game.game_id())
        began = time.perf_counter()
        report = map_game(game, notebook, AT_SIZE)
        seconds = time.perf_counter() - began
    return Run(game, report, notebook, seconds, tuple(seen))


def test_the_emulator_is_at_the_users_sizes(run: Run) -> None:
    """Step 2's emulator: 2,048, 2,048 and 256 bytes, about 1,000 of them changing."""
    assert [(r.name, r.size) for r in run.game.capabilities.regions] == list(SIZES)
    assert 950 <= run.game.changing <= 1050
    assert run.report.watched == ("Work", "Spare", "Small")
    assert len(run.report.candidates) > 900


def test_t1_naming_finishes_in_under_two_minutes(run: Run) -> None:
    """T1 (AC 1): the time bound."""
    assert run.seconds < MOST_SECONDS, f"map_game took {run.seconds:.1f} s"


def test_t2_nothing_recorded_is_unbounded_in_length(run: Run) -> None:
    """T2 (AC 2): no subject over 1,500 characters, no claim or evidence line over 2,000."""
    assert max(len(f.subject) for f in run.notebook) <= 1500
    assert max(len(f.claim) for f in run.notebook) <= 2000
    assert max(len(e.summary) for f in run.notebook for e in f.evidence) <= 2000
    assert BIG_CHANGE in {k.signature for k in run.report.events}  # the 300 at once among them
    assert len(run.notebook.get("event: many values change at once").evidence) == len(  # type: ignore[union-attr]
        next(k for k in run.report.events if k.signature == BIG_CHANGE).occurrences
    )


def test_t2_at_most_200_event_and_200_relationship_findings(run: Run) -> None:
    """T2 (AC 2): the event kinds recorded are those seen most often; the relationships are
    the 200 seen most often (ties: subject); the report keeps everything."""
    events = [f.subject for f in run.notebook if f.subject.startswith("event: ")]
    relationships = [f.subject for f in run.notebook if f.subject.startswith("relationship: ")]
    assert len(events) == min(len(run.report.events), MOST_EVENT_FINDINGS)
    assert set(events) == {k.subject for k in run.report.events[:MOST_EVENT_FINDINGS]}
    assert len(run.report.relationships) > MOST_RELATIONSHIP_FINDINGS  # the bound is reached
    assert len(relationships) == MOST_RELATIONSHIP_FINDINGS == 200
    ranked = sorted(run.report.relationships, key=lambda r: (-len(r.supports), r.subject))
    assert set(relationships) == {r.subject for r in ranked[:200]}
    least_kept = min(len(run.notebook.get(s).evidence) for s in relationships)  # type: ignore[union-attr]
    assert all(len(r.supports) <= least_kept for r in ranked[200:])
    recorded = [s for s in run.report.recorded if s.startswith("relationship: ")]
    assert recorded == [  # written in the order they were found
        r.subject for r in run.report.relationships if r.subject in set(relationships)
    ]


def test_t2_the_limits_of_the_search_are_recorded_with_the_true_numbers(run: Run) -> None:
    """T2 (AC 2): the numbers worked out from what the search was handed and the report."""
    kinds = len({k.signature for _, ks in run.observations for k in ks})
    assert len(run.observations) == 2
    assert kinds > MOST_KINDS  # the bound is reached
    assert (run.report.kinds, run.report.compared) == (kinds, MOST_KINDS)
    relationships = len(run.report.relationships)
    finding = run.notebook.get(SEARCH_LIMITS)
    assert finding is not None
    parts = [f"compared the 40 kinds of event seen most often of {kinds:,}"]
    if len(run.report.events) > 200:
        parts.append(
            f"recorded the 200 kinds of event seen most often of {len(run.report.events):,}"
        )
    parts.append(f"recorded the 200 relationships seen most often of {relationships:,}")
    summary = "; ".join(parts)
    assert finding.claim == (
        f"the search was bounded, so some of what it found isn't recorded: {summary}"
    )
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 2  # the two exploring plays
    assert evidence.summary == summary
    assert dict(evidence.details) == {
        "kinds": kinds,
        "compared": 40,
        "most_kinds": 40,
        "event_kinds": len(run.report.events),
        "event_findings": min(len(run.report.events), 200),
        "relationships": relationships,
        "relationship_findings": 200,
    }


# --- T-719 T9 (AC 9): the running-out stage at the user's sizes ----------------------------------

RUN_OUT_MOST_SECONDS = 60  # AC 9, in CI. Measured on the build machine: see T-719's report.


def test_t9_t719_running_out_finishes_in_under_a_minute_at_size(run: Run) -> None:
    """T9 (AC 9): the running-out stage on the notebook naming made at size, with a play of 900
    frames of buttons drawn here (seeded), held 10 frames at a time, as an exploring play is;
    the bounds are the defaults. It takes under 60 seconds, tries at most ``MOST_RUN_OUTS``
    holds and records what it left untried. (Updated on purpose by T-741 in its number only: the
    bound is 300 holds, it was 40.)"""
    book = Notebook(run.game.game_id())  # a copy: the module's notebook is left as it was
    for finding in run.notebook:
        book.record(finding)
    rng = random.Random(719)
    play: list[list[Button]] = []
    while len(play) < 900:
        held = [b for b in BUTTONS if rng.random() < 0.3]
        play += [held] * 10
    holds = len(_holds(book, value_places(book)))
    assert holds > MOST_RUN_OUTS  # the bound is reached
    engine = CheatEngine(run.game)
    began = time.perf_counter()
    results = find_running_out_costs(run.game, engine, book, play)
    seconds = time.perf_counter() - began
    assert seconds < RUN_OUT_MOST_SECONDS, f"the running-out stage took {seconds:.1f} s"
    assert len(results) == MOST_RUN_OUTS
    assert not engine.any_on
    limits = book.get(RUN_OUT_LIMITS)
    assert limits is not None
    assert limits.claim == (
        f"tried {MOST_RUN_OUTS} of {holds} holds, the values that changed least first; "
        f"{holds - MOST_RUN_OUTS} not tried"
    )
