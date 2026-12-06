from __future__ import annotations

import dataclasses
import hashlib
import logging
import re
from pathlib import Path

import pytest
from scroller_game import START, Scroller

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    MOST_EVENT_FINDINGS,
    MOST_KINDS,
    MOST_RELATIONSHIP_FINDINGS,
    SEARCH_LIMITS,
    Change,
    Confidence,
    EventKind,
    MappingReport,
    MappingSettings,
    Notebook,
    Occurrence,
    RelationKind,
    Relationship,
    lab_inputs,
    map_game,
)
from ai_goblin_gamer.understanding import mapping as mapping_module
from ai_goblin_gamer.understanding.relationships import Support, relationship_search
from practice_adapter import PracticeAdapter

QUICK = MappingSettings(probe_frames=60, play_frames=300, plays=2, control_frames=15)


@pytest.fixture
def practice() -> PracticeAdapter:
    adapter = PracticeAdapter(11)
    adapter.connect()
    return adapter


def test_practice_game_mapped_into_notebook(practice: PracticeAdapter, tmp_path: Path) -> None:
    frame = practice.current_frame()
    memory = {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    }
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK)

    assert report.watched
    assert report.candidates
    assert report.controls
    assert not report.with_cheats
    assert report.frames_played == 60 + 2 * 300
    assert set(report.recorded) == {f.subject for f in notebook}
    assert len(notebook) == len(report.recorded)
    controls = [f for f in notebook if f.subject.startswith("button ")]
    assert len(controls) == 2 * len(practice.capabilities.buttons)
    assert all(f.confidence is Confidence.CONFIRMED for f in controls)
    assert all(not f.found_with_cheats for f in notebook)

    assert practice.current_frame() == frame  # put back
    assert {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    } == memory
    assert practice.write_log.is_clean

    with GameStore(tmp_path, practice.game_id()) as store:
        notebook.save(store)
        assert list(Notebook.load(store)) == list(notebook)


def test_deterministic(practice: PracticeAdapter) -> None:
    first, second = Notebook(practice.game_id()), Notebook(practice.game_id())
    map_game(practice, first, QUICK)
    map_game(practice, second, QUICK)

    def stable(notebook: Notebook) -> list[tuple[str, str, Confidence]]:
        return [(f.subject, f.claim, f.confidence) for f in notebook]

    assert stable(first) == stable(second)


def test_other_games_notebook_refused(practice: PracticeAdapter) -> None:
    with pytest.raises(InvalidValueError, match="another game"):
        map_game(practice, Notebook(GameId("NES", "crc32", "deadbeef")), QUICK)
    with pytest.raises(InvalidValueError):
        map_game(practice, "notebook", QUICK)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        map_game(practice, Notebook(practice.game_id()), {"plays": 2})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "missing",
    [Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY, Capability.SAVE_STATES],
)
def test_needs_capabilities(missing: Capability) -> None:
    adapter = PracticeAdapter(1, frozenset(Capability) - {missing})
    adapter.connect()
    with pytest.raises(CapabilityError):
        map_game(adapter, Notebook(adapter.game_id()), QUICK)


@pytest.mark.parametrize(
    "change",
    [
        {"probe_frames": 0},
        {"play_frames": 1},
        {"plays": 0},
        {"block": 0},
        {"screen_every": 0},
        {"control_frames": -1},
        {"control_repeats": 1},
        {"seed": 1.5},
        {"plays": True},
    ],
)
def test_invalid_settings(change: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        dataclasses.replace(MappingSettings(), **change)  # type: ignore[arg-type]


def test_lab_inputs() -> None:
    buttons = (Button("A"), Button("B"), Button("C"))
    steps = lab_inputs(buttons, 95, 10, 3)
    assert len(steps) == 95
    assert steps == lab_inputs(buttons, 95, 10, 3)
    assert steps != lab_inputs(buttons, 95, 10, 4)
    assert all(len(s) <= 2 and set(s) <= set(buttons) for s in steps)
    assert all(steps[i] == steps[i - i % 10] for i in range(95))
    assert lab_inputs((Button("A"),), 5, 2, 0)[0] in ([], [Button("A")])


class StillGame(EmulatorAdapter):
    """Nothing in it ever changes, whatever is pressed; a second region is never touched."""

    def __init__(self) -> None:
        super().__init__()
        self.frame = 0
        self.states: dict[str, int] = {}
        self.fail_on_load: int | None = None
        self.loads = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 4, writable=True), MemoryRegion("ROM", 64)),
            (Button("A"),),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0000abcd")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = self.frame
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load == self.loads:
            raise RuntimeError("emulator went quiet")
        self.frame = self.states[handle.id]


def test_nothing_found_is_said_plainly() -> None:
    game = StillGame()
    game.connect()
    notebook = Notebook(game.game_id())
    report = map_game(game, notebook, QUICK)
    assert report.watched == ()
    assert report.skipped == ("RAM", "ROM")
    for subject in ("candidate values", "events", "relationships", "finish: end of level"):
        finding = notebook.get(subject)
        assert finding is not None
        assert finding.confidence is Confidence.UNKNOWN
        assert finding.claim.startswith("not found")
        assert finding.evidence[0].summary
    assert notebook.get("button A held, from frame 0").claim == (  # type: ignore[union-attr]
        "it made no difference within 15 frames"
    )


def test_probe_skips_regions_that_never_change(practice: PracticeAdapter) -> None:
    report = map_game(practice, Notebook(practice.game_id()), QUICK)
    regions = [r.name for r in practice.capabilities.regions]
    assert set(report.watched) | set(report.skipped) == set(regions)
    assert not set(report.watched) & set(report.skipped)


def test_earlier_writes_mark_everything_found_with_cheats(practice: PracticeAdapter) -> None:
    region = next(r for r in practice.capabilities.regions if r.writable)
    value = practice.read_memory(region.name, 0, 1)
    practice.write_memory(region.name, 0, value, source="test cheat")
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK)
    assert report.with_cheats
    # "Not found" findings have no supporting evidence, so "found with cheats" is about the
    # rest; every piece of evidence of every finding is marked either way.
    assert all(f.found_with_cheats for f in notebook if f.confidence > Confidence.UNKNOWN)
    assert all(e.with_cheats for f in notebook for e in f.evidence)


def test_failure_restores_and_reraises() -> None:
    game = StillGame()
    game.connect()
    game.advance_frames(7)
    game.fail_on_load = 3
    with pytest.raises(AdapterError, match="went quiet"):
        map_game(game, Notebook(game.game_id()), QUICK)
    assert game.frame == 7


# --- T-711: what the mapping says it is doing, and what it records ----------------------------

STAGES = [
    "probing memory",
    "exploring, play 1 of 2",
    "exploring, play 2 of 2",
    "looking for values that change",
    "looking for events",
    "looking for relationships",
    "looking for progress",
    "trying each button",
    "writing 67 findings",  # measured: the practice game, seed 11, QUICK
    "naming lives, health and position",
]


def test_t7_progress_says_every_stage_in_order(practice: PracticeAdapter) -> None:
    """T7 (AC 7): every text in order on the practice game, each before its stage's work."""
    heard: list[str] = []
    real_advance = practice._do_advance_frames

    def advance(count: int) -> None:
        if not heard or heard[-1] != "frames":
            heard.append("frames")
        real_advance(count)

    practice._do_advance_frames = advance  # type: ignore[method-assign]
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK, progress=heard.append)
    said = [h for h in heard if h != "frames"]
    assert said == STAGES
    written = [s for s in report.recorded if not s.startswith("role: ")]
    # Updated on purpose by T-734 (Part C): the game score's finding is recorded after the
    # roles, so 67 + 1 (it was 67).
    assert len(written) == 68
    assert written[-1] == GAME_SCORE
    # The play's stages are followed by frames; the calculation's by none until the buttons.
    for stage in ("probing memory", "exploring, play 1 of 2", "trying each button"):
        assert heard[heard.index(stage) + 1] == "frames", stage
    calculating = heard[
        heard.index("looking for values that change") : heard.index("trying each button")
    ]
    assert "frames" not in calculating


def test_t712_t8_the_relationship_stage_tells_where_it_is_through_map_games_progress(
    practice: PracticeAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-712, T8 (AC 8): ``map_game`` hands its ``progress`` to the relationship stage, which
    tells "looking for relationships, kind K of N" when its clock says 10 seconds went by
    (here a clock that moves on 11 seconds each time it is read); what is recorded is the same
    as with the real clock."""
    real_search = relationship_search
    seconds = iter(range(0, 10**9, 11))

    def ticking(*args: object, **kwargs: object) -> object:
        return real_search(*args, clock=lambda: float(next(seconds)), **kwargs)  # type: ignore[arg-type]

    plain = Notebook(practice.game_id())
    before = map_game(practice, plain, QUICK)
    monkeypatch.setattr(mapping_module, "relationship_search", ticking)
    heard: list[str] = []
    notebook = Notebook(practice.game_id())
    report = map_game(practice, notebook, QUICK, progress=heard.append)
    between = heard[
        heard.index("looking for relationships") + 1 : heard.index("looking for progress")
    ]
    assert between  # told while it compared
    # T-729: comparing each value at its limit, the text says which value too.
    pattern = re.compile(
        rf"looking for relationships, kind \d+ of {report.compared}"
        rf"(, value \d+ of {len(report.candidates)})?"
    )
    assert all(pattern.fullmatch(text) for text in between)
    assert [h for h in heard if h not in between] == STAGES  # the stages as before
    assert report.relationships == before.relationships
    assert [(f.subject, f.claim, f.confidence) for f in notebook] == [
        (f.subject, f.claim, f.confidence) for f in plain
    ]


def test_t7_progress_that_isnt_callable_is_refused(practice: PracticeAdapter) -> None:
    """T7 (AC 7): refused before anything is asked of the emulator."""
    frame = practice.current_frame()
    for bad in ("probing", 3, ["a"]):
        with pytest.raises(InvalidValueError, match="progress must be callable"):
            map_game(practice, Notebook(practice.game_id()), QUICK, progress=bad)  # type: ignore[arg-type]
    assert practice.current_frame() == frame


@pytest.mark.parametrize("stage", ["probing memory", "looking for events", "trying each button"])
def test_t7_a_progress_that_raises_stops_the_mapping_with_the_game_put_back(
    practice: PracticeAdapter, stage: str
) -> None:
    """T7 (AC 7): the error reaches the caller, nothing is written to the notebook and the game
    is back at the moment it started from."""
    practice.advance_frames(5)
    frame = practice.current_frame()
    memory = {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    }

    def tell(text: str) -> None:
        if text == stage:
            raise RuntimeError(f"stopped at {text}")

    notebook = Notebook(practice.game_id())
    with pytest.raises(RuntimeError, match=f"stopped at {stage}"):
        map_game(practice, notebook, QUICK, progress=tell)
    assert len(notebook) == 0
    assert practice.current_frame() == frame
    assert {
        r.name: practice.read_memory(r.name, 0, r.size) for r in practice.capabilities.regions
    } == memory
    assert practice.write_log.is_clean


# What map_game records, measured on main (0fb4486) before T-711, the same on Python 3.11 and
# 3.13 with PYTHONHASHSEED 0, 1 and 2: a digest of every finding's subject, claim and
# confidence, in the notebook's order, and how many there are.
MAIN_RECORDED = {
    "practice game, seed 11, QUICK": ("8ec94a6d0581c2c2", 71),
    "practice game, seed 14, QUICK": ("80a8c212aa5ce1b5", 71),
    "practice game, seed 13, default settings": ("c9e7f3eed271da2f", 82),
    "scripted side-scroller, default settings": ("67e5219558748c0f", 19),
}


def recorded_digest(notebook: Notebook) -> tuple[str, int]:
    """Updated on purpose by T-734 (Part C): without the game score's finding, which mapping
    now records too and which the test checks on its own (``MAIN_GAME_SCORE``)."""
    kept = [f for f in notebook if f.subject != GAME_SCORE]
    text = "\n".join(f"{f.subject}\t{f.claim}\t{f.confidence.value}" for f in kept)
    return hashlib.sha256(text.encode()).hexdigest()[:16], len(kept)


# T-734 (Part C): the game score's finding in each case. Lab inputs drawn at random rarely
# make a value go up three times with no scene change, and none of these does.
MAIN_GAME_SCORE = ("not found yet: none did", Confidence.UNKNOWN)


def mapped(case: str) -> tuple[MappingReport, Notebook]:
    game: EmulatorAdapter
    if case.startswith("scripted side-scroller"):
        game = Scroller()
        game.connect()
        game.set_buttons([START])
        game.advance_frames(2)
        game.set_buttons([])
    else:
        game = PracticeAdapter(int(case.split("seed ")[1].split(",", maxsplit=1)[0]))
        game.connect()
    settings = QUICK if case.endswith("QUICK") else MappingSettings()
    notebook = Notebook(game.game_id())
    return map_game(game, notebook, settings), notebook


@pytest.mark.parametrize("case", list(MAIN_RECORDED))
def test_t9_everything_recorded_is_as_on_main(case: str) -> None:
    """T9 (AC 9): the same subjects, claims and confidences as main, and no limits finding."""
    report, notebook = mapped(case)
    assert recorded_digest(notebook) == MAIN_RECORDED[case]
    score = notebook.get(GAME_SCORE)  # T-734
    assert score is not None
    assert (score.claim, score.confidence) == MAIN_GAME_SCORE
    assert GAME_SCORE in report.recorded
    assert notebook.get(SEARCH_LIMITS) is None
    assert report.compared == report.kinds < MOST_KINDS
    assert len(report.events) <= MOST_EVENT_FINDINGS
    assert len(report.relationships) <= MOST_RELATIONSHIP_FINDINGS


# --- T-711: the bounds on what is written, from a report made by hand ------------------------


def hand_kind(n: int, times: int) -> EventKind:
    subject = f"RAM 0x{n:04X}"
    return EventKind(
        ((subject, "goes up"),),
        tuple(Occurrence((Change(subject, Frame(10 * k + 1), 0, 1),)) for k in range(times)),
    )


def hand_relationship(n: int, times: int) -> Relationship:
    supports = tuple(
        Support((Frame(10 * k + 1),), f"seen at {10 * k + 1}", delay=3) for k in range(times)
    )
    return Relationship(
        RelationKind.FOLLOWS,
        ((f"RAM 0x{n:04X}", "goes up"),),
        ((f"RAM 0x{n + 1:04X}", "goes down"),),
        None,
        None,
        None,
        supports,
    )


def hand_report() -> MappingReport:
    """250 kinds of event, most often seen first as find_events gives them (seen 251 down to 2
    times), and 260 relationships whose supports go 2, 3, ..., 7, 2, 3, ... in the order they
    were found, so the ones seen most often are spread through it."""
    events = tuple(hand_kind(n, 251 - n) for n in range(250))
    relationships = tuple(hand_relationship(n, 2 + n % 6) for n in range(260))
    return MappingReport(
        ("RAM",), (), 660, False, (), events, relationships, (), kinds=250, compared=40
    )


def test_t2_the_200_kinds_of_event_seen_most_often_are_written() -> None:
    """T2 (AC 2): of 250 kinds of event, the 200 seen most often; the limits finding says so
    with its numbers."""
    report = hand_report()
    findings = mapping_module._findings(report, QUICK)
    events = [f.subject for f in findings if f.subject.startswith("event: ")]
    assert events == [k.subject for k in report.events[:200]]
    assert "event: RAM 0x00C7 goes up" in events  # seen 52 times
    assert "event: RAM 0x00C8 goes up" not in events  # seen 51 times
    (limits,) = [f for f in findings if f.subject == SEARCH_LIMITS]
    summary = (
        "compared the 40 kinds of event seen most often of 250; recorded the 200 kinds of event "
        "seen most often of 250; recorded the 200 relationships seen most often of 260"
    )
    assert limits.evidence[0].summary == summary
    assert limits.claim.endswith(summary)
    assert limits.evidence[0].details["event_kinds"] == 250
    assert limits.evidence[0].details["event_findings"] == 200
    assert limits.evidence[0].details["relationships"] == 260
    assert limits.evidence[0].details["relationship_findings"] == 200


def test_t2_the_200_relationships_seen_most_often_are_written_in_their_order() -> None:
    """T2 (AC 2): of 260 relationships, the 200 with the most supporting moments (ties: the
    subject), in the order they were found."""
    report = hand_report()
    findings = mapping_module._findings(report, QUICK)
    written = [f.subject for f in findings if f.subject.startswith("relationship: ")]
    # Supports 2 + n % 6: 44 have 2 (n % 6 == 0), 44 have 3, 43 each have 4 to 7. The 172 with
    # 4 to 7 are all kept, and 28 of the 44 with 3, those first by subject.
    threes = sorted(r.subject for r in report.relationships if len(r.supports) == 3)
    kept = {r.subject for r in report.relationships if len(r.supports) >= 4} | set(threes[:28])
    assert len(kept) == 200
    assert written == [r.subject for r in report.relationships if r.subject in kept]
    assert all(len(r.supports) >= 3 for r in report.relationships if r.subject in written)


def test_t2_the_limits_of_the_search_are_said_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    """Step 6: one log line, the same as the limits finding's evidence line."""
    with caplog.at_level(logging.INFO, logger="ai_goblin_gamer.understanding.mapping"):
        findings = mapping_module._findings(hand_report(), QUICK)
    (limits,) = [f for f in findings if f.subject == SEARCH_LIMITS]
    said = [r.getMessage() for r in caplog.records if r.name.endswith("understanding.mapping")]
    assert said == [limits.evidence[0].summary]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ai_goblin_gamer.understanding.mapping"):
        report = dataclasses.replace(
            hand_report(), events=(), relationships=(), kinds=10, compared=10
        )
        mapping_module._findings(report, QUICK)
    assert not [r for r in caplog.records if r.name.endswith("understanding.mapping")]
