"""A mapping session: Phase 3 put together (DESIGN.md §3.2, §3.3, §4).

From the current moment the lab plays with its own inputs, finds candidate values, events
and relationships, tries every button, and records it all in the game's notebook, including
what it looked for and did not find. Every input comes from the lab; nothing is written.

What it writes is bounded (T-711): at most ``MOST_EVENT_FINDINGS`` kinds of event and
``MOST_RELATIONSHIP_FINDINGS`` relationships, and whenever a bound leaves something out one
finding ("limits of the search") says so with the numbers. The report keeps everything found.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.understanding.candidates import Candidate, find_candidates
from ai_goblin_gamer.understanding.controls import (
    ControlEffect,
    input_copy_findings,
    learn_controls,
)
from ai_goblin_gamer.understanding.events import EventKind, find_events
from ai_goblin_gamer.understanding.findings import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    allowed_confidence,
)
from ai_goblin_gamer.understanding.finish import (
    END_OF_GAME,
    END_OF_LEVEL,
    Progress,
    end_of_game_not_seen,
    end_of_level,
    end_of_level_not_found,
    find_progress,
)
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.relationships import (
    MOST_KINDS,
    Relationship,
    relationship_search,
)
from ai_goblin_gamer.understanding.roles import name_values, record_roles
from ai_goblin_gamer.understanding.scoring import GAME_SCORE, find_game_score, named_values

LOG = logging.getLogger(__name__)
MOST_EVENT_FINDINGS = 200  # the kinds of event seen most often are recorded, at most this many
MOST_RELATIONSHIP_FINDINGS = 200  # the relationships seen most often are recorded, at most this
SEARCH_LIMITS = "limits of the search"
Tell = Callable[[str], None]


def _positive(value: object, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InvalidValueError(
            f"{name} must be a whole number of at least {minimum}, got {value!r}"
        )


@dataclass(frozen=True, slots=True)
class MappingSettings:
    probe_frames: int = 120  # short play to see which memory regions move at all
    play_frames: int = 600  # length of each exploration
    plays: int = 2  # independent explorations, for relationships
    block: int = 10  # frames each choice of buttons is held
    screen_every: int = 4  # capture the screen every n frames while exploring
    control_frames: int = 30
    control_repeats: int = 2
    seed: int = 0

    def __post_init__(self) -> None:
        _positive(self.probe_frames, "probe_frames")
        _positive(self.play_frames, "play_frames", 2)
        _positive(self.plays, "plays")
        _positive(self.block, "block")
        _positive(self.screen_every, "screen_every")
        _positive(self.control_frames, "control_frames")
        _positive(self.control_repeats, "control_repeats", 2)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise InvalidValueError(f"seed must be a whole number, got {self.seed!r}")


@dataclass(frozen=True, slots=True)
class MappingReport:
    watched: tuple[str, ...]
    skipped: tuple[str, ...]  # regions that didn't change during the probe
    frames_played: int
    with_cheats: bool
    candidates: tuple[Candidate, ...]
    events: tuple[EventKind, ...]
    relationships: tuple[Relationship, ...]
    controls: tuple[ControlEffect, ...]
    progress: tuple[Progress, ...] = field(default=())
    recorded: tuple[str, ...] = field(default=())  # subjects written to the notebook
    kinds: int = 0  # kinds of event seen over every exploration
    compared: int = 0  # of those, how many were compared for relationships (MOST_KINDS)


def lab_inputs(
    buttons: tuple[Button, ...], frames: int, block: int, seed: int
) -> list[list[Button]]:
    """The lab's own exploration inputs: a few buttons at a time, chosen by a seeded draw."""
    rng = random.Random(seed)
    steps: list[list[Button]] = []
    while len(steps) < frames:
        held = rng.sample(buttons, k=rng.randint(0, min(2, len(buttons))))
        steps.extend([held] * block)
    return steps[:frames]


def _not_found(subject: str, claim: str, summary: str, frames: int) -> Finding:
    search = Evidence(
        EvidenceKind.RECORDING, summary, supports=False, details={"frames_watched": frames}
    )
    return Finding(subject, claim, Confidence.UNKNOWN, (search,))


def _probe(
    adapter: EmulatorAdapter, buttons: tuple[Button, ...], settings: MappingSettings
) -> set[str]:
    """Regions that changed during a short play, read only a few times (not every frame).

    A large region that never changes, such as the game's ROM, is then not recorded.
    """
    regions = adapter.capabilities.regions

    def snapshot() -> dict[str, bytes]:
        return {r.name: adapter.read_memory(r.name, 0, r.size) for r in regions}

    steps = lab_inputs(buttons, settings.probe_frames, settings.block, settings.seed)
    half = len(steps) // 2
    snapshots = [snapshot()]
    for part in (steps[:half], steps[half:]):
        for held in part:
            adapter.set_buttons(held)
            adapter.advance_frames(1)
        snapshots.append(snapshot())
    adapter.set_buttons([])
    return {r.name for r in regions if len({s[r.name] for s in snapshots}) > 1}


def map_game(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    settings: MappingSettings | None = None,
    *,
    inputs: Sequence[Sequence[Iterable[Button]]] | None = None,
    progress: Tell | None = None,
) -> MappingReport:
    """Map the game from its current moment into ``notebook``; the game is put back after.

    The explorations play the lab's seeded random draws, or ``inputs`` when given: one
    sequence of button sets per exploration (``settings.plays`` of them, each
    ``settings.play_frames`` long), such as plays the lab steered itself. ``progress``, when
    given, is told in a few words before each stage of the play and of the calculation; if it
    raises, the mapping stops there and the game is put back.
    """
    settings = MappingSettings() if settings is None else settings
    if not isinstance(settings, MappingSettings):
        raise InvalidValueError(f"expected MappingSettings, got {settings!r}")
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be callable, got {progress!r}")
    tell: Tell = progress if progress is not None else _quiet
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    caps = adapter.capabilities
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        caps.require(needed)
    caps.require(Capability.SAVE_STATES)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    plays = _given_plays(inputs, settings, caps.buttons)
    probe = Experiment(adapter, [], screen=False, keep=False)  # holds the start state
    try:
        report = _session(adapter, notebook, settings, probe, plays, tell)
    except BaseException:
        with contextlib.suppress(GoblinError):
            probe.close()
        raise
    probe.close()
    return report


def _quiet(_text: str) -> None:
    pass


def _after(stage: str, tell: Tell) -> Tell:
    """``tell`` with the stage before what a stage's search tells ("looking for events, value
    V of N")."""

    def told(text: str) -> None:
        tell(f"{stage}, {text}")

    return told


def _given_plays(
    inputs: Sequence[Sequence[Iterable[Button]]] | None,
    settings: MappingSettings,
    buttons: tuple[Button, ...],
) -> list[list[list[Button]]] | None:
    if inputs is None:
        return None
    if isinstance(inputs, str | bytes) or not isinstance(inputs, Sequence):
        raise InvalidValueError("inputs must be a sequence of explorations")
    if len(inputs) != settings.plays:
        raise InvalidValueError(f"give {settings.plays} explorations, got {len(inputs)}")
    plays = []
    for play in inputs:
        if isinstance(play, str | bytes) or not isinstance(play, Sequence):
            raise InvalidValueError("each exploration is a sequence of button sets")
        if len(play) != settings.play_frames:
            raise InvalidValueError(
                f"each exploration must be {settings.play_frames} frames, got {len(play)}"
            )
        steps = []
        for held in play:
            pressed = list(held)
            for button in pressed:
                if button not in buttons:
                    raise InvalidValueError(f"the emulator did not report a button {button!r}")
            steps.append(pressed)
        plays.append(steps)
    return plays


def _session(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    settings: MappingSettings,
    probe: Experiment,
    given: list[list[list[Button]]] | None = None,
    tell: Tell = _quiet,
) -> MappingReport:
    caps = adapter.capabilities
    buttons = caps.buttons
    probe.restore()
    tell("probing memory")
    moved = _probe(adapter, buttons, settings)
    watched = tuple(r.name for r in caps.regions if r.name in moved)
    skipped = tuple(r.name for r in caps.regions if r.name not in moved)
    explore = Experiment(
        adapter,
        watched,
        screen=None,
        start=probe.start,
        screen_every=settings.screen_every,
        keep=False,
    )
    plays = []
    for n in range(settings.plays):
        tell(f"exploring, play {n + 1} of {settings.plays}")
        steps = (
            given[n]
            if given is not None
            else lab_inputs(buttons, settings.play_frames, settings.block, settings.seed + 1 + n)
        )
        plays.append(explore.run(steps, f"exploration {n + 1}"))
    cheats = not adapter.history.clean or any(p.written_to for p in plays)
    tell("looking for values that change")
    candidates = tuple(c for region in watched for c in find_candidates(plays[0].recording, region))
    tell("looking for events")
    observations = [
        (
            p.recording,
            find_events(p.recording, candidates, progress=_after("looking for events", tell)),
        )
        for p in plays
    ]
    events = observations[0][1]
    tell("looking for relationships")
    search = relationship_search(observations, candidates, progress=tell)
    tell("looking for progress")
    progress = find_progress(
        [p.recording for p in plays], candidates, progress=_after("looking for progress", tell)
    )
    explore.restore()
    tell("trying each button")
    controls = learn_controls(
        adapter, watched, frames=settings.control_frames, repeats=settings.control_repeats
    )
    cheats = cheats or not adapter.history.clean
    played = settings.probe_frames + settings.plays * settings.play_frames
    report = MappingReport(
        watched,
        skipped,
        played,
        cheats,
        candidates,
        events,
        search.relationships,
        controls,
        progress,
        kinds=search.kinds,
        compared=search.compared,
    )
    ruled_out = {
        f.subject for f in notebook if f.subject.startswith("progress: ") and f.contradicted
    }
    writing = []
    for finding in _findings(report, settings, ruled_out):
        held = notebook.get(finding.subject)
        if (
            finding.subject in (END_OF_LEVEL, END_OF_GAME)
            and finding.confidence is Confidence.UNKNOWN
            and held is not None
            and held.confidence > Confidence.UNKNOWN
        ):
            continue  # what was seen is never replaced by "not found this time"
        new = finding
        if finding.subject in ruled_out and held is not None:
            # Further play showed it isn't progress; seeing it rise again doesn't undo that.
            new = finding.with_evidence(*(e for e in held.evidence if not e.supports))
        writing.append(new)
    tell(f"writing {len(writing)} finding{'s' if len(writing) != 1 else ''}")
    recorded = []
    for new in writing:
        kept = notebook.record(new.marked_with_cheats() if cheats else new)
        recorded.append(kept.subject)
    tell("naming lives, health and position")
    roles = tuple(f.marked_with_cheats() if cheats else f for f in name_values(notebook))
    recorded += [s for s in record_roles(notebook, roles) if s not in recorded]
    score = find_game_score([p.recording for p in plays], candidates, named=named_values(notebook))
    held = notebook.get(GAME_SCORE)
    if not (
        score.confidence is Confidence.UNKNOWN
        and held is not None
        and held.confidence > Confidence.UNKNOWN
    ):  # what was seen is never replaced by "not found this time"
        notebook.record(score.marked_with_cheats() if cheats else score)
        if GAME_SCORE not in recorded:
            recorded.append(GAME_SCORE)
    return dataclasses.replace(report, recorded=tuple(recorded))


def _findings(
    report: MappingReport, settings: MappingSettings, ruled_out: set[str] | None = None
) -> list[Finding]:
    candidates, events, relationships = report.candidates, report.events, report.relationships
    watched, frames = report.watched, settings.play_frames
    where = ", ".join(watched) if watched else "no memory (nothing changed during the probe)"
    findings = [c.to_finding() for c in candidates]
    if not candidates:
        findings.append(
            _not_found(
                "candidate values",
                "not found: no memory value changed while the lab played",
                f"watched {where} for {frames} frames",
                frames,
            )
        )
    findings += [k.to_finding() for k in events[:MOST_EVENT_FINDINGS]]  # most often seen first
    if not events:
        findings.append(
            _not_found(
                "events",
                "not found: nothing changed in a way that looked like an event",
                f"looked for rare changes and scene cuts over {frames} frames",
                frames,
            )
        )
    findings += [r.to_finding() for r in _most_supported(relationships)]
    if not relationships:
        findings.append(
            _not_found(
                "relationships",
                "not found: no event reliably followed another or a value at its limit",
                f"compared {settings.plays} plays of {frames} frames",
                frames,
            )
        )
    findings += [c.to_finding() for c in report.controls]
    findings += list(input_copy_findings(report.controls))
    findings += [p.to_finding() for p in report.progress]
    level = end_of_level([p for p in report.progress if p.subject not in (ruled_out or set())])
    findings.append(level if level is not None else end_of_level_not_found(frames))
    findings.append(end_of_game_not_seen())  # only an ending look (T-408) can see it
    limits = search_limits(report, settings.plays)
    if limits is not None:
        LOG.info("%s", limits.evidence[0].summary)
        findings.append(limits)
    return findings


def _most_supported(relationships: Sequence[Relationship]) -> list[Relationship]:
    """The ``MOST_RELATIONSHIP_FINDINGS`` relationships seen most often (ties: subject), in
    the order they were found."""
    if len(relationships) <= MOST_RELATIONSHIP_FINDINGS:
        return list(relationships)
    ranked = sorted(range(len(relationships)), key=lambda i: _support_rank(relationships[i]))
    kept = set(ranked[:MOST_RELATIONSHIP_FINDINGS])
    return [r for i, r in enumerate(relationships) if i in kept]


def _support_rank(relationship: Relationship) -> tuple[int, str]:
    return (-len(relationship.supports), relationship.subject)


def search_limits(report: MappingReport, plays: int) -> Finding | None:
    """What the bounds of the search left out, with the numbers; None when nothing was.

    The evidence is the ``plays`` explorations, each from the same save state, that were
    searched (an experiment of that many trials)."""
    parts = []
    if report.compared < report.kinds:
        parts.append(
            f"compared the {report.compared} kinds of event seen most often of {report.kinds:,}"
        )
    if len(report.events) > MOST_EVENT_FINDINGS:
        parts.append(
            f"recorded the {MOST_EVENT_FINDINGS} kinds of event seen most often of "
            f"{len(report.events):,}"
        )
    if len(report.relationships) > MOST_RELATIONSHIP_FINDINGS:
        parts.append(
            f"recorded the {MOST_RELATIONSHIP_FINDINGS} relationships seen most often of "
            f"{len(report.relationships):,}"
        )
    if not parts:
        return None
    summary = "; ".join(parts)
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        summary,
        trials=plays,
        details={
            "kinds": report.kinds,
            "compared": report.compared,
            "most_kinds": MOST_KINDS,
            "event_kinds": len(report.events),
            "event_findings": min(len(report.events), MOST_EVENT_FINDINGS),
            "relationships": len(report.relationships),
            "relationship_findings": min(len(report.relationships), MOST_RELATIONSHIP_FINDINGS),
        },
    )
    claim = f"the search was bounded, so some of what it found isn't recorded: {summary}"
    return Finding(SEARCH_LIMITS, claim, allowed_confidence((evidence,)), (evidence,))
