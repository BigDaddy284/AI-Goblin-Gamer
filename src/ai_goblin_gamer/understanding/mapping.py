"""A mapping session: Phase 3 put together (DESIGN.md §3.2, §3.3, §4).

From the current moment the lab plays with its own inputs, finds candidate values, events
and relationships, tries every button, and records it all in the game's notebook, including
what it looked for and did not find. Every input comes from the lab; nothing is written.
"""

from __future__ import annotations

import contextlib
import dataclasses
import random
from collections.abc import Iterable, Sequence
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
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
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
from ai_goblin_gamer.understanding.relationships import Relationship, find_relationships
from ai_goblin_gamer.understanding.roles import name_values, record_roles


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
) -> MappingReport:
    """Map the game from its current moment into ``notebook``; the game is put back after.

    The explorations play the lab's seeded random draws, or ``inputs`` when given: one
    sequence of button sets per exploration (``settings.plays`` of them, each
    ``settings.play_frames`` long), such as plays the lab steered itself.
    """
    settings = MappingSettings() if settings is None else settings
    if not isinstance(settings, MappingSettings):
        raise InvalidValueError(f"expected MappingSettings, got {settings!r}")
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
        report = _session(adapter, notebook, settings, probe, plays)
    except BaseException:
        with contextlib.suppress(GoblinError):
            probe.close()
        raise
    probe.close()
    return report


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
) -> MappingReport:
    caps = adapter.capabilities
    buttons = caps.buttons
    probe.restore()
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
    plays = [
        explore.run(
            given[n]
            if given is not None
            else lab_inputs(buttons, settings.play_frames, settings.block, settings.seed + 1 + n),
            f"exploration {n + 1}",
        )
        for n in range(settings.plays)
    ]
    cheats = not adapter.history.clean or any(p.written_to for p in plays)
    candidates = tuple(c for region in watched for c in find_candidates(plays[0].recording, region))
    observations = [(p.recording, find_events(p.recording, candidates)) for p in plays]
    events = observations[0][1]
    relationships = find_relationships(observations, candidates)
    progress = find_progress([p.recording for p in plays], candidates)
    explore.restore()
    controls = learn_controls(
        adapter, watched, frames=settings.control_frames, repeats=settings.control_repeats
    )
    cheats = cheats or not adapter.history.clean
    played = settings.probe_frames + settings.plays * settings.play_frames
    report = MappingReport(
        watched, skipped, played, cheats, candidates, events, relationships, controls, progress
    )
    recorded = []
    ruled_out = {
        f.subject for f in notebook if f.subject.startswith("progress: ") and f.contradicted
    }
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
        kept = notebook.record(new.marked_with_cheats() if cheats else new)
        recorded.append(kept.subject)
    roles = tuple(f.marked_with_cheats() if cheats else f for f in name_values(notebook))
    recorded += [s for s in record_roles(notebook, roles) if s not in recorded]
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
    findings += [k.to_finding() for k in events]
    if not events:
        findings.append(
            _not_found(
                "events",
                "not found: nothing changed in a way that looked like an event",
                f"looked for rare changes and scene cuts over {frames} frames",
                frames,
            )
        )
    findings += [r.to_finding() for r in relationships]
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
    return findings
