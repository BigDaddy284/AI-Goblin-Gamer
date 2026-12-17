"""Show mode's run strip (DESIGN.md §6.1; T-616b). No Qt here.

The route of the counted run the lab is playing: every value of its progress value (the one
whose rise ends a level) that the lab knows of, each done, current or still to come, plus the
counters: health lost, lives lost and the run's time in game time. It is built only from the
run's real frames (``watching_runs``), never from a future the lab imagined.

Only what the run is judged on is counted (T-755c): lives lost are read where the referee reads
"no lives lost" (``lives_place``: the proven setback value, else the lives naming), and health
lost only for a challenge with a no-damage rule; for any other challenge it isn't shown.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.challenges import RuleKind, RunMoment, lives_place
from ai_goblin_gamer.cheats.scouting import ROUTE
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.reaching import REACHED
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    STAGES,
    Notebook,
    Role,
    Watched,
    watch_role,
    watched_at,
)
from ai_goblin_gamer.understanding.places import first_details, usable

FRAMES_PER_SECOND = 60
CANT_COUNT = "can't count"
NO_ROUTE = "route not known yet"
REPLAY = "Replay"


class StageState(Enum):
    DONE = "done"
    CURRENT = "current"
    TO_COME = "to come"


MARKS = {StageState.DONE: "✓", StageState.CURRENT: "▶", StageState.TO_COME: "·"}


@dataclass(frozen=True, slots=True)
class Stage:
    value: int
    state: StageState


@dataclass(frozen=True, slots=True)
class Strip:
    """Where a counted run is: its stages and counters, after ``frames`` real frames."""

    challenge: str
    progress: str | None  # the progress value's plain name; None if the lab doesn't know it
    stages: tuple[Stage, ...]
    health_lost: int | None  # None: health isn't named, so its falls can't be counted
    lives_lost: int | None
    frames: int
    replay: bool = False
    shows_health: bool = True  # False: the challenge has no no-damage rule (T-755c)

    @property
    def seconds(self) -> float:
        return self.frames / FRAMES_PER_SECOND

    @property
    def current(self) -> Stage | None:
        return next((s for s in self.stages if s.state is StageState.CURRENT), None)


def _value(record: FrameRecord, watched: Watched) -> int | None:
    data = record.memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        return None
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


def progress_value(notebook: Notebook) -> Watched | None:
    """The value whose rise ends a level, if the lab has found it itself."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    level = notebook.get(END_OF_LEVEL)
    place = first_details(level) if level is not None and usable(level) else None
    if place is None or not isinstance(place.get("value_subject"), str):
        return None
    try:
        return watched_at(str(place["value_subject"]), place)
    except InvalidValueError:
        return None


def _whole_numbers(values: Iterable[Any]) -> set[int]:
    return {v for v in values if isinstance(v, int) and not isinstance(v, bool)}


def _supporting(notebook: Notebook, subject: str) -> Iterable[Mapping[str, Any]]:
    finding = notebook.get(subject)
    if finding is not None:
        yield from (e.details for e in finding.evidence if e.supports)


def known_stages(notebook: Notebook, progress: Watched) -> set[int]:
    """Every value of ``progress`` the notebook says the lab has seen it reach: the route seen
    while scouting, the values reached with cheats and the stages looked at."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(progress, Watched):
        raise InvalidValueError(f"expected a Watched value, got {progress!r}")
    values: set[int] = set()
    for details in _supporting(notebook, ROUTE):
        if details.get("value_subject") == progress.subject:
            steps = details.get("steps", ())
            values |= _whole_numbers(s[1] for s in steps if isinstance(s, list | tuple) and s)
    for details in _supporting(notebook, f"{REACHED}{progress.subject}"):
        values |= _whole_numbers((details.get("before"), details.get("after")))
    stages = notebook.get(STAGES)
    for evidence in stages.evidence if stages is not None else ():
        values |= _whole_numbers(evidence.details.get("values", ()))  # looked at, either way
    return values


def _lives_watched(notebook: Notebook) -> Watched | None:
    """Where the referee reads "no lives lost" (``lives_place``), as a watched value."""
    place = lives_place(notebook)
    if place is None:
        return None
    try:
        return watched_at(place[0], place[1])
    except InvalidValueError:
        return None


class StripTracker:
    """Turns the moments of counted runs into run strips, starting again with each run."""

    def __init__(self) -> None:
        self._number = -1  # the last moment's number; -1 before any run
        self._challenge = ""
        self._replay = False
        self._progress: Watched | None = None
        self._name: str | None = None  # the progress value's plain name
        self._stages: set[int] = set()
        self._current: int | None = None
        self._falls: dict[Role, tuple[Watched, int | None, int] | None] = {}
        self._shows_health = True

    def see(self, moment: RunMoment, notebook: Notebook | None) -> Strip:
        """The strip after ``moment``. A run's first moment (number 0) starts a new strip from
        what ``notebook`` knows then; later moments must follow on, one frame at a time."""
        if not isinstance(moment, RunMoment):
            raise InvalidValueError(f"expected a RunMoment, got {moment!r}")
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        if moment.number == 0:
            self._begin(moment, notebook)
        elif moment.number != self._number + 1 or moment.replay != self._replay:
            raise InvalidValueError(
                f"moment {moment.number} doesn't follow moment {self._number} of the same run"
            )
        self._number = moment.number
        self._follow(moment.record)
        return self.strip()

    def _begin(self, moment: RunMoment, notebook: Notebook | None) -> None:
        self._challenge, self._replay = moment.challenge.name, moment.replay
        progress = progress_value(notebook) if notebook is not None else None
        self._progress, self._name, self._stages = progress, None, set()
        if notebook is not None and progress is not None:
            self._name = Wording(notebook).name(progress.subject).removeprefix("the ")
            self._stages = known_stages(notebook, progress)
        self._current = None
        self._shows_health = moment.challenge.rule(RuleKind.NO_DAMAGE) is not None
        health = (
            watch_role(notebook, Role.HEALTH)
            if notebook is not None and self._shows_health
            else None
        )
        lives = _lives_watched(notebook) if notebook is not None else None
        self._falls[Role.HEALTH] = None if health is None else (health, None, 0)
        self._falls[Role.LIVES] = None if lives is None else (lives, None, 0)

    def _follow(self, record: FrameRecord) -> None:
        if self._progress is not None:
            value = _value(record, self._progress)
            if value is not None:
                self._current = value
                self._stages.add(value)
        for role, falls in self._falls.items():
            if falls is None:
                continue
            watched, last, lost = falls
            value = _value(record, watched)
            if value is None:
                continue
            if last is not None and value < last:
                lost += last - value  # a fall; a rise is never counted back
            self._falls[role] = (watched, value, lost)

    def _lost(self, role: Role) -> int | None:
        falls = self._falls.get(role)
        return None if falls is None else falls[2]

    def strip(self) -> Strip:
        """The strip so far."""
        if self._number < 0:
            raise InvalidValueError("no run has been seen yet")
        current = self._current
        stages = tuple(
            Stage(
                v,
                StageState.CURRENT
                if v == current
                else StageState.DONE
                if current is not None and v < current
                else StageState.TO_COME,
            )
            for v in sorted(self._stages)
        )
        return Strip(
            self._challenge,
            self._name,
            stages,
            self._lost(Role.HEALTH),
            self._lost(Role.LIVES),
            self._number,
            self._replay,
            self._shows_health,
        )


def strip_text(strip: Strip) -> str:
    """ "No damage | level counter: ✓1 ▶2 ·3 | health lost 2 | lives lost 0 | 12.3 s"."""
    if not isinstance(strip, Strip):
        raise InvalidValueError(f"expected a Strip, got {strip!r}")
    head = f"{REPLAY} of {strip.challenge}" if strip.replay else strip.challenge
    if strip.progress is None or not strip.stages:
        route = NO_ROUTE
    else:
        chips = " ".join(f"{MARKS[s.state]}{s.value}" for s in strip.stages)
        route = f"{strip.progress}: {chips}"

    def lost(what: str, count: int | None) -> str:
        return f"{what} lost {CANT_COUNT if count is None else count}"

    parts = (
        head,
        route,
        *((lost("health", strip.health_lost),) if strip.shows_health else ()),
        lost("lives", strip.lives_lost),
        f"{strip.seconds:.1f} s",
    )
    return " | ".join(parts)
