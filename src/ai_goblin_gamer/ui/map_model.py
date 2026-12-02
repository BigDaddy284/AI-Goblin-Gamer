"""What the lab knows about the game, grouped for the Map tab (DESIGN.md §6). No Qt here.

Player, enemies, items, progress, controls, game setup, and every other value the lab
watches. Events and links stay in the Notebook: they are the evidence behind the map.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.reaching import REACHED
from ai_goblin_gamer.ui.wording import VALUES, Wording, kind_of, marks
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    HIT_KIND,
    HITS,
    PLAY_START,
    SETTING,
    SETTINGS,
    STAGE,
    STAGES,
    Confidence,
    Finding,
    Notebook,
    Role,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.finish import PROGRESS
from ai_goblin_gamer.understanding.places import first_details
from ai_goblin_gamer.understanding.positions import CONTROL

GROUPS = (
    "Player",
    "Enemies",
    "Items",
    "Progress",
    "Controls",
    "Game setup",
    "Other values",
)
NOTHING_YET = "Nothing found yet"


@dataclass(frozen=True, slots=True)
class MapEntry:
    name: str  # plain
    says: str  # what the lab knows, plain
    confidence: Confidence
    marks: tuple[str, ...]
    subject: str  # the finding behind it
    place: str | None  # where in memory, raw ("RAM 0x01D7"), if it is one value


@dataclass(frozen=True, slots=True)
class MapGroup:
    name: str
    entries: tuple[MapEntry, ...]


def _number(text: str) -> tuple[tuple[int, int | str], ...]:
    return tuple((1, int(p)) if p.isdigit() else (0, p) for p in re.split(r"(\d+)", text))


class _Builder:
    def __init__(self, notebook: Notebook) -> None:
        self.book = notebook
        self.wording = Wording(notebook)
        self.used: set[str] = set()

    def entry(self, finding: Finding, name: str) -> MapEntry:
        self.used.add(finding.subject)
        place = self.wording.own_place(finding)
        if place is None and finding.subject in (END_OF_LEVEL, END_OF_GAME):
            details = first_details(finding)
            subject = details.get("value_subject") if details is not None else None
            place = subject if isinstance(subject, str) else None
        return MapEntry(
            name[:1].upper() + name[1:],
            self.wording.says(finding),
            finding.confidence,
            marks(finding),
            finding.subject,
            place,
        )

    def starting(self, prefix: str, name: Callable[[Finding], str]) -> list[MapEntry]:
        found = [f for f in self.book if f.subject.startswith(prefix)]
        entries = [self.entry(f, name(f)) for f in found]
        return sorted(entries, key=lambda e: _number(e.name))

    def single(self, subject: str, name: str) -> list[MapEntry]:
        finding = self.book.get(subject)
        return [] if finding is None else [self.entry(finding, name)]

    def place_name(self, prefix: str) -> Callable[[Finding], str]:
        return lambda f: self.wording.name(f.subject.removeprefix(prefix))


def _button_name(finding: Finding) -> str:
    """ "button Jump held, from frame 100" is "Jump held"."""
    return finding.subject.removeprefix(CONTROL).split(", from frame")[0]


def _stage_name(finding: Finding) -> str:
    """ "stage: RAM 0x014A at 1" is "the stage at 1"."""
    return f"the stage at {finding.subject.rsplit(' at ', 1)[-1]}"


NAMED_SUBJECTS = frozenset(
    {
        *(role.subject for role in Role),
        HITS,
        END_OF_LEVEL,
        END_OF_GAME,
        STAGES,
        PLAY_START,
        SETTINGS,
    }
)
NAMED_PREFIXES = (HIT_KIND, PROGRESS, STAGE, REACHED, CONTROL, INPUT_COPY, SETTING, COUNTDOWN)


def is_named(subject: str) -> bool:
    """True for a subject the Map lists by name; False for a plain value or anything else."""
    if not isinstance(subject, str):
        raise InvalidValueError(f"a subject is text, got {subject!r}")
    return subject in NAMED_SUBJECTS or subject.startswith(NAMED_PREFIXES)


def game_map(notebook: Notebook) -> tuple[MapGroup, ...]:
    """The groups in order, each with its entries."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    build = _Builder(notebook)
    player: list[MapEntry] = []
    for role in Role:
        player += build.single(role.subject, role.value.capitalize())
    enemies = build.starting(HIT_KIND, lambda _: "What tells hits apart")
    if not enemies:
        enemies = build.single(HITS, "What tells hits apart")
    progress = [
        *build.single(END_OF_LEVEL, "End of a level"),
        *build.single(END_OF_GAME, "End of the game"),
        *build.starting(PROGRESS, build.place_name(PROGRESS)),
        *build.starting(STAGE, _stage_name),
        *build.single(STAGES, "Stages that end on their own"),
        *build.single(PLAY_START, "How play starts"),
        *build.starting(REACHED, lambda f: f"Reached with cheats: {build.place_name(REACHED)(f)}"),
    ]
    controls = [
        *build.starting(CONTROL, _button_name),
        *build.starting(INPUT_COPY, lambda _: "The pad copy"),
    ]
    setup = [
        *build.starting(SETTING, build.place_name(SETTING)),
        *build.single(SETTINGS, "Settings looked for"),
    ]
    others = build.starting(COUNTDOWN, build.place_name(COUNTDOWN))
    named = {e.place for e in [*player, *enemies, *progress, *setup, *others] if e.place}
    values = [
        f
        for f in notebook
        if f.subject not in build.used and kind_of(f) == VALUES and f.subject not in named
    ]
    others += sorted(
        (build.entry(f, build.wording.name(f.subject)) for f in values),
        key=lambda e: _number(e.name),
    )
    parts: Iterable[list[MapEntry]] = (player, enemies, [], progress, controls, setup, others)
    return tuple(
        MapGroup(name, tuple(entries)) for name, entries in zip(GROUPS, parts, strict=True)
    )
