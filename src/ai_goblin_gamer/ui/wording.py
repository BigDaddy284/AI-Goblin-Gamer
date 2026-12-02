"""Plain words for what the lab has found (DESIGN.md §6: plain language on the surface).

Findings name memory places by region and address ("RAM 0x01D7"). On the surface each place
gets a plain name instead: the names the lab gave it (health, lives, the level counter…), or
"value 1", "value 2"… in address order, the same in every finding. The raw words stay one
click deeper. No Qt here, so the wording is tested on its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.reaching import REACHED
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    ESCAPES,
    HIT_KIND,
    HITS,
    MEASURED,
    PLAY_START,
    SETTING,
    SETTINGS,
    STAGE,
    STAGES,
    Confidence,
    Evidence,
    Finding,
    Notebook,
    Role,
    role_place,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.finish import PROGRESS
from ai_goblin_gamer.understanding.places import first_details
from ai_goblin_gamer.understanding.positions import CONTROL

ROLE = "role: "

# A finding's kind, from the start of its subject; the first that matches wins.
KINDS: tuple[tuple[str, str], ...] = (
    (ROLE, "What a value is"),
    (CONTROL, "Controls"),
    (INPUT_COPY, "Controls"),
    ("event: ", "Events"),
    ("relationship: ", "Links"),
    (COUNTDOWN, "Values"),
    ("finish: ", "Finish signals"),
    (PROGRESS, "Progress"),
    (REACHED, "Scouting"),
    (SETTING, "Settings"),
    (SETTINGS, "Settings"),
    (HIT_KIND, "Hits"),
    (HITS, "Hits"),
    (STAGE, "Stages"),
    (STAGES, "Stages"),
    (PLAY_START, "Starting play"),
    (MEASURED, "Measurements"),
    (ESCAPES, "Measurements"),
)
VALUES = "Values"
OTHER = "Other"

# Badge colours (background, text), most sure greenest.
BADGE_COLOURS = {
    Confidence.CONFIRMED: ("#2e7d32", "#ffffff"),
    Confidence.HIGH: ("#00897b", "#ffffff"),
    Confidence.MEDIUM: ("#f9a825", "#000000"),
    Confidence.GUESS: ("#9e9e9e", "#000000"),
    Confidence.UNKNOWN: ("#e0e0e0", "#424242"),
}

BADGES = {
    Confidence.CONFIRMED: "Confirmed",
    Confidence.HIGH: "High",
    Confidence.MEDIUM: "Medium",
    Confidence.GUESS: "Guess",
    Confidence.UNKNOWN: "Not found",
}

_HEX = r"0x[0-9A-Fa-f]{4,}"  # places are written with at least four hex digits
_SPAN = rf"({_HEX})(?:-({_HEX}))?"
_REGION = r"[A-Z][A-Za-z0-9_]*"  # a memory region not named in any evidence
_SHOWN_FRAMES = 8  # frames listed in the details before "and N more"


def _check_notebook(notebook: object) -> Notebook:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return notebook


def _texts(finding: Finding) -> Iterator[str]:
    yield finding.subject
    yield finding.claim
    for evidence in finding.evidence:
        yield evidence.summary
    for judgement in finding.judgements:
        yield judgement.note


def _regions(notebook: Notebook) -> set[str]:
    regions = set()
    for finding in notebook:
        for evidence in finding.evidence:
            region = evidence.details.get("region")
            if isinstance(region, str) and region.strip():
                regions.add(region)
    return regions


class Wording:
    """Plain names for the places a notebook mentions, and plain words for its findings."""

    def __init__(self, notebook: Notebook) -> None:
        book = _check_notebook(notebook)
        known = sorted(_regions(book), key=lambda r: (-len(r), r))
        regions = "|".join([*(re.escape(r) for r in known), _REGION])
        self._pattern = re.compile(rf"(?<![\w-])(?:{regions}) {_SPAN}(?![\w-])")
        mentioned = {m.group(0) for f in book for text in _texts(f) for m in self._find(text)}
        self.names: dict[str, str] = {}
        self._name_found(book)
        rest = sorted((p for p in mentioned if p not in self.names), key=self._order)
        for number, place in enumerate(rest, start=1):
            self.names[place] = f"value {number}"

    def _find(self, text: str) -> Iterator[re.Match[str]]:
        return self._pattern.finditer(text)

    def _order(self, place: str) -> tuple[str, int, int]:
        span = self.span(place)
        return (place, 0, 0) if span is None else span  # pragma: no branch - found places

    def span(self, place: str) -> tuple[str, int, int] | None:
        """A place's region, first and last address ("RAM 0x0100-0x0101"); None if not one."""
        if not isinstance(place, str):
            raise InvalidValueError(f"a place is text, got {place!r}")
        match = self._pattern.fullmatch(place)
        if match is None:
            return None
        region = place[: match.start(1) - 1]
        start = int(match.group(1), 16)
        end = int(match.group(2), 16) if match.group(2) else start
        return (region, start, end)

    def _name_found(self, book: Notebook) -> None:
        """The names the lab gave, most telling first; a place keeps its first name."""
        for role in Role:
            named = role_place(book, role)
            if named is not None:
                self.names.setdefault(named[0], role.value)
        level = book.get(END_OF_LEVEL)
        details = first_details(level) if level is not None else None
        if details is not None and isinstance(details.get("value_subject"), str):
            self.names.setdefault(details["value_subject"], "the level counter")
        for prefix, name in ((HIT_KIND, "what tells hits apart"), (INPUT_COPY, "the pad copy")):
            for place in self._subjects(book, prefix):
                self.names.setdefault(place, name)
        for prefix, name in ((SETTING, "setting"), (COUNTDOWN, "timer")):
            places = [p for p in self._subjects(book, prefix) if p not in self.names]
            for number, place in enumerate(sorted(places, key=self._order), start=1):
                self.names[place] = name if len(places) == 1 else f"{name} {number}"

    def _subjects(self, book: Notebook, prefix: str) -> list[str]:
        places = []
        for finding in book:
            found = finding.confidence >= Confidence.MEDIUM and any(
                e.supports for e in finding.evidence
            )
            if found and finding.subject.startswith(prefix):
                place = finding.subject.removeprefix(prefix)
                if self._pattern.fullmatch(place):
                    places.append(place)
        return places

    def name(self, place: str) -> str:
        """The plain name of a place ("RAM 0x01D7"); the place itself if it isn't known."""
        if not isinstance(place, str):
            raise InvalidValueError(f"a place is text, got {place!r}")
        return self.names.get(place, place)

    def plain(self, text: str, *, own: str | None = None) -> str:
        """``text`` with every known place by its plain name; ``own`` is called "this value"."""
        if not isinstance(text, str):
            raise InvalidValueError(f"expected text, got {text!r}")

        def swap(match: re.Match[str]) -> str:
            place = match.group(0)
            name = self.names.get(place, place)
            if place == own or text.startswith(f" is {name}", match.end()):
                return "this value"  # not "health is health"
            return name

        return self._pattern.sub(swap, text)

    def own_place(self, finding: Finding) -> str | None:
        """The place a finding is about, if its subject names one."""
        subject = finding.subject
        if self._pattern.fullmatch(subject):
            return subject
        if subject.startswith(ROLE):
            details = first_details(finding)
            named = details.get("named") if details is not None else None
            return named if isinstance(named, str) else None
        for prefix in (SETTING, HIT_KIND, INPUT_COPY, COUNTDOWN, PROGRESS, REACHED):
            place = subject.removeprefix(prefix)
            if place != subject and self._pattern.fullmatch(place):
                return place
        return None

    def says(self, finding: Finding) -> str:
        """What the finding says, in plain words, its own place called "this value"."""
        return self.plain(finding.claim, own=self.own_place(finding))

    def claim(self, finding: Finding) -> str:
        """What the finding says, in plain words."""
        own = self.own_place(finding)
        text = self.plain(finding.claim, own=own)
        if own is not None and self._pattern.fullmatch(finding.subject):
            return f"{self.name(own)}: {text}"  # a value's own finding says which value
        return text

    def evidence_line(self, evidence: Evidence, *, own: str | None = None) -> str:
        """One piece of evidence: where it came from, how much, and what it showed."""
        if not isinstance(evidence, Evidence):
            raise InvalidValueError(f"expected Evidence, got {evidence!r}")
        notes = []
        if evidence.trials:
            notes.append(f"{evidence.trials} {'try' if evidence.trials == 1 else 'tries'}")
        if evidence.frames:
            count = len(evidence.frames)
            notes.append(f"{count} {'frame' if count == 1 else 'frames'}")
        if evidence.with_cheats:
            notes.append("with cheats on")
        source = evidence.kind.value.capitalize()
        if notes:
            source += f" ({', '.join(notes)})"
        line = f"{source}: {self.plain(evidence.summary, own=own)}"
        return line if evidence.supports else f"Against it. {line}"


def kind_of(finding: Finding) -> str:
    """A finding's plain kind, from its subject."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    for prefix, kind in KINDS:
        if finding.subject == prefix.rstrip(": ") or finding.subject.startswith(prefix):
            return kind
    if re.fullmatch(rf"(?:.+) {_SPAN}", finding.subject):
        return VALUES
    return OTHER


def badge(confidence: Confidence) -> str:
    if not isinstance(confidence, Confidence):
        raise InvalidValueError(f"expected a Confidence, got {confidence!r}")
    return BADGES[confidence]


def marks(finding: Finding) -> tuple[str, ...]:
    """What else to know at a glance: found with cheats, imported, contradicted."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    shown = []
    if finding.found_with_cheats:
        shown.append("found with cheats")
    if finding.imported:
        shown.append("imported")
    if finding.contradicted and any(e.supports for e in finding.evidence):
        shown.append("contradicted")  # a "not found" has only evidence against: not marked
    return tuple(shown)


def _value_text(value: Any) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_value_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, tuple | list):
        return "[" + ", ".join(_value_text(v) for v in value) + "]"
    return str(value)


def details_lines(finding: Finding) -> tuple[str, ...]:
    """The raw finding, one click deeper: subject, claim, and every evidence's own record."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    lines = [
        f"subject: {finding.subject}",
        f"claim: {finding.claim}",
        f"confidence: {finding.confidence.value}",
    ]
    if finding.imported:
        lines.append("imported: yes")
    for number, evidence in enumerate(finding.evidence, start=1):
        lines.append(f"evidence {number}: {evidence.kind.value}, {evidence.summary}")
        lines.append(f"  supports: {'yes' if evidence.supports else 'no'}")
        lines.extend(_evidence_details(evidence))
    for judgement in finding.judgements:
        note = f": {judgement.note}" if judgement.note else ""
        lines.append(f"judged: {judgement.verdict.value}{note}")
    return tuple(lines)


def _evidence_details(evidence: Evidence) -> Iterable[str]:
    if evidence.trials:
        yield f"  trials: {evidence.trials}"
    if evidence.frames:
        shown = ", ".join(str(f.number) for f in evidence.frames[:_SHOWN_FRAMES])
        more = len(evidence.frames) - _SHOWN_FRAMES
        yield f"  frames: {shown}" + (f" and {more} more" if more > 0 else "")
    if evidence.state is not None:
        yield f"  save state: {evidence.state}"
    if evidence.with_cheats:
        yield "  with cheats: yes"
    for key, value in evidence.details.items():
        yield f"  {key}: {_value_text(value)}"
