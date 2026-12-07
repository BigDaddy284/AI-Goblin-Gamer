"""Naming values by what running out of them does (DESIGN.md §3.2, §3.5).

The lab knows no game's meanings. It names a value only from its own "at its limit"
relationships: when a value X at its lowest is followed by another value Y going down, X is
spent to protect Y; when it is followed by the progress value dropping back to its start, the
game started over. Chains of such links give health, lives and continues. Position comes
from the lab's own control experiments instead (see ``positions``).

Health, lives and continues are counts. A switch is never named one of them (T-729): a value
seen at fewer than two values, at only the two ends of a byte (0 and 255), or at only two
values going back and forth (more than one change). The role then says "not sure" and why.
The values judged are those seen in play without cheats when it moved there; when it held
still there, those it fell through while another value was held at its limit
(``fell_through``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.finish import END_OF_LEVEL
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.places import first_details, usable, value_places
from ai_goblin_gamer.understanding.positions import PositionReading, find_positions

GAME_OVER = "the game starting over"
LIVES_TEST = "lives test: "  # the infinite-lives cheat's test on a value (T-736)
LIVES_FAILED = "failed"  # the result a lives test records when holding it ended the game
SPENT = "spent while health ran out"  # what the lives test's play without the cheat spent (T-743)


class Role(Enum):
    HEALTH = "health"
    LIVES = "lives"
    CONTINUES = "continues"
    POSITION = "position"

    @property
    def subject(self) -> str:
        return f"role: {self.value}"


_SHAPES: dict[tuple[int, bool], tuple[Role, ...]] = {
    (1, True): (Role.LIVES,),
    (2, False): (Role.HEALTH, Role.LIVES),
    (2, True): (Role.HEALTH, Role.LIVES),
    (3, False): (Role.HEALTH, Role.LIVES, Role.CONTINUES),
    (3, True): (Role.HEALTH, Role.LIVES, Role.CONTINUES),
}


COUNTED = (Role.HEALTH, Role.LIVES, Role.CONTINUES)
BYTE_ENDS = frozenset({0, 255})  # a value seen only at both ends of a byte is a switch


def is_count(values_seen: Iterable[int], changes: int | None = None) -> bool:
    """False for a switch: fewer than 2 different values seen; or exactly 2 that are the two
    ends of a byte (0 and 255); or exactly 2 and more than one change (it went back and
    forth). True otherwise, also for 2 values with one change or ``changes`` not known (a
    count may move once in a short play)."""
    distinct = set(values_seen)
    if len(distinct) < 2:
        return False
    if len(distinct) == 2:
        if distinct == BYTE_ENDS:
            return False
        if changes is not None and changes > 1:
            return False
    return True


def _numbers(listed: object) -> list[int] | None:
    if not isinstance(listed, list | tuple) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in listed
    ):
        return None
    return list(listed)


def _number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class _Judged:
    """What a value is judged by: the values, how many changes, and whether they are what it
    fell through while another value was held at its limit."""

    values: list[int]
    changes: int | None
    fell: bool


def _values_seen(place: Mapping[str, Any]) -> _Judged | None:
    """What to judge a value by, from its finding's details: the values seen in play without
    cheats ("values") and their changes ("changes", else "changes_without") when it moved
    there (two values or more); when it held still there, those it fell through while another
    value was held at its limit ("fell_through", "changes_fell"), if listed. None when no
    values are listed (then it is judged as before T-729)."""
    values = _numbers(place.get("values"))
    if values is None:
        return None
    if len(set(values)) >= 2:
        changes = _number(place.get("changes"))
        if changes is None:
            changes = _number(place.get("changes_without"))
        return _Judged(values, changes, fell=False)
    fell = _numbers(place.get("fell_through"))
    if fell is None:
        return _Judged(values, None, fell=False)
    return _Judged(fell, _number(place.get("changes_fell")), fell=True)


def _not_a_count(role: Role, value: str, judged: _Judged) -> Finding:
    seen, fell = judged.values, judged.fell
    distinct = sorted(set(seen))
    if len(distinct) == 2:
        how = f"only switches between {distinct[0]} and {distinct[1]}"
    elif distinct:
        how = f"only took the value {distinct[0]}"
    else:
        how = "was never seen at any value"
    where = (
        "while another value was held at its limit (it held still in play without cheats)"
        if fell
        else "in play without cheats"
    )
    search = Evidence(
        EvidenceKind.RECORDING,
        f"{value} {how} {where}"
        + ("" if judged.changes is None else f", changing {judged.changes} time(s)")
        + "; a count is seen at more than two values, or at two (not both ends of a byte) "
        "changing once",
        supports=False,
        details={"named": value, "values": tuple(distinct), "changes": judged.changes},
    )
    return Finding(
        role.subject,
        f"not sure: {value} {how}, so it is not counted as {role.value}",
        Confidence.UNKNOWN,
        (search,),
    )


@dataclass(frozen=True, slots=True)
class _Link:
    source: str  # the value that runs out
    target: str  # the value that goes down, or GAME_OVER
    finding: Finding


def _progress_values(notebook: Notebook) -> set[str]:
    found = {
        f.subject.removeprefix("progress: ")
        for f in notebook
        if f.subject.startswith("progress: ") and usable(f)
    }
    level = notebook.get(END_OF_LEVEL)
    if level is not None and usable(level):
        details = first_details(level)
        if details is not None and isinstance(details.get("value_subject"), str):
            found.add(str(details["value_subject"]))
    return found


def _input_copies(notebook: Notebook) -> set[str]:
    return {
        f.subject.removeprefix(INPUT_COPY)
        for f in notebook
        if f.subject.startswith(INPUT_COPY) and usable(f)
    }


def _countdowns(notebook: Notebook) -> set[str]:
    return {
        f.subject.removeprefix(COUNTDOWN)
        for f in notebook
        if f.subject.startswith(COUNTDOWN) and usable(f)
    }


def _links(notebook: Notebook, places: Mapping[str, Any]) -> list[_Link]:
    progress = _progress_values(notebook)
    copies = _input_copies(notebook)  # copies of the pad are never a role
    clocks = _countdowns(notebook)  # running out of time is not running out of health
    links: list[_Link] = []
    for finding in notebook:
        if not finding.subject.startswith("relationship: ") or not usable(finding):
            continue
        if finding.contradicted:
            continue  # setting the value didn't bring the event: a coincidence
        details = first_details(finding)
        if details is None or details.get("relation") != "at limit":
            continue
        source = details.get("value_subject")
        effect = details.get("effect")
        if details.get("limit") != "lowest" or not isinstance(source, str) or source not in places:
            continue
        if source in copies or source in clocks:
            continue
        if not isinstance(effect, tuple):
            continue
        downs = {
            str(part[0])
            for part in effect
            if isinstance(part, tuple) and len(part) == 2 and part[1] == "goes down"
        } - {source}
        if downs & progress:
            links.append(_Link(source, GAME_OVER, finding))
        for target in sorted(downs - progress - copies):
            if target in places:
                links.append(_Link(source, target, finding))
    return links


def _chains(links: list[_Link]) -> list[list[_Link]]:
    """Chains of links, each value spent to protect the next, from start to end."""
    by_source: dict[str, set[str]] = {}
    for link in links:
        by_source.setdefault(link.source, set()).add(link.target)
    # When health runs out at the very end, the game also starts over; but that is because
    # the last life went with it. A target that another target leads to is not a target.
    reduced = {
        s: {t for t in ts if not any(t in by_source.get(u, set()) for u in ts - {t})}
        for s, ts in by_source.items()
    }
    clear = {s: next(iter(t)) for s, t in reduced.items() if len(t) == 1}
    first: dict[str, _Link] = {}
    for link in links:
        if clear.get(link.source) == link.target:
            first.setdefault(link.source, link)
    targets = set(clear.values())
    chains = []
    for start in sorted(s for s in clear if s not in targets):
        chain: list[_Link] = []
        at = start
        while at in first and len(chain) <= len(first):
            chain.append(first[at])
            at = first[at].target
        chains.append(chain)
    return chains


def _role_finding(role: Role, value: str, chain: list[_Link], place: Mapping[str, Any]) -> Finding:
    rests_on = [link for link in chain if value in (link.source, link.target)]
    level = min(link.finding.confidence for link in rests_on)
    out = [link for link in chain if link.source == value]
    if not out:
        claim = f"{value} is {role.value}: it goes down when {rests_on[0].source} runs out"
    elif out[0].target == GAME_OVER:
        claim = f"{value} is {role.value}: when it runs out, the game starts over"
    else:
        claim = f"{value} is {role.value}: when it runs out, {out[0].target} goes down"
    evidence = tuple(
        Evidence(
            e.kind,
            e.summary,
            frames=e.frames,
            trials=e.trials,
            state=e.state,
            supports=e.supports,
            with_cheats=e.with_cheats,
            details={
                **e.details,
                "role": role.value,
                "named": value,
                "via": link.finding.subject,
                "region": place.get("region"),
                "address": place.get("address"),
                "size": place.get("size", 1),
                "order": place.get("order"),
            },
        )
        for link in rests_on
        for e in link.finding.evidence
    )
    return Finding(role.subject, claim, level, evidence)


def _not_found(role: Role) -> Finding:
    looked = (
        "looked for a value that one held button moves up and another moves down, in the "
        "lab's own control experiments"
        if role is Role.POSITION
        else "looked for a value whose running out costs something, in the lab's own relationships"
    )
    search = Evidence(EvidenceKind.RECORDING, f"{looked}; none fits {role.value}", supports=False)
    return Finding(
        role.subject, f"not found: no value seen to be {role.value}", Confidence.UNKNOWN, (search,)
    )


def name_values(notebook: Notebook) -> tuple[Finding, ...]:
    """Role findings (or "not found" ones) from the notebook's own relationships.

    Nothing is recorded here; ``record_roles`` keeps them without losing a named role.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    places = value_places(notebook)
    ruled_out = ruled_out_lives(notebook)
    named: dict[Role, Finding] = {}
    unsure: dict[Role, Finding] = {}  # a switch that a chain would have named (T-729)
    # Where chains compete for a role, the best-supported one names it first: a chain resting
    # on checked experiments before one resting only on watching.
    chains = sorted(
        _chains(_links(notebook, places)),
        key=lambda c: min((link.finding.confidence for link in c), default=Confidence.UNKNOWN),
        reverse=True,  # stable: equally supported chains keep their order
    )
    for chain in chains:
        values = [link.source for link in chain]
        if chain and chain[-1].target != GAME_OVER:
            values.append(chain[-1].target)
        shape = _SHAPES.get((len(values), chain[-1].target == GAME_OVER if chain else False))
        if shape is None:
            continue  # a shape the lab can't name with any certainty
        for role, value in zip(shape, values, strict=True):
            if role in named:
                continue
            if role is Role.LIVES and value in ruled_out:
                continue  # holding it at its highest didn't keep the game going (T-736)
            judged = _values_seen(places[value])
            if (
                role in COUNTED
                and judged is not None
                and not is_count(judged.values, judged.changes)
            ):
                unsure.setdefault(role, _not_a_count(role, value, judged))
                continue
            named[role] = _role_finding(role, value, chain, places[value])
    position = _position(notebook, places)
    if position is not None:
        named[Role.POSITION] = position
    return tuple(named.get(role) or unsure.get(role) or _not_found(role) for role in Role)


def ruled_out_lives(notebook: Notebook) -> frozenset[str]:
    """Values the lab's own infinite-lives test showed aren't lives: held at their highest, the
    game still ended (T-736)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    out = set()
    for finding in notebook:
        if not finding.subject.startswith(LIVES_TEST) or finding.imported:
            continue
        details = first_details(finding)
        if details is not None and details.get("lives_test") == LIVES_FAILED:
            out.add(finding.subject.removeprefix(LIVES_TEST))
    return frozenset(out)


def _health_links(notebook: Notebook) -> list[_Link]:
    found = role_place(notebook, Role.HEALTH)
    if found is None:
        return []
    health = found[0]
    places = value_places(notebook)
    return [
        link
        for link in _links(notebook, places)
        if link.source == health and link.target != GAME_OVER
    ]


def spent_values(notebook: Notebook) -> tuple[str, ...]:
    """The values of the lab's own "spent while health ran out" finding (T-743), in its
    order, each once; only those the notebook knows as values (it records one for each byte
    that wasn't), so that each can be named."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    finding = notebook.get(SPENT)
    if finding is None or finding.imported:
        return ()
    details = first_details(finding)
    listed = None if details is None else details.get("spent")
    if not isinstance(listed, tuple):
        return ()
    places = value_places(notebook)
    names = (
        str(entry[0])
        for entry in listed
        if isinstance(entry, tuple) and entry and isinstance(entry[0], str)
    )
    return tuple(dict.fromkeys(name for name in names if name in places))


def lives_candidates(notebook: Notebook) -> tuple[str, ...]:
    """Each value that goes down when the named health runs out, in the order its relationship
    is met (the order ``name_values`` meets them in), then each value the lives test's play
    without the cheat spent while health ran out (``spent_values``, T-743), once each; no
    relationship's value when health isn't named (T-736)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    linked = [link.target for link in _health_links(notebook)]
    return tuple(dict.fromkeys([*linked, *spent_values(notebook)]))


def name_lives(notebook: Notebook, value: str) -> Finding:
    """The role finding naming ``value`` lives: from its own relationship, it goes down when
    the named health runs out (T-736); else from the "spent while health ran out" finding,
    it went down while health was held where it runs out until the game ended (T-743, at
    medium confidence). The relationship comes first when both fit. Nothing is recorded
    here."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    for link in _health_links(notebook):
        if link.target == value:
            return _role_finding(Role.LIVES, value, [link], value_places(notebook)[value])
    spent = notebook.get(SPENT)
    if spent is not None and value in spent_values(notebook):
        return _spent_role(value, spent, value_places(notebook)[value])
    raise InvalidValueError(
        f"{value!r} doesn't go down when the named health runs out, and wasn't spent while "
        "it ran out"
    )


def _spent_role(value: str, spent: Finding, place: Mapping[str, Any]) -> Finding:
    """Lives named from the "spent while health ran out" finding, its evidence that finding's
    (T-743)."""
    evidence = tuple(
        Evidence(
            e.kind,
            e.summary,
            frames=e.frames,
            trials=e.trials,
            state=e.state,
            supports=e.supports,
            with_cheats=e.with_cheats,
            details={
                **e.details,
                "role": Role.LIVES.value,
                "named": value,
                "via": spent.subject,
                "region": place.get("region"),
                "address": place.get("address"),
                "size": place.get("size", 1),
                "order": place.get("order"),
            },
        )
        for e in spent.evidence
    )
    claim = (
        f"{value} is {Role.LIVES.value}: it went down while health was held at the value it "
        "runs out at, until the game ended"
    )
    return Finding(Role.LIVES.subject, claim, Confidence.MEDIUM, evidence)


def _position(notebook: Notebook, places: Mapping[str, Mapping[str, Any]]) -> Finding | None:
    excluded = _input_copies(notebook) | _progress_values(notebook)
    readings = find_positions(notebook, places, excluded)
    if len(readings) == 1:
        return _position_finding(readings[0])
    if not readings:
        return None
    names = ", ".join(r.value for r in readings)
    search = Evidence(
        EvidenceKind.RECORDING,
        f"{len(readings)} values move up with one held button and down with another: {names}; "
        "the lab can't tell which is the position",
        supports=False,
        details={"candidates": tuple(r.value for r in readings)},
    )
    return Finding(
        Role.POSITION.subject,
        f"not sure: {names} could each be the position",
        Confidence.UNKNOWN,
        (search,),
    )


def _position_finding(reading: PositionReading) -> Finding:
    place = reading.place
    claim = (
        f"{reading.value} is {Role.POSITION.value}: holding {' or '.join(reading.up)} moves it "
        f"up and holding {' or '.join(reading.down)} moves it down"
    )
    evidence = tuple(
        Evidence(
            e.kind,
            e.summary,
            frames=e.frames,
            trials=e.trials,
            state=e.state,
            supports=e.supports,
            with_cheats=e.with_cheats,
            details={
                **e.details,
                "role": Role.POSITION.value,
                "named": reading.value,
                "via": finding.subject,
                "up": reading.up,
                "down": reading.down,
                "region": place.get("region"),
                "address": place.get("address"),
                "size": place.get("size", 1),
                "order": place.get("order"),
            },
        )
        for finding in reading.findings
        for e in finding.evidence
    )
    # The experiments are confirmed; calling the value the position is the lab's reading.
    return Finding(Role.POSITION.subject, claim, Confidence.HIGH, evidence)


def _rests_on_contradiction(notebook: Notebook, role: Finding) -> bool:
    """True if a relationship this named role rests on has since been contradicted."""
    for evidence in role.evidence:
        via = evidence.details.get("via")
        if isinstance(via, str):
            link = notebook.get(via)
            if link is not None and link.contradicted:
                return True
    return False


def record_roles(notebook: Notebook, roles: tuple[Finding, ...] | None = None) -> tuple[str, ...]:
    """Record role findings. A "not found" never replaces a role already named, unless a
    relationship that role rests on has since been contradicted: then it is withdrawn."""
    found = name_values(notebook) if roles is None else roles
    recorded = []
    for finding in found:
        held = notebook.get(finding.subject)
        if (
            finding.confidence is Confidence.UNKNOWN
            and held is not None
            and held.confidence > Confidence.UNKNOWN
            and not _rests_on_contradiction(notebook, held)
        ):
            continue
        notebook.record(finding)
        recorded.append(finding.subject)
    return tuple(recorded)


def role_place(notebook: Notebook, role: Role) -> tuple[str, Mapping[str, Any], Confidence] | None:
    """The named value, where it is, and how sure the lab is; None if not named."""
    finding = notebook.get(role.subject)
    if finding is None or finding.confidence <= Confidence.GUESS:
        return None
    details = first_details(finding)
    if details is None or not isinstance(details.get("named"), str):
        return None
    return str(details["named"]), details, finding.confidence
