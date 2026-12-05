"""Cheats as the lab makes them (DESIGN.md §3.4).

A cheat is made from one of the lab's own findings and records which. It is untested until a
test shows it works or fails, and that result carries the test's evidence. Nothing here
writes memory; the engine (T-402) does, and only there.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.core import GoblinError, InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    evidence_from_record,
    evidence_to_record,
)

CHEATS = "cheat"
MAX_CHEAT_BYTES = 8
MAX_ID = 48
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
_PREFIX = re.compile(r"[a-z0-9][a-z0-9-]{0,15}")
EMPTY_REGION = "region"  # written for a region whose name has no letter or digit


class CheatKind(Enum):
    HOLD = "hold a value"  # written every frame
    SET_ONCE = "set once"  # written once, when switched on
    LOCK = "lock a switch"  # a flag written every frame

    @property
    def every_frame(self) -> bool:
        return self is not CheatKind.SET_ONCE


class CheatStatus(Enum):
    UNTESTED = "untested"
    WORKS = "works"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Cheat:
    id: str
    kind: CheatKind
    region: str
    address: int
    data: bytes
    finding: str  # the subject of the finding it was made from
    description: str
    status: CheatStatus = CheatStatus.UNTESTED
    test_evidence: tuple[Evidence, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID.fullmatch(self.id):
            raise InvalidValueError(
                f"a cheat id is 1-48 lowercase letters, digits or '-', got {self.id!r}"
            )
        if not isinstance(self.kind, CheatKind):
            raise InvalidValueError(f"kind must be a CheatKind, got {self.kind!r}")
        for text, what in (
            (self.region, "region"),
            (self.finding, "finding"),
            (self.description, "description"),
        ):
            if not isinstance(text, str) or not text.strip():
                raise InvalidValueError(f"a cheat's {what} must be non-empty text")
        if isinstance(self.address, bool) or not isinstance(self.address, int) or self.address < 0:
            raise InvalidValueError(f"address must be a non-negative integer, got {self.address!r}")
        if not isinstance(self.data, bytes) or not 1 <= len(self.data) <= MAX_CHEAT_BYTES:
            raise InvalidValueError(f"a cheat writes 1-{MAX_CHEAT_BYTES} bytes")
        if not isinstance(self.status, CheatStatus):
            raise InvalidValueError(f"status must be a CheatStatus, got {self.status!r}")
        if not isinstance(self.test_evidence, tuple) or not all(
            isinstance(e, Evidence) for e in self.test_evidence
        ):
            raise InvalidValueError("test evidence must be a tuple of Evidence")
        _check_status(self.status, self.test_evidence)

    @property
    def tested(self) -> bool:
        return self.status is not CheatStatus.UNTESTED

    def with_result(self, works: bool, evidence: Iterable[Evidence]) -> Cheat:
        """The cheat after a test: works or failed, with the test's evidence."""
        if not isinstance(works, bool):
            raise InvalidValueError("works must be True or False")
        status = CheatStatus.WORKS if works else CheatStatus.FAILED
        return Cheat(
            self.id,
            self.kind,
            self.region,
            self.address,
            self.data,
            self.finding,
            self.description,
            status,
            tuple(evidence),
        )


def _slug(region: str) -> str:
    """A region's name as it goes into a cheat's id: lowercase, and every run of characters
    other than a-z and 0-9 one "-", none at either end ("region" when nothing is left)."""
    if not isinstance(region, str):
        raise InvalidValueError(f"a region's name must be text, got {region!r}")
    return re.sub(r"[^a-z0-9]+", "-", region.lower()).strip("-") or EMPTY_REGION


def cheat_id(prefix: str, region: str, address: int, value: int | None = None) -> str:
    """A valid cheat id from any region name (T-717): ``prefix``, the region's slug, the address
    in hex and the value (when given), joined by "-".

    When that is longer than 48 characters only the region's slug is shortened, so the address
    and the value are always whole and two cheats on one region never share an id.
    """
    if not isinstance(prefix, str) or not _PREFIX.fullmatch(prefix):
        raise InvalidValueError(
            f"a cheat id's prefix is 1-16 lowercase letters, digits or '-', "
            f"starting with a letter or digit, got {prefix!r}"
        )
    slug = _slug(region)
    if isinstance(address, bool) or not isinstance(address, int) or address < 0:
        raise InvalidValueError(f"address must be a non-negative integer, got {address!r}")
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise InvalidValueError(f"value must be a non-negative integer or None, got {value!r}")
    tail = f"{address:x}" if value is None else f"{address:x}-{value}"
    room = MAX_ID - len(prefix) - len(tail) - 2  # two "-" around the region's slug
    if room < 1:
        raise InvalidValueError(
            f"address 0x{address:x} and value {value} leave no room for a {MAX_ID}-character id"
        )
    return f"{prefix}-{slug[:room].rstrip('-')}-{tail}"


def _check_status(status: CheatStatus, evidence: tuple[Evidence, ...]) -> None:
    if status is CheatStatus.UNTESTED:
        if evidence:
            raise InvalidValueError("an untested cheat has no test evidence")
        return
    if not evidence or not all(e.kind is EvidenceKind.EXPERIMENT for e in evidence):
        raise InvalidValueError("a test result needs experiment evidence")
    if status is CheatStatus.WORKS and not all(e.supports for e in evidence):
        raise InvalidValueError("a cheat can't work when its test contradicts it")
    if status is CheatStatus.FAILED and all(e.supports for e in evidence):
        raise InvalidValueError("a failed cheat needs evidence that it failed")


def make_cheat(
    finding: Finding,
    *,
    id: str,
    kind: CheatKind,
    region: str,
    address: int,
    data: bytes,
    description: str,
) -> Cheat:
    """A new, untested cheat made from one of the lab's own findings."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"a cheat is made from a Finding, got {finding!r}")
    if finding.imported:
        raise InvalidValueError(
            f"{finding.subject!r} was imported; the lab only makes cheats from what it found itself"
        )
    if finding.confidence is Confidence.UNKNOWN:
        raise InvalidValueError(f"{finding.subject!r} is 'not found'; nothing to make a cheat from")
    return Cheat(id, kind, region, address, data, finding.subject, description)


# --- storage --------------------------------------------------------------------------------


def cheat_to_record(cheat: Cheat) -> dict[str, Any]:
    return {
        "id": cheat.id,
        "kind": cheat.kind.value,
        "region": cheat.region,
        "address": cheat.address,
        "data": cheat.data.hex(),
        "finding": cheat.finding,
        "description": cheat.description,
        "status": cheat.status.value,
        "test_evidence": [evidence_to_record(e) for e in cheat.test_evidence],
    }


def cheat_from_record(record: Mapping[str, Any]) -> Cheat:
    try:
        evidence = record["test_evidence"]
        if not isinstance(evidence, list):
            raise InvalidValueError("test_evidence must be a list")
        return Cheat(
            record["id"],
            CheatKind(record["kind"]),
            record["region"],
            record["address"],
            bytes.fromhex(record["data"]),
            record["finding"],
            record["description"],
            CheatStatus(record["status"]),
            tuple(evidence_from_record(e) for e in evidence),
        )
    except GoblinError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidValueError(f"not a valid cheat record: {exc!r}") from exc


def save_cheats(store: GameStore, cheats: Iterable[Cheat]) -> None:
    """Replace the game's stored cheats."""
    records: dict[str, dict[str, Any]] = {}
    for cheat in cheats:
        if not isinstance(cheat, Cheat):
            raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
        if cheat.id in records:
            raise InvalidValueError(f"two cheats share the id {cheat.id!r}")
        records[cheat.id] = cheat_to_record(cheat)
    store.put_all(CHEATS, records)


def load_cheats(store: GameStore) -> tuple[Cheat, ...]:
    cheats = []
    for key, record in store.all(CHEATS).items():
        try:
            cheat = cheat_from_record(record)
        except InvalidValueError as exc:
            raise StorageError(f"{store.path}: cheat {key!r} is damaged: {exc}") from exc
        if cheat.id != key:
            raise StorageError(f"{store.path}: cheat {key!r} is filed under the wrong name")
        cheats.append(cheat)
    return tuple(cheats)
