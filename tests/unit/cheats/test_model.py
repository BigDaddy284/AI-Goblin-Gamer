from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.cheats import (
    Cheat,
    CheatKind,
    CheatStatus,
    cheat_from_record,
    cheat_to_record,
    load_cheats,
    make_cheat,
    save_cheats,
)
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding

GAME = GameId("NES", "md5", "e" * 32)


def finding(confidence: Confidence = Confidence.MEDIUM, *, imported: bool = False) -> Finding:
    seen = Evidence(
        EvidenceKind.MEMORY_CHANGE,
        "dropped when hit",
        supports=confidence is not Confidence.UNKNOWN,
    )
    return Finding("RAM 0x0035", "it goes down when hit", confidence, (seen,), imported=imported)


def cheat(**change: Any) -> Cheat:
    fields: dict[str, Any] = {
        "id": "full-health",
        "kind": CheatKind.HOLD,
        "region": "RAM",
        "address": 0x35,
        "data": b"\x03",
        "description": "keep RAM 0x0035 at 3",
    }
    fields.update(change)
    return make_cheat(finding(), **fields)


def trial(works: bool = True) -> Evidence:
    return Evidence(
        EvidenceKind.EXPERIMENT,
        "played 60 frames from a save state with and without it",
        frames=(Frame(10),),
        trials=2,
        state="s3",
        supports=works,
    )


@pytest.mark.parametrize("kind", list(CheatKind))
def test_made_from_a_finding(kind: CheatKind) -> None:
    made = cheat(kind=kind)
    assert made.finding == "RAM 0x0035"
    assert made.status is CheatStatus.UNTESTED
    assert not made.tested
    assert made.test_evidence == ()
    assert made.kind.every_frame is (kind is not CheatKind.SET_ONCE)


@pytest.mark.parametrize(
    "source",
    [
        finding(imported=True),
        finding(Confidence.UNKNOWN),
        "RAM 0x0035",
    ],
)
def test_only_the_labs_own_findings(source: Any) -> None:
    with pytest.raises(InvalidValueError):
        make_cheat(
            source,
            id="x",
            kind=CheatKind.HOLD,
            region="RAM",
            address=1,
            data=b"\x01",
            description="d",
        )


@pytest.mark.parametrize(
    "change",
    [
        {"id": ""},
        {"id": "Full Health"},
        {"id": "-lead"},
        {"id": "x" * 49},
        {"id": 3},
        {"kind": "hold"},
        {"region": ""},
        {"address": -1},
        {"address": True},
        {"address": 1.0},
        {"data": b""},
        {"data": bytes(9)},
        {"data": bytearray(b"\x01")},
        {"description": "  "},
    ],
)
def test_fields_checked(change: dict[str, Any]) -> None:
    with pytest.raises(InvalidValueError):
        cheat(**change)


def test_test_results() -> None:
    untested = cheat()
    works = untested.with_result(True, [trial()])
    assert works.status is CheatStatus.WORKS
    assert works.tested
    assert works.test_evidence == (trial(),)
    failed = untested.with_result(False, [trial(), trial(works=False)])
    assert failed.status is CheatStatus.FAILED
    retested = failed.with_result(True, [trial()])
    assert retested.status is CheatStatus.WORKS
    assert untested.status is CheatStatus.UNTESTED  # unchanged


@pytest.mark.parametrize(
    ("works", "evidence"),
    [
        (True, []),
        (False, []),
        (True, [trial(works=False)]),
        (False, [trial()]),
        (True, [Evidence(EvidenceKind.RECORDING, "looked fine")]),
    ],
)
def test_results_must_match_their_evidence(works: bool, evidence: list[Evidence]) -> None:
    with pytest.raises(InvalidValueError):
        cheat().with_result(works, evidence)


def test_status_only_through_tests() -> None:
    with pytest.raises(InvalidValueError):
        dataclasses.replace(cheat(), status=CheatStatus.WORKS)
    with pytest.raises(InvalidValueError):
        dataclasses.replace(cheat(), test_evidence=(trial(),))
    with pytest.raises(InvalidValueError):
        cheat().with_result(1, [trial()])  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        cheat().status = CheatStatus.WORKS  # type: ignore[misc]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[GameStore]:
    with GameStore(tmp_path, GAME) as opened:
        yield opened


def test_save_and_load(store: GameStore) -> None:
    cheats = [
        cheat(),
        cheat(id="level-3", kind=CheatKind.SET_ONCE, address=0x4C, data=b"\x02\x00").with_result(
            False, [trial(works=False)]
        ),
        cheat(id="switch", kind=CheatKind.LOCK, data=b"\x01").with_result(True, [trial()]),
    ]
    save_cheats(store, cheats)
    assert sorted(load_cheats(store), key=lambda c: c.id) == sorted(cheats, key=lambda c: c.id)
    save_cheats(store, cheats[:1])
    assert load_cheats(store) == (cheats[0],)


def test_duplicate_ids_refused(store: GameStore) -> None:
    with pytest.raises(InvalidValueError):
        save_cheats(store, [cheat(), cheat()])
    with pytest.raises(InvalidValueError):
        save_cheats(store, ["full-health"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "tamper",
    [
        lambda r: r.update(kind="teleport"),
        lambda r: r.update(data="zz"),
        lambda r: r.pop("finding"),
        lambda r: r.update(status="works"),
        lambda r: r.update(test_evidence="all good"),
        lambda r: r.update(address="0x35"),
    ],
)
def test_damaged_records_refused(store: GameStore, tamper: Any) -> None:
    record = cheat_to_record(cheat())
    tamper(record)
    with pytest.raises(InvalidValueError):
        cheat_from_record(record)
    store.put("cheat", "full-health", record)
    with pytest.raises(StorageError, match="damaged"):
        load_cheats(store)


def test_wrong_key_refused(store: GameStore) -> None:
    store.put("cheat", "other", cheat_to_record(cheat()))
    with pytest.raises(StorageError, match="wrong name"):
        load_cheats(store)
