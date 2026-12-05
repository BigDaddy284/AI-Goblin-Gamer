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
    cheat_id,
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


# --- T-717: a cheat's id is made safely from any region name ----------------------------------

ODD = (
    "Odd (Name) #2 / x \u2013 Gr\u00f6\u00dfe \u00e9"  # brackets, capitals, punctuation, non-ASCII
)
LONG = "Upper Work Area " * 6 + "Uppe"  # 100 characters


def valid(id_: str) -> Cheat:
    """The id passes the cheat's own check."""
    return Cheat(id_, CheatKind.HOLD, "RAM", 0, b"\x01", "RAM 0x0000", "keep it")


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (("hold", "RAM", 0x12, 5), "hold-ram-12-5"),  # a plain name
        (("hold", "RAM", 0x12), "hold-ram-12"),  # without a value
        (("runout", ODD, 0xC4, 0), "runout-odd-name-2-x-gr-e-c4-0"),
        (("set", LONG, 0x1A2B, 255), "set-upper-work-area-upper-work-area-upp-1a2b-255"),
        (("hold", LONG, 0x1A2B), "hold-upper-work-area-upper-work-area-upper-1a2b"),
        (("lock", "(( \u2013 ))", 3, 1), "lock-region-3-1"),  # no letter or digit
        (("lock", "", 3), "lock-region-3"),
    ],
)
def test_t1_cheat_ids_written_out_by_hand(arguments: tuple[Any, ...], expected: str) -> None:
    assert len(LONG) == 100
    made = cheat_id(*arguments)
    assert made == expected
    assert len(made) <= 48
    assert valid(made).id == made


def test_t1_a_long_name_keeps_the_whole_address_and_value() -> None:
    made = cheat_id("runout", LONG, 0xFFFF, 4294967295)
    assert len(made) == 48
    assert made.endswith("-ffff-4294967295")
    valid(made)


def test_t2_two_cheats_of_a_long_region_never_share_an_id() -> None:
    region = "Bank 1-2 / 3 (4) " * 6  # digits and "-" in the name too
    assert len(region) >= 100
    addresses = [k * 0x111 for k in range(200)]  # address lengths vary, so the cut does
    ids = {}
    for address in addresses:
        for value in (0, 9, 65535):
            made = cheat_id("runout", region, address, value)
            assert len(made) <= 48
            assert made.endswith(f"-{address:x}-{value}")
            valid(made)
            ids[made] = (address, value)
    assert len(ids) == 600


@pytest.mark.parametrize(
    "arguments",
    [
        ("", "RAM", 1, 2),  # prefix: empty
        ("Hold", "RAM", 1, 2),  # capitals
        ("-hold", "RAM", 1, 2),  # starts with "-"
        ("ho ld", "RAM", 1, 2),
        ("h" * 17, "RAM", 1, 2),  # too long
        (3, "RAM", 1, 2),
        ("hold", None, 1, 2),  # region: not text
        ("hold", b"RAM", 1, 2),
        ("hold", 5, 1, 2),
        ("hold", "RAM", -1, 2),  # address: negative
        ("hold", "RAM", True, 2),
        ("hold", "RAM", 1.5, 2),
        ("hold", "RAM", "1", 2),
        ("hold", "RAM", 1, -1),  # value: negative
        ("hold", "RAM", 1, True),
        ("hold", "RAM", 1, 1.5),
        ("hold", "RAM", 2**200, 2),  # no room left for an id of 48
    ],
)
def test_t3_bad_arguments_refused(arguments: tuple[Any, ...]) -> None:
    with pytest.raises(InvalidValueError):
        cheat_id(*arguments)


# Every (prefix, region, address, value, id) the existing tests made, measured on main at
# b968774 (running_out and proposals instrumented, the whole suite run): 667 different ids.
ON_MAIN = """
hold Echo 0 0 hold-echo-0-0
hold Echo 0 4244504319 hold-echo-0-4244504319
hold Echo 4 0 hold-echo-4-0
hold Echo 4 4177132283 hold-echo-4-4177132283
hold Echo 8 0 hold-echo-8-0
hold Echo 8 4243051197 hold-echo-8-4243051197
hold Echo 12 0 hold-echo-c-0
hold Echo 12 4042388211 hold-echo-c-4042388211
hold Echo 16 0 hold-echo-10-0
hold Echo 16 4241069667 hold-echo-10-4241069667
hold Large 0 66381270 hold-large-0-66381270
hold Large 0 4281426837 hold-large-0-4281426837
hold Large 4 0 hold-large-4-0
hold Large 5 1 hold-large-5-1
hold Large 6 2 hold-large-6-2
hold Large 7 3 hold-large-7-3
hold Large 8 117835012 hold-large-8-117835012
hold Large 8 4292853663 hold-large-8-4292853663
hold Large 12 64531842 hold-large-c-64531842
hold Large 12 4226208188 hold-large-c-4226208188
hold Large 16 252579084 hold-large-10-252579084
hold Large 16 4293910479 hold-large-10-4293910479
hold Large 20 66513372 hold-large-14-66513372
hold Large 20 4224226658 hold-large-14-4224226658
hold Large 28 24 hold-large-1c-24
hold Large 46 0 hold-large-2e-0
hold Large 47 1 hold-large-2f-1
hold Large 48 2 hold-large-30-2
hold Large 49 3 hold-large-31-3
hold Large 50 117835012 hold-large-32-117835012
hold Large 50 4292853663 hold-large-32-4292853663
hold Large 54 64531842 hold-large-36-64531842
hold Large 54 4226208188 hold-large-36-4226208188
hold Large 58 252579084 hold-large-3a-252579084
hold Large 58 4293910479 hold-large-3a-4293910479
hold Large 62 66513372 hold-large-3e-66513372
hold Large 62 4224226658 hold-large-3e-4224226658
hold Large 70 24 hold-large-46-24
hold Large 78 25363847 hold-large-4e-25363847
hold Large 78 4248863686 hold-large-4e-4248863686
hold Large 82 429 hold-large-52-429
hold Large 82 64895 hold-large-52-64895
hold RAM 0 0 hold-ram-0-0
hold RAM 0 6 hold-ram-0-6
hold RAM 1 0 hold-ram-1-0
hold RAM 1 1 hold-ram-1-1
hold RAM 1 3 hold-ram-1-3
hold RAM 1 5 hold-ram-1-5
hold RAM 2 0 hold-ram-2-0
hold RAM 2 3 hold-ram-2-3
hold RAM 2 5 hold-ram-2-5
hold RAM 2 20 hold-ram-2-20
hold RAM 2 40 hold-ram-2-40
hold RAM 3 0 hold-ram-3-0
hold RAM 3 3 hold-ram-3-3
hold RAM 3 5 hold-ram-3-5
hold RAM 3 150 hold-ram-3-150
hold RAM 3 200 hold-ram-3-200
hold RAM 4 0 hold-ram-4-0
hold RAM 4 2 hold-ram-4-2
hold RAM 4 5 hold-ram-4-5
hold RAM 4 16 hold-ram-4-16
hold RAM 4 59 hold-ram-4-59
hold RAM 6 0 hold-ram-6-0
hold RAM 6 249 hold-ram-6-249
hold RAM 6 300 hold-ram-6-300
hold RAM 6 2300 hold-ram-6-2300
hold RAM 9 200 hold-ram-9-200
hold RAM 19 0 hold-ram-13-0
hold RAM 19 40 hold-ram-13-40
hold RAM 19 254 hold-ram-13-254
hold RAM 20 0 hold-ram-14-0
hold RAM 20 2 hold-ram-14-2
hold RAM 45 0 hold-ram-2d-0
hold RAM 45 3 hold-ram-2d-3
hold RAM 46 0 hold-ram-2e-0
hold RAM 46 3 hold-ram-2e-3
hold RAM 48 0 hold-ram-30-0
hold RAM 48 90 hold-ram-30-90
hold RAM 51 0 hold-ram-33-0
hold RAM 51 1 hold-ram-33-1
hold RAM 51 246 hold-ram-33-246
hold RAM 51 255 hold-ram-33-255
hold RAM 52 0 hold-ram-34-0
hold RAM 52 254 hold-ram-34-254
hold RAM 52 255 hold-ram-34-255
hold RAM 58 2 hold-ram-3a-2
hold RAM 58 4 hold-ram-3a-4
hold RAM 61 0 hold-ram-3d-0
hold RAM 61 255 hold-ram-3d-255
hold RAM 63 0 hold-ram-3f-0
hold RAM 63 117 hold-ram-3f-117
hold RAM 65 0 hold-ram-41-0
hold RAM 65 9 hold-ram-41-9
hold RAM 65 12 hold-ram-41-12
hold RAM 69 0 hold-ram-45-0
hold RAM 69 60 hold-ram-45-60
hold RAM 74 0 hold-ram-4a-0
hold RAM 74 200 hold-ram-4a-200
hold RAM 83 0 hold-ram-53-0
hold RAM 83 10 hold-ram-53-10
hold RAM 84 0 hold-ram-54-0
hold RAM 84 28 hold-ram-54-28
hold RAM 84 243 hold-ram-54-243
hold RAM 85 0 hold-ram-55-0
hold RAM 85 90 hold-ram-55-90
hold RAM 91 124 hold-ram-5b-124
hold RAM 91 139 hold-ram-5b-139
hold RAM 91 178 hold-ram-5b-178
hold RAM 91 219 hold-ram-5b-219
hold RAM 104 0 hold-ram-68-0
hold RAM 104 60 hold-ram-68-60
hold RAM 111 100 hold-ram-6f-100
hold RAM 130 0 hold-ram-82-0
hold RAM 130 31 hold-ram-82-31
hold RAM 142 0 hold-ram-8e-0
hold RAM 142 192 hold-ram-8e-192
hold RAM 142 193 hold-ram-8e-193
hold RAM 142 200 hold-ram-8e-200
hold RAM 148 0 hold-ram-94-0
hold RAM 148 1 hold-ram-94-1
hold RAM 148 28 hold-ram-94-28
hold RAM 148 252 hold-ram-94-252
hold RAM 149 0 hold-ram-95-0
hold RAM 149 255 hold-ram-95-255
hold RAM 156 0 hold-ram-9c-0
hold RAM 156 59 hold-ram-9c-59
hold RAM 167 0 hold-ram-a7-0
hold RAM 167 31 hold-ram-a7-31
hold RAM 171 0 hold-ram-ab-0
hold RAM 171 1 hold-ram-ab-1
hold RAM 171 246 hold-ram-ab-246
hold RAM 171 254 hold-ram-ab-254
hold RAM 171 255 hold-ram-ab-255
hold RAM 172 0 hold-ram-ac-0
hold RAM 172 254 hold-ram-ac-254
hold RAM 172 255 hold-ram-ac-255
hold RAM 173 0 hold-ram-ad-0
hold RAM 173 12 hold-ram-ad-12
hold RAM 194 0 hold-ram-c2-0
hold RAM 194 31 hold-ram-c2-31
hold RAM 200 0 hold-ram-c8-0
hold RAM 200 255 hold-ram-c8-255
hold RAM 206 0 hold-ram-ce-0
hold RAM 206 116 hold-ram-ce-116
hold RAM 206 138 hold-ram-ce-138
hold RAM 206 177 hold-ram-ce-177
hold RAM 206 218 hold-ram-ce-218
hold RAM 208 193 hold-ram-d0-193
hold RAM 208 200 hold-ram-d0-200
hold RAM 222 0 hold-ram-de-0
hold RAM 222 9 hold-ram-de-9
hold RAM 222 12 hold-ram-de-12
hold RAM 229 0 hold-ram-e5-0
hold RAM 229 60 hold-ram-e5-60
hold RAM 230 0 hold-ram-e6-0
hold RAM 230 9 hold-ram-e6-9
hold RAM 230 12 hold-ram-e6-12
hold RAM 234 0 hold-ram-ea-0
hold RAM 234 182 hold-ram-ea-182
hold RAM 246 100 hold-ram-f6-100
hold RAM 247 0 hold-ram-f7-0
hold RAM 247 20 hold-ram-f7-20
hold RAM 248 0 hold-ram-f8-0
hold RAM 248 3 hold-ram-f8-3
hold RAM 249 99 hold-ram-f9-99
hold RAM 249 167 hold-ram-f9-167
hold RAM 249 206 hold-ram-f9-206
hold RAM 249 247 hold-ram-f9-247
hold RAM 261 1 hold-ram-105-1
hold RAM 261 254 hold-ram-105-254
hold RAM 262 0 hold-ram-106-0
hold RAM 262 255 hold-ram-106-255
hold RAM 269 0 hold-ram-10d-0
hold RAM 269 170 hold-ram-10d-170
hold RAM 278 128 hold-ram-116-128
hold RAM 278 167 hold-ram-116-167
hold RAM 278 252 hold-ram-116-252
hold RAM 278 464 hold-ram-116-464
hold RAM 281 0 hold-ram-119-0
hold RAM 281 40 hold-ram-119-40
hold RAM 285 6 hold-ram-11d-6
hold RAM 285 98 hold-ram-11d-98
hold RAM 285 137 hold-ram-11d-137
hold RAM 285 178 hold-ram-11d-178
hold RAM 291 0 hold-ram-123-0
hold RAM 291 255 hold-ram-123-255
hold RAM 303 0 hold-ram-12f-0
hold RAM 303 59 hold-ram-12f-59
hold RAM 310 0 hold-ram-136-0
hold RAM 310 28 hold-ram-136-28
hold RAM 311 0 hold-ram-137-0
hold RAM 311 28 hold-ram-137-28
hold RAM 325 0 hold-ram-145-0
hold RAM 325 59 hold-ram-145-59
hold RAM 325 252 hold-ram-145-252
hold RAM 335 193 hold-ram-14f-193
hold RAM 335 200 hold-ram-14f-200
hold RAM 347 0 hold-ram-15b-0
hold RAM 347 1 hold-ram-15b-1
hold RAM 347 246 hold-ram-15b-246
hold RAM 347 255 hold-ram-15b-255
hold RAM 348 0 hold-ram-15c-0
hold RAM 348 254 hold-ram-15c-254
hold RAM 348 255 hold-ram-15c-255
hold RAM 355 2 hold-ram-163-2
hold RAM 355 4 hold-ram-163-4
hold RAM 360 0 hold-ram-168-0
hold RAM 360 185 hold-ram-168-185
hold RAM 385 0 hold-ram-181-0
hold RAM 385 59 hold-ram-181-59
hold RAM 393 0 hold-ram-189-0
hold RAM 393 90 hold-ram-189-90
hold RAM 396 0 hold-ram-18c-0
hold RAM 396 40 hold-ram-18c-40
hold RAM 396 254 hold-ram-18c-254
hold RAM 397 0 hold-ram-18d-0
hold RAM 397 2 hold-ram-18d-2
hold RAM 403 2 hold-ram-193-2
hold RAM 403 4 hold-ram-193-4
hold RAM 404 0 hold-ram-194-0
hold RAM 404 243 hold-ram-194-243
hold RAM 410 0 hold-ram-19a-0
hold RAM 410 3 hold-ram-19a-3
hold RAM 413 0 hold-ram-19d-0
hold RAM 413 255 hold-ram-19d-255
hold RAM 423 0 hold-ram-1a7-0
hold RAM 423 200 hold-ram-1a7-200
hold RAM 429 0 hold-ram-1ad-0
hold RAM 433 0 hold-ram-1b1-0
hold RAM 433 59 hold-ram-1b1-59
hold RAM 441 0 hold-ram-1b9-0
hold RAM 441 3 hold-ram-1b9-3
hold RAM 442 0 hold-ram-1ba-0
hold RAM 442 40 hold-ram-1ba-40
hold RAM 442 254 hold-ram-1ba-254
hold RAM 443 0 hold-ram-1bb-0
hold RAM 443 2 hold-ram-1bb-2
hold RAM 452 0 hold-ram-1c4-0
hold RAM 452 255 hold-ram-1c4-255
hold RAM 458 0 hold-ram-1ca-0
hold RAM 458 28 hold-ram-1ca-28
hold RAM 462 0 hold-ram-1ce-0
hold RAM 462 114 hold-ram-1ce-114
hold RAM 469 0 hold-ram-1d5-0
hold RAM 469 242 hold-ram-1d5-242
hold RAM 469 243 hold-ram-1d5-243
hold RAM 475 0 hold-ram-1db-0
hold RAM 475 192 hold-ram-1db-192
hold RAM 489 0 hold-ram-1e9-0
hold RAM 489 100 hold-ram-1e9-100
hold RAM 499 0 hold-ram-1f3-0
hold RAM 538 0 hold-ram-21a-0
hold RAM 538 12 hold-ram-21a-12
hold RAM 538 57 hold-ram-21a-57
hold RAM 538 96 hold-ram-21a-96
hold RAM 538 137 hold-ram-21a-137
hold RAM 538 228 hold-ram-21a-228
hold RAM 538 393 hold-ram-21a-393
hold Small 0 0 hold-small-0-0
hold Small 1 1 hold-small-1-1
hold Small 2 2 hold-small-2-2
hold Small 3 3 hold-small-3-3
hold Small 4 117835012 hold-small-4-117835012
hold Small 4 4292853663 hold-small-4-4292853663
hold Small 8 64531842 hold-small-8-64531842
hold Small 8 4226208188 hold-small-8-4226208188
hold Small 12 252579084 hold-small-c-252579084
hold Small 12 4293910479 hold-small-c-4293910479
hold Small 16 66513372 hold-small-10-66513372
hold Small 16 4224226658 hold-small-10-4224226658
hold Small 24 24 hold-small-18-24
hold Unrelated 0 64729995 hold-unrelated-0-64729995
hold Unrelated 0 4288164298 hold-unrelated-0-4288164298
hold Unrelated 4 57662279 hold-unrelated-4-57662279
hold Unrelated 4 4226340290 hold-unrelated-4-4226340290
hold Unrelated 8 124043550 hold-unrelated-8-124043550
hold Unrelated 8 4294108632 hold-unrelated-8-4294108632
hold Unrelated 12 57265973 hold-unrelated-c-57265973
hold Unrelated 12 4091199912 hold-unrelated-c-4091199912
hold Unrelated 16 58454891 hold-unrelated-10-58454891
hold Unrelated 16 4224556913 hold-unrelated-10-4224556913
hold Unrelated 20 59181967 hold-unrelated-14-59181967
hold Unrelated 20 4224358760 hold-unrelated-14-4224358760
hold Unrelated 24 61559803 hold-unrelated-18-61559803
hold Unrelated 24 4288560604 hold-unrelated-18-4288560604
hold Unrelated 28 1510 hold-unrelated-1c-1510
hold Unrelated 28 65453 hold-unrelated-1c-65453
lock RAM 2 0 lock-ram-2-0
lock RAM 2 4 lock-ram-2-4
lock RAM 57 0 lock-ram-39-0
lock RAM 57 1 lock-ram-39-1
lock RAM 58 0 lock-ram-3a-0
lock RAM 58 1 lock-ram-3a-1
lock RAM 64 0 lock-ram-40-0
lock RAM 64 1 lock-ram-40-1
lock RAM 72 1 lock-ram-48-1
lock RAM 72 2 lock-ram-48-2
lock RAM 74 0 lock-ram-4a-0
lock RAM 74 1 lock-ram-4a-1
lock RAM 89 0 lock-ram-59-0
lock RAM 89 1 lock-ram-59-1
lock RAM 97 0 lock-ram-61-0
lock RAM 97 1 lock-ram-61-1
lock RAM 104 0 lock-ram-68-0
lock RAM 104 3 lock-ram-68-3
lock RAM 105 0 lock-ram-69-0
lock RAM 105 1 lock-ram-69-1
lock RAM 106 0 lock-ram-6a-0
lock RAM 106 1 lock-ram-6a-1
lock RAM 111 0 lock-ram-6f-0
lock RAM 111 1 lock-ram-6f-1
lock RAM 116 1 lock-ram-74-1
lock RAM 116 2 lock-ram-74-2
lock RAM 119 0 lock-ram-77-0
lock RAM 119 1 lock-ram-77-1
lock RAM 142 198 lock-ram-8e-198
lock RAM 142 199 lock-ram-8e-199
lock RAM 143 0 lock-ram-8f-0
lock RAM 143 1 lock-ram-8f-1
lock RAM 154 0 lock-ram-9a-0
lock RAM 154 3 lock-ram-9a-3
lock RAM 170 0 lock-ram-aa-0
lock RAM 170 1 lock-ram-aa-1
lock RAM 175 0 lock-ram-af-0
lock RAM 175 4 lock-ram-af-4
lock RAM 185 0 lock-ram-b9-0
lock RAM 185 1 lock-ram-b9-1
lock RAM 197 0 lock-ram-c5-0
lock RAM 197 1 lock-ram-c5-1
lock RAM 208 198 lock-ram-d0-198
lock RAM 208 199 lock-ram-d0-199
lock RAM 234 0 lock-ram-ea-0
lock RAM 234 1 lock-ram-ea-1
lock RAM 235 0 lock-ram-eb-0
lock RAM 235 1 lock-ram-eb-1
lock RAM 242 0 lock-ram-f2-0
lock RAM 242 1 lock-ram-f2-1
lock RAM 258 0 lock-ram-102-0
lock RAM 258 1 lock-ram-102-1
lock RAM 264 0 lock-ram-108-0
lock RAM 264 1 lock-ram-108-1
lock RAM 269 0 lock-ram-10d-0
lock RAM 269 1 lock-ram-10d-1
lock RAM 269 2 lock-ram-10d-2
lock RAM 270 0 lock-ram-10e-0
lock RAM 270 1 lock-ram-10e-1
lock RAM 272 0 lock-ram-110-0
lock RAM 272 1 lock-ram-110-1
lock RAM 290 0 lock-ram-122-0
lock RAM 290 3 lock-ram-122-3
lock RAM 301 0 lock-ram-12d-0
lock RAM 301 1 lock-ram-12d-1
lock RAM 307 0 lock-ram-133-0
lock RAM 307 1 lock-ram-133-1
lock RAM 312 0 lock-ram-138-0
lock RAM 312 1 lock-ram-138-1
lock RAM 325 0 lock-ram-145-0
lock RAM 325 1 lock-ram-145-1
lock RAM 332 0 lock-ram-14c-0
lock RAM 332 1 lock-ram-14c-1
lock RAM 335 198 lock-ram-14f-198
lock RAM 335 199 lock-ram-14f-199
lock RAM 341 0 lock-ram-155-0
lock RAM 341 1 lock-ram-155-1
lock RAM 360 0 lock-ram-168-0
lock RAM 360 1 lock-ram-168-1
lock RAM 361 0 lock-ram-169-0
lock RAM 361 1 lock-ram-169-1
lock RAM 362 0 lock-ram-16a-0
lock RAM 362 1 lock-ram-16a-1
lock RAM 372 0 lock-ram-174-0
lock RAM 372 1 lock-ram-174-1
lock RAM 373 0 lock-ram-175-0
lock RAM 373 1 lock-ram-175-1
lock RAM 381 0 lock-ram-17d-0
lock RAM 381 1 lock-ram-17d-1
lock RAM 387 0 lock-ram-183-0
lock RAM 387 1 lock-ram-183-1
lock RAM 395 0 lock-ram-18b-0
lock RAM 395 1 lock-ram-18b-1
lock RAM 403 0 lock-ram-193-0
lock RAM 403 4 lock-ram-193-4
lock RAM 406 0 lock-ram-196-0
lock RAM 406 4 lock-ram-196-4
lock RAM 414 0 lock-ram-19e-0
lock RAM 414 1 lock-ram-19e-1
lock RAM 450 0 lock-ram-1c2-0
lock RAM 450 1 lock-ram-1c2-1
lock RAM 462 0 lock-ram-1ce-0
lock RAM 462 1 lock-ram-1ce-1
lock RAM 463 0 lock-ram-1cf-0
lock RAM 463 1 lock-ram-1cf-1
lock RAM 467 0 lock-ram-1d3-0
lock RAM 467 1 lock-ram-1d3-1
lock RAM 477 0 lock-ram-1dd-0
lock RAM 477 1 lock-ram-1dd-1
lock RAM 481 0 lock-ram-1e1-0
lock RAM 481 1 lock-ram-1e1-1
lock RAM 514 0 lock-ram-202-0
lock RAM 514 1 lock-ram-202-1
lock RAM 539 0 lock-ram-21b-0
lock RAM 539 1 lock-ram-21b-1
runout Echo 0 0 runout-echo-0-0
runout Echo 4 0 runout-echo-4-0
runout Echo 8 0 runout-echo-8-0
runout Echo 12 0 runout-echo-c-0
runout Echo 16 0 runout-echo-10-0
runout Large 0 0 runout-large-0-0
runout Large 0 66381270 runout-large-0-66381270
runout Large 8 0 runout-large-8-0
runout Large 8 117835012 runout-large-8-117835012
runout Large 12 0 runout-large-c-0
runout Large 12 64531842 runout-large-c-64531842
runout Large 16 0 runout-large-10-0
runout Large 16 252579084 runout-large-10-252579084
runout Large 20 0 runout-large-14-0
runout Large 20 66513372 runout-large-14-66513372
runout Large 50 0 runout-large-32-0
runout Large 50 117835012 runout-large-32-117835012
runout Large 54 0 runout-large-36-0
runout Large 54 64531842 runout-large-36-64531842
runout Large 58 0 runout-large-3a-0
runout Large 58 252579084 runout-large-3a-252579084
runout Large 62 0 runout-large-3e-0
runout Large 62 66513372 runout-large-3e-66513372
runout Large 78 0 runout-large-4e-0
runout Large 78 25363847 runout-large-4e-25363847
runout Large 82 0 runout-large-52-0
runout Large 82 429 runout-large-52-429
runout RAM 1 0 runout-ram-1-0
runout RAM 1 3 runout-ram-1-3
runout RAM 3 0 runout-ram-3-0
runout RAM 3 150 runout-ram-3-150
runout RAM 4 0 runout-ram-4-0
runout RAM 4 2 runout-ram-4-2
runout RAM 6 0 runout-ram-6-0
runout RAM 19 0 runout-ram-13-0
runout RAM 20 0 runout-ram-14-0
runout RAM 46 0 runout-ram-2e-0
runout RAM 48 0 runout-ram-30-0
runout RAM 51 0 runout-ram-33-0
runout RAM 51 1 runout-ram-33-1
runout RAM 52 0 runout-ram-34-0
runout RAM 58 0 runout-ram-3a-0
runout RAM 58 2 runout-ram-3a-2
runout RAM 69 0 runout-ram-45-0
runout RAM 72 0 runout-ram-48-0
runout RAM 72 1 runout-ram-48-1
runout RAM 84 0 runout-ram-54-0
runout RAM 85 0 runout-ram-55-0
runout RAM 91 0 runout-ram-5b-0
runout RAM 91 124 runout-ram-5b-124
runout RAM 91 139 runout-ram-5b-139
runout RAM 104 0 runout-ram-68-0
runout RAM 106 0 runout-ram-6a-0
runout RAM 116 0 runout-ram-74-0
runout RAM 116 1 runout-ram-74-1
runout RAM 130 0 runout-ram-82-0
runout RAM 142 0 runout-ram-8e-0
runout RAM 142 192 runout-ram-8e-192
runout RAM 142 193 runout-ram-8e-193
runout RAM 142 198 runout-ram-8e-198
runout RAM 143 0 runout-ram-8f-0
runout RAM 148 0 runout-ram-94-0
runout RAM 156 0 runout-ram-9c-0
runout RAM 167 0 runout-ram-a7-0
runout RAM 171 0 runout-ram-ab-0
runout RAM 171 1 runout-ram-ab-1
runout RAM 172 0 runout-ram-ac-0
runout RAM 194 0 runout-ram-c2-0
runout RAM 197 0 runout-ram-c5-0
runout RAM 200 0 runout-ram-c8-0
runout RAM 206 0 runout-ram-ce-0
runout RAM 206 116 runout-ram-ce-116
runout RAM 206 138 runout-ram-ce-138
runout RAM 208 0 runout-ram-d0-0
runout RAM 208 193 runout-ram-d0-193
runout RAM 208 198 runout-ram-d0-198
runout RAM 229 0 runout-ram-e5-0
runout RAM 234 0 runout-ram-ea-0
runout RAM 235 0 runout-ram-eb-0
runout RAM 242 0 runout-ram-f2-0
runout RAM 248 0 runout-ram-f8-0
runout RAM 249 0 runout-ram-f9-0
runout RAM 249 99 runout-ram-f9-99
runout RAM 249 167 runout-ram-f9-167
runout RAM 264 0 runout-ram-108-0
runout RAM 269 0 runout-ram-10d-0
runout RAM 269 1 runout-ram-10d-1
runout RAM 270 0 runout-ram-10e-0
runout RAM 272 0 runout-ram-110-0
runout RAM 278 0 runout-ram-116-0
runout RAM 278 128 runout-ram-116-128
runout RAM 278 252 runout-ram-116-252
runout RAM 285 0 runout-ram-11d-0
runout RAM 285 6 runout-ram-11d-6
runout RAM 285 98 runout-ram-11d-98
runout RAM 291 0 runout-ram-123-0
runout RAM 301 0 runout-ram-12d-0
runout RAM 303 0 runout-ram-12f-0
runout RAM 310 0 runout-ram-136-0
runout RAM 335 0 runout-ram-14f-0
runout RAM 335 193 runout-ram-14f-193
runout RAM 335 198 runout-ram-14f-198
runout RAM 341 0 runout-ram-155-0
runout RAM 347 0 runout-ram-15b-0
runout RAM 347 1 runout-ram-15b-1
runout RAM 348 0 runout-ram-15c-0
runout RAM 355 0 runout-ram-163-0
runout RAM 355 2 runout-ram-163-2
runout RAM 360 0 runout-ram-168-0
runout RAM 361 0 runout-ram-169-0
runout RAM 373 0 runout-ram-175-0
runout RAM 381 0 runout-ram-17d-0
runout RAM 393 0 runout-ram-189-0
runout RAM 396 0 runout-ram-18c-0
runout RAM 397 0 runout-ram-18d-0
runout RAM 403 0 runout-ram-193-0
runout RAM 403 2 runout-ram-193-2
runout RAM 404 0 runout-ram-194-0
runout RAM 410 0 runout-ram-19a-0
runout RAM 414 0 runout-ram-19e-0
runout RAM 433 0 runout-ram-1b1-0
runout RAM 442 0 runout-ram-1ba-0
runout RAM 443 0 runout-ram-1bb-0
runout RAM 452 0 runout-ram-1c4-0
runout RAM 462 0 runout-ram-1ce-0
runout RAM 467 0 runout-ram-1d3-0
runout RAM 469 0 runout-ram-1d5-0
runout RAM 514 0 runout-ram-202-0
runout RAM 538 0 runout-ram-21a-0
runout RAM 538 12 runout-ram-21a-12
runout RAM 538 57 runout-ram-21a-57
runout RAM 538 228 runout-ram-21a-228
runout Small 4 0 runout-small-4-0
runout Small 4 117835012 runout-small-4-117835012
runout Small 8 0 runout-small-8-0
runout Small 8 64531842 runout-small-8-64531842
runout Small 12 0 runout-small-c-0
runout Small 12 252579084 runout-small-c-252579084
runout Small 16 0 runout-small-10-0
runout Small 16 66513372 runout-small-10-66513372
runout Unrelated 0 0 runout-unrelated-0-0
runout Unrelated 0 64729995 runout-unrelated-0-64729995
runout Unrelated 4 0 runout-unrelated-4-0
runout Unrelated 4 57662279 runout-unrelated-4-57662279
runout Unrelated 8 0 runout-unrelated-8-0
runout Unrelated 8 124043550 runout-unrelated-8-124043550
runout Unrelated 12 0 runout-unrelated-c-0
runout Unrelated 12 57265973 runout-unrelated-c-57265973
runout Unrelated 16 0 runout-unrelated-10-0
runout Unrelated 16 58454891 runout-unrelated-10-58454891
runout Unrelated 20 0 runout-unrelated-14-0
runout Unrelated 20 59181967 runout-unrelated-14-59181967
runout Unrelated 24 0 runout-unrelated-18-0
runout Unrelated 24 61559803 runout-unrelated-18-61559803
runout Unrelated 28 0 runout-unrelated-1c-0
runout Unrelated 28 1510 runout-unrelated-1c-1510
set Echo 0 4244504319 set-echo-0-4244504319
set Echo 4 4177132283 set-echo-4-4177132283
set Echo 8 4243051197 set-echo-8-4243051197
set Echo 12 4042388211 set-echo-c-4042388211
set Echo 16 4241069667 set-echo-10-4241069667
set Large 0 4281426837 set-large-0-4281426837
set Large 8 4292853663 set-large-8-4292853663
set Large 12 4226208188 set-large-c-4226208188
set Large 16 4293910479 set-large-10-4293910479
set Large 20 4224226658 set-large-14-4224226658
set Large 50 4292853663 set-large-32-4292853663
set Large 54 4226208188 set-large-36-4226208188
set Large 58 4293910479 set-large-3a-4293910479
set Large 62 4224226658 set-large-3e-4224226658
set Large 78 4248863686 set-large-4e-4248863686
set Large 82 64895 set-large-52-64895
set RAM 0 0 set-ram-0-0
set RAM 1 0 set-ram-1-0
set RAM 1 1 set-ram-1-1
set RAM 1 3 set-ram-1-3
set RAM 2 0 set-ram-2-0
set RAM 3 0 set-ram-3-0
set RAM 4 59 set-ram-4-59
set RAM 6 2300 set-ram-6-2300
set RAM 19 0 set-ram-13-0
set RAM 19 254 set-ram-13-254
set RAM 20 2 set-ram-14-2
set RAM 46 0 set-ram-2e-0
set RAM 46 3 set-ram-2e-3
set RAM 58 2 set-ram-3a-2
set RAM 65 0 set-ram-41-0
set RAM 65 12 set-ram-41-12
set RAM 72 2 set-ram-48-2
set RAM 74 0 set-ram-4a-0
set RAM 84 0 set-ram-54-0
set RAM 89 0 set-ram-59-0
set RAM 104 0 set-ram-68-0
set RAM 105 0 set-ram-69-0
set RAM 116 2 set-ram-74-2
set RAM 119 0 set-ram-77-0
set RAM 130 31 set-ram-82-31
set RAM 142 0 set-ram-8e-0
set RAM 142 192 set-ram-8e-192
set RAM 142 193 set-ram-8e-193
set RAM 142 200 set-ram-8e-200
set RAM 154 0 set-ram-9a-0
set RAM 156 0 set-ram-9c-0
set RAM 156 59 set-ram-9c-59
set RAM 167 31 set-ram-a7-31
set RAM 185 0 set-ram-b9-0
set RAM 194 31 set-ram-c2-31
set RAM 206 0 set-ram-ce-0
set RAM 208 193 set-ram-d0-193
set RAM 222 12 set-ram-de-12
set RAM 234 0 set-ram-ea-0
set RAM 235 1 set-ram-eb-1
set RAM 248 0 set-ram-f8-0
set RAM 248 3 set-ram-f8-3
set RAM 258 0 set-ram-102-0
set RAM 269 0 set-ram-10d-0
set RAM 269 2 set-ram-10d-2
set RAM 278 464 set-ram-116-464
set RAM 301 1 set-ram-12d-1
set RAM 303 59 set-ram-12f-59
set RAM 325 0 set-ram-145-0
set RAM 335 193 set-ram-14f-193
set RAM 341 0 set-ram-155-0
set RAM 355 2 set-ram-163-2
set RAM 360 0 set-ram-168-0
set RAM 362 0 set-ram-16a-0
set RAM 381 1 set-ram-17d-1
set RAM 385 0 set-ram-181-0
set RAM 385 59 set-ram-181-59
set RAM 387 0 set-ram-183-0
set RAM 395 0 set-ram-18b-0
set RAM 396 0 set-ram-18c-0
set RAM 396 254 set-ram-18c-254
set RAM 397 2 set-ram-18d-2
set RAM 403 0 set-ram-193-0
set RAM 403 2 set-ram-193-2
set RAM 404 0 set-ram-194-0
set RAM 406 0 set-ram-196-0
set RAM 410 0 set-ram-19a-0
set RAM 410 3 set-ram-19a-3
set RAM 423 0 set-ram-1a7-0
set RAM 433 59 set-ram-1b1-59
set RAM 442 0 set-ram-1ba-0
set RAM 442 254 set-ram-1ba-254
set RAM 443 2 set-ram-1bb-2
set RAM 462 0 set-ram-1ce-0
set RAM 463 0 set-ram-1cf-0
set RAM 469 0 set-ram-1d5-0
set RAM 481 0 set-ram-1e1-0
set RAM 538 0 set-ram-21a-0
set RAM 538 393 set-ram-21a-393
set RAM 539 0 set-ram-21b-0
set Small 4 4292853663 set-small-4-4292853663
set Small 8 4226208188 set-small-8-4226208188
set Small 12 4293910479 set-small-c-4293910479
set Small 16 4224226658 set-small-10-4224226658
set Unrelated 0 4288164298 set-unrelated-0-4288164298
set Unrelated 4 4226340290 set-unrelated-4-4226340290
set Unrelated 8 4294108632 set-unrelated-8-4294108632
set Unrelated 12 4091199912 set-unrelated-c-4091199912
set Unrelated 16 4224556913 set-unrelated-10-4224556913
set Unrelated 20 4224358760 set-unrelated-14-4224358760
set Unrelated 24 4288560604 set-unrelated-18-4288560604
set Unrelated 28 65453 set-unrelated-1c-65453
"""


def test_t7_every_id_of_the_existing_tests_is_unchanged() -> None:
    rows = [line.split(" ") for line in ON_MAIN.strip().splitlines()]
    assert len(rows) == 667
    for prefix, region, address, value, measured in rows:
        assert cheat_id(prefix, region, int(address), int(value)) == measured
