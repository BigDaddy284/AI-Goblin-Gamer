"""The finding on memory areas that show others' bytes (T-704, T6)."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.observation.views import View, Views
from ai_goblin_gamer.understanding import (
    NO_VIEWS,
    VIEWS,
    Confidence,
    EvidenceKind,
    Notebook,
    finding_from_record,
    finding_to_record,
    view_claim,
    views_finding,
)
from ai_goblin_gamer.understanding.views import kept_claim

BUS = View("System Bus", (("RAM", (0, 2048, 4096, 6144)),), changed=8392, covered=200)
TWO = View("Mirror", (("WRAM", (16,)), ("SRAM", (100, 300))), changed=40, covered=40)
ONE_LEFT = View("Echo", (("A", (1,)),), changed=17, covered=16)


def test_the_claim_with_a_view() -> None:
    finding = views_finding([BUS], moments=8, frames=10)
    assert finding.subject == VIEWS == "memory areas that show others"
    assert finding.claim == (
        "System Bus shows RAM (4 times): left out, so each byte is watched once; 8192 changing "
        "bytes of it are in no other area and are no longer watched"
    )
    assert finding.confidence is Confidence.CONFIRMED


def test_the_claim_with_several_views_and_counts_of_one_and_none() -> None:
    finding = views_finding([TWO, ONE_LEFT])
    assert finding.claim == (
        "Mirror shows WRAM (1 time) and SRAM (2 times): left out, so each byte is watched once; "
        "every byte of it that changed is in an area it shows; "
        "Echo shows A (1 time): left out, so each byte is watched once; 1 changing byte of it "
        "is in no other area and is no longer watched"
    )
    assert view_claim(TWO) == finding.claim.split("; every")[0] + (
        "; every byte of it that changed is in an area it shows"
    )


def test_the_claim_with_no_view() -> None:
    finding = views_finding((), moments=3, frames=4)
    assert finding.claim == NO_VIEWS == "no memory area shows another's bytes"
    assert finding.confidence is Confidence.CONFIRMED
    (evidence,) = finding.evidence
    assert evidence.details["views"] == ()
    assert (evidence.details["moments"], evidence.details["frames"]) == (3, 4)


def test_the_evidence_carries_the_moments_frames_and_each_views_numbers() -> None:
    finding = views_finding([BUS, TWO], moments=8, frames=10)
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.supports
    assert not evidence.with_cheats
    assert evidence.trials == 8
    assert "8 moments, 10 frames apart" in evidence.summary
    assert json.loads(json.dumps(_plain(evidence.details))) == {
        "moments": 8,
        "frames": 10,
        "min_changing": 16,
        "views": [
            {
                "region": "System Bus",
                "shows": [{"region": "RAM", "offsets": [0, 2048, 4096, 6144]}],
                "changed": 8392,
                "covered": 200,
            },
            {
                "region": "Mirror",
                "shows": [
                    {"region": "WRAM", "offsets": [16]},
                    {"region": "SRAM", "offsets": [100, 300]},
                ],
                "changed": 40,
                "covered": 40,
            },
        ],
    }


def _plain(value: object) -> object:
    """Frozen details as plain JSON-ready data."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    return value


@pytest.mark.parametrize("views", [[BUS], [TWO, ONE_LEFT], []])
def test_through_a_notebook_record_and_back(views: list[View]) -> None:
    finding = views_finding(views, moments=5, frames=7)
    record = finding_to_record(finding)
    back = finding_from_record(json.loads(json.dumps(record)))
    assert back == finding
    book = Notebook(GameId("TEST", "crc32", "07040000"))
    book.record(finding)
    assert book.get(VIEWS) == finding


@pytest.mark.parametrize(
    ("views", "moments", "frames"),
    [(["view"], 8, 10), ([BUS], 1, 10), ([BUS], 8, 0), ([BUS], True, 10), ([BUS], 8, 2.5)],
)
def test_bad_input_is_refused(views: list[object], moments: object, frames: object) -> None:
    with pytest.raises(InvalidValueError):
        views_finding(views, moments=moments, frames=frames)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        view_claim("view")  # type: ignore[arg-type]


# --- T-723: an area kept for changing bytes of its own is said ---------------------------------

KEPT = View("Work", (("Copy", (512,)),), changed=432, covered=32)
KEPT_TWO = View("Bus", (("Copy", (1, 2)), ("Work", (0,))), changed=1793, covered=1728)
KEPT_ONE_MORE = View("Big", (("A", (0,)),), changed=81, covered=16)


def test_t8_t723_the_claim_with_kept_areas_written_out_by_hand() -> None:
    """T8 (AC 8): one clause for each kept area, after what was left out; counts of one."""
    assert kept_claim(KEPT) == "kept Work: it shows Copy but 400 changing bytes of it are its own"
    assert kept_claim(KEPT_TWO) == (
        "kept Bus: it shows Copy and Work but 65 changing bytes of it are its own"
    )
    assert views_finding((), kept=[KEPT, KEPT_TWO]).claim == (
        "no memory area shows another's bytes; kept Work: it shows Copy but 400 changing bytes "
        "of it are its own; kept Bus: it shows Copy and Work but 65 changing bytes of it are "
        "its own"
    )
    assert views_finding([ONE_LEFT], kept=[KEPT_ONE_MORE]).claim == (
        "Echo shows A (1 time): left out, so each byte is watched once; 1 changing byte of it "
        "is in no other area and is no longer watched; kept Big: it shows A but 65 changing "
        "bytes of it are its own"
    )
    one = View("Big", (("A", (0,)),), changed=81, covered=80)
    with pytest.raises(InvalidValueError):  # 1 of its own: never kept, it is a view
        views_finding((), kept=[one])
    with pytest.raises(InvalidValueError):
        kept_claim("kept")  # type: ignore[arg-type]


def test_t8_t723_kept_areas_come_with_find_views_answer() -> None:
    """The kept areas ``find_views`` gives (``Views.kept``) are said without being passed."""
    assert views_finding(Views([BUS], [KEPT])).claim == (views_finding([BUS], kept=[KEPT]).claim)
    assert views_finding(Views([BUS], [KEPT]), kept=()).claim == views_finding([BUS]).claim
    assert views_finding([BUS]).claim == views_finding(Views([BUS])).claim


def test_t8_t723_the_evidence_carries_each_kept_areas_numbers() -> None:
    finding = views_finding(Views((), [KEPT]), moments=8, frames=10)
    (evidence,) = finding.evidence
    assert "more than 64 changing bytes of its own is kept" in evidence.summary
    assert json.loads(json.dumps(_plain(evidence.details))) == {
        "moments": 8,
        "frames": 10,
        "min_changing": 16,
        "views": [],
        "most_unwatched": 64,
        "kept": [
            {
                "region": "Work",
                "shows": [{"region": "Copy", "offsets": [512]}],
                "changed": 432,
                "covered": 32,
            }
        ],
    }
    back = finding_from_record(json.loads(json.dumps(finding_to_record(finding))))
    assert back == finding
    book = Notebook(GameId("TEST", "crc32", "07230000"))
    book.record(finding)
    assert book.get(VIEWS) == finding


def test_t8_t723_bad_kept_areas_are_refused() -> None:
    with pytest.raises(InvalidValueError):
        views_finding([BUS], kept=["kept"])  # type: ignore[list-item]
