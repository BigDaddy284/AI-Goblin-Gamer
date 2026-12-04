"""The finding on memory areas that show others' bytes (T-704, T6)."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.observation.views import View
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
