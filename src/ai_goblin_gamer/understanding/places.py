"""Where the lab's values are, from its own findings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ai_goblin_gamer.understanding.findings import Confidence, Finding

VALUE_KINDS = ("counter", "multi-byte number", "bounded value")


def usable(finding: Finding) -> bool:
    """The lab's own finding, at medium or above, not seen only with cheats."""
    return (
        not finding.imported
        and finding.confidence >= Confidence.MEDIUM
        and not finding.found_with_cheats
    )


def first_details(finding: Finding) -> Mapping[str, Any] | None:
    """The raw details of the finding's first supporting evidence, if any."""
    for evidence in finding.evidence:
        if evidence.supports:
            return evidence.details
    return None


def value_places(findings: Iterable[Finding]) -> dict[str, Mapping[str, Any]]:
    """Where each value is (region, address, size, order), from the lab's own usable findings."""
    places: dict[str, Mapping[str, Any]] = {}
    for finding in findings:
        if not isinstance(finding, Finding) or not usable(finding):
            continue
        details = first_details(finding)
        if details is not None and details.get("kind") in VALUE_KINDS:
            places[finding.subject] = details
    return places
