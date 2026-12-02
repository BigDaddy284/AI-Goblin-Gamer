"""The lab console's lines (T-613a): what the lab found, how sure, how much evidence."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.ui.console import console_line
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding


def found(level: Confidence, count: int, **kw: object) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.EXPERIMENT, "tried", frames=(Frame(n),), trials=2, **kw)  # type: ignore[arg-type]
        for n in range(count)
    )
    return Finding("RAM 0x0010", "RAM 0x0010 goes down when hit", level, evidence)


@pytest.mark.parametrize(
    ("level", "count", "text"),
    [
        (Confidence.CONFIRMED, 2, "confirmed, 2 pieces of evidence"),
        (Confidence.HIGH, 3, "high, 3 pieces of evidence"),
        (Confidence.MEDIUM, 1, "medium, 1 piece of evidence"),
        (Confidence.GUESS, 1, "guess, 1 piece of evidence"),
    ],
)
def test_what_how_sure_and_how_much_evidence(level: Confidence, count: int, text: str) -> None:
    assert console_line(found(level, count)) == f"RAM 0x0010 goes down when hit ({text})"


def test_not_found_and_marks() -> None:
    search = Evidence(EvidenceKind.RECORDING, "looked; none fits", supports=False)
    missing = Finding(
        "role: lives", "not found: no value seen to be lives", Confidence.UNKNOWN, (search,)
    )
    expected = "[role: lives] not found: no value seen to be lives (1 piece of evidence)"
    assert console_line(missing) == expected
    cheated = found(Confidence.MEDIUM, 1, with_cheats=True)
    assert console_line(cheated).endswith("(medium, 1 piece of evidence, found with cheats)")


def test_invalid_input_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        console_line("a finding")  # type: ignore[arg-type]
