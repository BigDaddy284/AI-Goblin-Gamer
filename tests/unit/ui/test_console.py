"""The lab console's lines (T-613a): what the lab found, how sure, how much evidence."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.ui.console import (
    LINE_MOST,
    LOGGED,
    batch_lines,
    console_line,
    cut,
    kind_of,
)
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


# --- T-712: no line of unbounded length ------------------------------------------------------


def test_t4_a_text_is_cut_only_past_the_limit_and_says_how_much_was_left_out() -> None:
    assert LINE_MOST == 400
    at = "x" * 400
    assert cut(at) == at  # at the limit: as it is
    assert cut("y" + at) == "y" + "x" * 399 + "... (1 more character)"  # one over
    far = "z" * 10_000
    assert cut(far) == "z" * 400 + "... (9600 more characters)"  # far over
    assert cut("abcdef", 4) == "abcd... (2 more characters)"  # the count is of what was left
    assert cut("abcd", 4) == "abcd"
    assert cut("", 1) == ""


@pytest.mark.parametrize(
    ("text", "most"),
    [(None, 4), (3, 4), (b"bytes", 4), ("text", 0), ("text", -1), ("text", 2.5), ("text", True)],
)
def test_t4_bad_input_to_cut_is_refused(text: object, most: object) -> None:
    with pytest.raises(InvalidValueError):
        cut(text, most)  # type: ignore[arg-type]


def long_finding(claim_length: int) -> Finding:
    evidence = (Evidence(EvidenceKind.RECORDING, "seen"),)
    claim = "RAM 0x0010 " + "goes up, " * (claim_length // 9)
    return Finding("RAM 0x0010", claim, Confidence.MEDIUM, evidence)


def test_t4_a_console_line_is_never_longer_than_its_limit_and_the_note() -> None:
    for length in (100, 391, 400, 401, 5_000, 194_691):
        line = console_line(long_finding(length))
        whole = len(long_finding(length).claim) + len(" (medium, 1 piece of evidence)")
        if whole <= LINE_MOST:
            assert len(line) == whole  # short enough: whole, as before
        else:
            note = f"... ({whole - LINE_MOST} more characters)"
            assert line.endswith(note)
            assert len(line) == LINE_MOST + len(note)
    evidence = (Evidence(EvidenceKind.RECORDING, "seen"),)
    subject = Finding(
        "event: " + "RAM 0x0001 goes up, " * 1_000, "seen", Confidence.MEDIUM, evidence
    )
    line = console_line(subject)  # a long subject, written before the claim, is cut too
    assert line.startswith("[event: RAM 0x0001 goes up, ")
    assert len(line) <= LINE_MOST + len("... (99999 more characters)")


def simple(subject: str) -> Finding:
    return Finding(
        subject, "changes", Confidence.MEDIUM, (Evidence(EvidenceKind.RECORDING, "seen"),)
    )


def test_t5_a_subjects_kind_is_its_text_before_the_first_colon() -> None:
    assert kind_of("event: RAM 0x0001 goes up") == "event"
    assert kind_of("relationship: after a: b") == "relationship"
    assert kind_of("RAM 0x0010") == "values"
    assert kind_of("role:lives") == "values"  # a colon without its space is no kind
    with pytest.raises(InvalidValueError):
        kind_of(3)  # type: ignore[arg-type]


def test_t5_a_batch_of_20_is_a_line_each_and_of_21_counts_the_last() -> None:
    assert LOGGED == 20
    twenty = [simple(f"RAM 0x{n:04X}") for n in range(20)]
    assert batch_lines(twenty) == tuple(console_line(f) for f in twenty)
    one_more = [*twenty, simple("event: RAM 0x0001 goes up")]
    assert batch_lines(one_more) == (
        *(console_line(f) for f in twenty),
        "1 more finding (1 kind: event 1)",
    )
    assert batch_lines(()) == ()


def test_t5_the_rest_are_counted_by_kind_most_first_ties_by_name() -> None:
    first = [simple(f"role: {n}") for n in range(20)]  # their own lines; not counted
    rest = (
        [simple(f"event: RAM 0x{n:04X} goes up") for n in range(5)]
        + [simple(f"RAM 0x{n:04X}") for n in range(3)]
        + [simple(f"input copy: RAM 0x{n:04X}") for n in range(3)]
        + [simple("relationship: after a, b")]
    )
    lines = batch_lines([*first, *rest])
    assert lines[:20] == tuple(console_line(f) for f in first)
    assert lines[20:] == (
        "12 more findings (4 kinds: event 5, input copy 3, values 3, relationship 1)",
    )


def test_t5_of_12_kinds_10_are_named() -> None:
    first = [simple(f"RAM 0x{n:04X}") for n in range(20)]
    rest = [
        simple(f"kind{k:02d}: thing {n}") for k in range(12) for n in range(12 - k)
    ]  # kind00 12 times, kind01 11 times, ... kind11 once
    (counted,) = batch_lines([*first, *rest])[20:]
    assert counted == (
        "78 more findings (12 kinds: kind00 12, kind01 11, kind02 10, kind03 9, kind04 8, "
        "kind05 7, kind06 6, kind07 5, kind08 4, kind09 3)"
    )


def test_t5_the_counted_line_is_cut_too_and_bad_batches_are_refused() -> None:
    first = [simple(f"RAM 0x{n:04X}") for n in range(20)]
    wide = [simple("k" * 1_000 + f"{n}: x") for n in range(10)]
    (counted,) = batch_lines([*first, *wide])[20:]
    assert counted.startswith("10 more findings (10 kinds: ")
    assert len(counted) <= LINE_MOST + len("... (99999 more characters)")
    for bad in ("findings", None, [*first, "a finding"]):
        with pytest.raises(InvalidValueError):
            batch_lines(bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        batch_lines(first, 0)
