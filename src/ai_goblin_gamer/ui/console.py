"""Show mode's lab console (DESIGN.md §6.1): a short live log of what the lab records. No Qt.

Each line is one finding as the lab kept it: what it found, how sure it is, and how much
evidence stands behind it. The console is the lab's own log, so places stay as the lab wrote
them; the plain words are on the Map and in the Notebook.

No line is of unbounded length, whatever the lab found (T-712): a line longer than
``LINE_MOST`` characters is cut, and says how much was left out. A batch of findings recorded at
once gives at most ``LOGGED`` lines of its own and one line counting the rest by kind.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.wording import badge, marks
from ai_goblin_gamer.understanding import Confidence, Finding

CONSOLE_LINES = 200
LINE_MOST = 400  # characters of a console line; more are cut, and counted
LOGGED = 20  # findings of a batch written a line each; the rest are counted in one line
KINDS_NAMED = 10  # kinds of finding named in that line, most numerous first
NO_KIND = "values"  # the kind of a subject with no "kind: " before it, such as "RAM 0x0010"


def _whole(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{what} must be a whole number of at least 1, got {value!r}")
    return value


def cut(text: str, most: int = LINE_MOST) -> str:
    """``text`` as it is when it has at most ``most`` characters; otherwise its first ``most``
    characters followed by "... (N more characters)"."""
    if not isinstance(text, str):
        raise InvalidValueError(f"expected text, got {text!r}")
    _whole(most, "most")
    over = len(text) - most
    if over <= 0:
        return text
    return f"{text[:most]}... ({over} more character{'' if over == 1 else 's'})"


def kind_of(subject: str) -> str:
    """A subject's kind: its text before the first ": " ("event", "role", "relationship"), or
    ``NO_KIND`` when it has none."""
    if not isinstance(subject, str):
        raise InvalidValueError(f"expected a subject, got {subject!r}")
    kind, colon, _ = subject.partition(": ")
    return kind if colon else NO_KIND


def batch_lines(findings: Sequence[Finding], logged: int = LOGGED) -> tuple[str, ...]:
    """A batch's lines, for the log and the console alike: a console line for each of the first
    ``logged`` findings and, when there are more, one line "N more findings (K kinds: <kind>
    M, ...)" counting the rest by kind, the most numerous first (ties: by name), at most
    ``KINDS_NAMED`` named."""
    if isinstance(findings, str) or not isinstance(findings, Sequence):
        raise InvalidValueError(f"expected a sequence of findings, got {findings!r}")
    _whole(logged, "logged")
    lines = [console_line(f) for f in findings[:logged]]
    rest = findings[logged:]
    if rest:
        for finding in rest:
            if not isinstance(finding, Finding):
                raise InvalidValueError(f"expected a Finding, got {finding!r}")
        kinds = Counter(kind_of(f.subject) for f in rest)
        named = sorted(kinds.items(), key=lambda item: (-item[1], item[0]))[:KINDS_NAMED]
        lines.append(
            cut(
                f"{len(rest)} more finding{'' if len(rest) == 1 else 's'} ({len(kinds)} "
                f"kind{'' if len(kinds) == 1 else 's'}: "
                + ", ".join(f"{kind} {count}" for kind, count in named)
                + ")"
            )
        )
    return tuple(lines)


def console_line(finding: Finding) -> str:
    """ "[role: lives] RAM 0x0068 is lives: ... (confirmed, 2 pieces of evidence)": the subject
    first, unless the claim starts with it; cut at ``LINE_MOST`` characters."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    count = len(finding.evidence)
    pieces = f"{count} piece{'' if count == 1 else 's'} of evidence"
    sure = [] if finding.confidence is Confidence.UNKNOWN else [badge(finding.confidence).lower()]
    about = "" if finding.claim.startswith(finding.subject) else f"[{finding.subject}] "
    return cut(f"{about}{finding.claim} ({', '.join([*sure, pieces, *marks(finding)])})")
