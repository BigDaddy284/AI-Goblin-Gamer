"""Show mode's lab console (DESIGN.md §6.1): a short live log of what the lab records. No Qt.

Each line is one finding as the lab kept it: what it found, how sure it is, and how much
evidence stands behind it. The console is the lab's own log, so places stay as the lab wrote
them; the plain words are on the Map and in the Notebook.
"""

from __future__ import annotations

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.wording import badge, marks
from ai_goblin_gamer.understanding import Confidence, Finding

CONSOLE_LINES = 200


def console_line(finding: Finding) -> str:
    """ "RAM 0x0068 is lives: ... (confirmed, 2 pieces of evidence)"."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    count = len(finding.evidence)
    pieces = f"{count} piece{'' if count == 1 else 's'} of evidence"
    sure = [] if finding.confidence is Confidence.UNKNOWN else [badge(finding.confidence).lower()]
    return f"{finding.claim} ({', '.join([*sure, pieces, *marks(finding)])})"
