"""Show mode's discovery and decision cards (DESIGN.md §6.1). No Qt here.

"AI discovery #3: ..." when a thing the Map lists by name first reaches high confidence;
"AI decision #2: ..." when the lab says a deliberate choice as it makes it. Cards are words
only: making them changes nothing the lab does, records or keeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.map_model import game_map, is_named
from ai_goblin_gamer.understanding import Confidence, Finding, Notebook
from ai_goblin_gamer.understanding.controls import INPUT_COPY
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.finish import PROGRESS
from ai_goblin_gamer.understanding.positions import CONTROL

# Logged in the console and shown elsewhere, not worth a card each: controls and the pad copy
# come in a burst of eight or more; progress and timers have many candidates at high
# confidence before one is used (end of a level, the readouts).
QUIET_PREFIXES = (CONTROL, INPUT_COPY, PROGRESS, COUNTDOWN)


class CardKind(Enum):
    DISCOVERY = "AI discovery"
    DECISION = "AI decision"


@dataclass(frozen=True, slots=True)
class Card:
    kind: CardKind
    number: int
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CardKind):
            raise InvalidValueError(f"expected a CardKind, got {self.kind!r}")
        if isinstance(self.number, bool) or not isinstance(self.number, int) or self.number < 1:
            raise InvalidValueError(f"a card's number is a whole number >= 1, got {self.number!r}")
        if not isinstance(self.text, str) or not self.text.strip():
            raise InvalidValueError("a card says something")

    @property
    def title(self) -> str:
        return f"{self.kind.value} #{self.number}: {self.text}"


def discovers(finding: Finding) -> bool:
    """Whether this finding is worth a discovery card (seen for the first time or not)."""
    if not isinstance(finding, Finding):
        raise InvalidValueError(f"expected a Finding, got {finding!r}")
    subject = finding.subject
    return (
        is_named(subject)
        and not subject.startswith(QUIET_PREFIXES)
        and finding.confidence >= Confidence.HIGH
    )


def _plain(finding: Finding, notebook: Notebook) -> str:
    """ "Lives: it goes down when health runs out", in the Map's words."""
    for group in game_map(notebook):
        for entry in group.entries:
            if entry.subject == finding.subject:
                says = entry.says.removeprefix(f"this value is {entry.name.lower()}: ")
                return f"{entry.name}: {says}"
    return finding.claim  # pragma: no cover - every named finding is on the Map


class CardMaker:
    """Numbers one job's cards: discoveries and decisions each from 1."""

    def __init__(self) -> None:
        self._numbers = dict.fromkeys(CardKind, 0)
        self._discovered: set[str] = set()

    def _card(self, kind: CardKind, text: str) -> Card:
        self._numbers[kind] += 1
        return Card(kind, self._numbers[kind], text)

    def decision(self, text: str) -> Card:
        if not isinstance(text, str) or not text.strip():
            raise InvalidValueError("a decision says what was decided")
        return self._card(CardKind.DECISION, text)

    def discovery(self, finding: Finding, notebook: Notebook) -> Card | None:
        """A card the first time ``finding``'s subject is worth one; None otherwise."""
        if not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
        if not discovers(finding) or finding.subject in self._discovered:
            return None
        self._discovered.add(finding.subject)
        return self._card(CardKind.DISCOVERY, _plain(finding, notebook))
