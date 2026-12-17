"""What the Challenges form can offer, in plain words (DESIGN.md §3.5, §6). No Qt here.

Everything comes from the challenge model's own offers and needs: only what the lab can
check now can be chosen, and the rest says why not. No cheats is always part of a challenge.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_goblin_gamer.challenges import (
    BUTTON,
    Challenge,
    Finish,
    Rule,
    RuleKind,
    needs,
    offer_finishes,
    offer_hit_kinds,
    offer_measures,
    offer_rules,
    offer_settings,
)
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Notebook
from ai_goblin_gamer.understanding.positions import CONTROL

# What each rule means, in plain words, for the form.
RULE_TEXT = {
    RuleKind.NO_DAMAGE: "No damage: health never goes down",
    RuleKind.NO_LIVES_LOST: "No lives lost",
    RuleKind.NO_CONTINUES: "No continues used",
    RuleKind.NO_CHEATS: "No cheats (always part of every challenge)",
    RuleKind.NO_REWINDS: "No rewinds: the run is never taken back",
    RuleKind.TIME_LIMIT: "Time limit: finish within a number of frames",
    RuleKind.FRESH_NOTEBOOK: "First time seeing the game: the lab starts with an empty notebook",
    RuleKind.NO_THINKING_AHEAD: "No thinking ahead: no save states tried during the run",
    RuleKind.SETTING: "Game setup: a setting at a chosen value, all the way",
    RuleKind.ONLY_HITS: "Only certain hits: health may go down only at chosen moments",
    RuleKind.WAY: "Do it a particular way: a value measured and reported as a score",
    RuleKind.FOR_REAL: "Bonus stages played for real: no idling or skipping through them",
}
FINISH_TEXT = {
    Finish.LEVEL: "Finish a level",
    Finish.GAME: "Finish the game",
    Finish.FAR: "Get as far as you can",
}

# Reasons when a rule with its own choices has nothing to choose from.
_NOTHING_TO_CHOOSE = {
    RuleKind.SETTING: "the lab hasn't found a setting it can vouch for yet",
    RuleKind.ONLY_HITS: (
        "the lab needs confirmed health and a value that tells the hits apart, found by itself"
    ),
    RuleKind.WAY: "the lab hasn't found a value it can measure yet",
}
DEFAULT_FRAMES = {RuleKind.TIME_LIMIT: 3600, RuleKind.FOR_REAL: 60}


@dataclass(frozen=True, slots=True)
class Option:
    """One choice on the form: whether the lab can check it now, and if not, why."""

    label: str
    offered: bool
    reason: str


@dataclass(frozen=True, slots=True)
class Pick:
    """A value to pick (a finding's subject), its plain name and the values seen."""

    subject: str
    name: str
    values: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Part:
    """One part of a set challenge, in plain words, and whether the lab can judge it."""

    text: str
    met: bool
    reason: str


def _book(notebook: object) -> Notebook:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return notebook


class ChallengeOptions:
    """The finishes, rules and choices the form offers for this notebook."""

    def __init__(self, notebook: Notebook) -> None:
        self.notebook = _book(notebook)
        self.wording = Wording(self.notebook)

    def finishes(self) -> dict[Finish, Option]:
        offered = offer_finishes(self.notebook)
        options: dict[Finish, Option] = {}
        for finish in Finish:
            need = needs(Challenge("x", finish), self.notebook)[0]
            reason = "" if finish in offered else self.wording.plain(need.reason)
            options[finish] = Option(FINISH_TEXT[finish], finish in offered, reason)
        return options

    def rules(self) -> dict[RuleKind, Option]:
        """Every rule kind but no cheats (always on), in the model's order."""
        offered = set(offer_rules(self.notebook))
        options: dict[RuleKind, Option] = {}
        for kind in RuleKind:
            if kind is RuleKind.NO_CHEATS:
                continue
            reason = "" if kind in offered else self._why_not(kind)
            options[kind] = Option(RULE_TEXT[kind], kind in offered, reason)
        return options

    def _why_not(self, kind: RuleKind) -> str:
        if kind in _NOTHING_TO_CHOOSE:
            return _NOTHING_TO_CHOOSE[kind]
        rule = Rule(kind, DEFAULT_FRAMES.get(kind))
        need = needs(Challenge("x", Finish.LEVEL, (rule,)), self.notebook)[1]
        return self.wording.plain(need.reason)

    def settings(self) -> tuple[Pick, ...]:
        return tuple(
            Pick(subject, self.wording.name(subject.split(": ", 1)[1]), values)
            for subject, values in offer_settings(self.notebook)
        )

    def hit_kinds(self) -> tuple[Pick, ...]:
        return tuple(
            Pick(subject, self.wording.name(subject.split(": ", 1)[1]), values)
            for subject, values in offer_hit_kinds(self.notebook)
        )

    def measures(self) -> tuple[Pick, ...]:
        """The values a particular way can measure, or count each time they go up."""
        return tuple(Pick(s, self.wording.name(s)) for s in offer_measures(self.notebook))

    def buttons(self) -> tuple[Pick, ...]:
        """Button moments, from the buttons the lab tested."""
        names = sorted(
            {
                f.subject.removeprefix(CONTROL).split(" ")[0]
                for f in self.notebook
                if f.subject.startswith(CONTROL)
            }
        )
        return tuple(Pick(f"{BUTTON}{name}", f"{name} is pressed") for name in names)

    def describe(self, challenge: Challenge) -> tuple[Part, ...]:
        """The challenge part by part (finish first), each with what the lab needs for it."""
        if not isinstance(challenge, Challenge):
            raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
        found = needs(challenge, self.notebook)
        texts = [FINISH_TEXT[challenge.finish]]
        texts += [self.wording.plain(rule.describe()) for rule in challenge.rules]
        return tuple(
            Part(text, need.met, self.wording.plain(need.reason))
            for text, need in zip(texts, found, strict=True)
        )
