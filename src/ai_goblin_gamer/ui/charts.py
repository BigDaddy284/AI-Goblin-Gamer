"""Show mode's charts of measurements (DESIGN.md §6.1; T-614b). No Qt here.

Each chart is built only from the notebook's own measurements and their evidence: how often
each action got out of a hit ("escapes: ..."), and how much of the hit value (health, else
lives) each action lost on average ("measured: ... on <the hit value>").
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding import ESCAPES, MEASURED, Finding, Notebook, hit_value
from ai_goblin_gamer.understanding.escapes import ESCAPE
from ai_goblin_gamer.understanding.measuring import MEASURE

ESCAPE_TITLE = "How often each move gets out of a hit"
NOTHING_MEASURED = "Nothing measured yet"


def _number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


@dataclass(frozen=True, slots=True)
class Bar:
    label: str
    value: float
    text: str  # the words beside the bar: "3 of 4 (75%)"

    def __post_init__(self) -> None:
        for words, what in ((self.label, "label"), (self.text, "text")):
            if not isinstance(words, str) or not words.strip():
                raise InvalidValueError(f"a bar's {what} must be non-empty text")
        if not _number(self.value) or self.value < 0:
            raise InvalidValueError(f"a bar's value is a number of at least 0, got {self.value!r}")


@dataclass(frozen=True, slots=True)
class Chart:
    title: str
    bars: tuple[Bar, ...]
    top: float  # the value a full-length bar stands for

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise InvalidValueError("a chart needs a title")
        if not isinstance(self.bars, tuple) or not self.bars:
            raise InvalidValueError("a chart needs at least one bar")
        if not all(isinstance(b, Bar) for b in self.bars):
            raise InvalidValueError("a chart's bars must be Bars")
        if not _number(self.top) or self.top <= 0:
            raise InvalidValueError(f"a chart's top is a number above 0, got {self.top!r}")
        if any(b.value > self.top for b in self.bars):
            raise InvalidValueError("no bar may go past the chart's top")

    def share(self, bar: Bar) -> float:
        """How much of the chart's width the bar fills, from 0 to 1."""
        if bar not in self.bars:
            raise InvalidValueError("that bar is not on this chart")
        return bar.value / self.top


def _book(notebook: object) -> Notebook:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return notebook


def _action(finding: Finding, check: str) -> str | None:
    """The action a measurement's evidence names, if all of it is that kind of measurement."""
    actions = {e.details.get("action") for e in finding.evidence if e.supports}
    checks = {e.details.get("check") for e in finding.evidence if e.supports}
    if checks != {check} or len(actions) != 1:
        return None
    action = actions.pop()
    return action if isinstance(action, str) and action.strip() else None


def escape_chart(notebook: Notebook) -> Chart | None:
    """A bar per action the lab measured from moments of danger: how often it got out."""
    bars = []
    for finding in _book(notebook):
        if not finding.subject.startswith(ESCAPES):
            continue
        action = _action(finding, ESCAPE)
        tries = [e.details.get("escaped") for e in finding.evidence if e.supports]
        if action is None or not all(isinstance(t, bool) for t in tries):
            continue
        got, n = sum(bool(t) for t in tries), len(tries)
        share = 100 * got / n
        bars.append(Bar(action, share, f"{got} of {n} ({round(share)}%)"))
    return Chart(ESCAPE_TITLE, tuple(bars), 100) if bars else None


def damage_chart(notebook: Notebook) -> Chart | None:
    """A bar per action measured on the hit value: how much of it the action lost on average."""
    hit = hit_value(_book(notebook))
    if hit is None:
        return None
    role, watched = hit
    bars = []
    for finding in notebook:
        if not finding.subject.startswith(MEASURED):
            continue
        action = _action(finding, MEASURE)
        support = [e for e in finding.evidence if e.supports]
        if action is None or any(
            e.details.get("value_subject") != watched.subject for e in support
        ):
            continue
        ends = [(e.details.get("before"), e.details.get("after")) for e in support]
        if not all(_number(b) and _number(a) for b, a in ends):
            continue
        average = sum(b - a for b, a in ends) / len(ends)  # type: ignore[operator]
        words = "lost" if average >= 0 else "gained"
        text = f"{round(abs(average), 2):g} {words}"
        bars.append(Bar(action, max(average, 0), text))
    if not bars:
        return None
    top = max(b.value for b in bars) or 1
    return Chart(f"{role.value.capitalize()} each move loses on average", tuple(bars), top)


def charts(notebook: Notebook) -> tuple[Chart, ...]:
    """The charts that have something to show."""
    made = (escape_chart(notebook), damage_chart(notebook))
    return tuple(c for c in made if c is not None)
