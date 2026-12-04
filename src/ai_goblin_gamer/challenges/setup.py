"""A clean start at the chosen settings (DESIGN.md §3.2 and §3.5, T-508a3).

A challenge with a game setup rule is played from the play moment with each setting at its
chosen value. The lab gets there itself: from power-on it takes the way into play it found
(T-512a), making on the opening screens the choices that its own experiments showed give
each value (T-508a1), exactly as it tried them. It checks the settings are right before
saving that moment as the run's start. Only buttons are pressed on the way, so the start has
a clean history and a counted run from it is proven like any other.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges.model import (
    Challenge,
    Rule,
    RuleKind,
    needs,
    setting_place,
)
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding import (
    PLAY_START,
    Notebook,
    PlayStart,
    tap_steps,
)

DEFAULT_GAP = 10  # as find_settings, for a setting found before the gap was kept


@dataclass(frozen=True, slots=True)
class SetUp:
    """The clean start at the chosen settings, or why the lab couldn't reach it."""

    start: StateHandle | None
    reason: str

    @property
    def done(self) -> bool:
        return self.start is not None


@dataclass(frozen=True, slots=True)
class _Pick:
    rule: Rule
    place: Mapping[str, Any]
    screen: int | None  # None: the chosen value is the one with no choice made
    steps: tuple[tuple[Button, ...], ...]
    how: str


def _pick(rule: Rule, notebook: Notebook) -> _Pick | str:
    finding = notebook.get(rule.setting or "")
    place = setting_place(finding) if finding is not None else None
    if finding is None or place is None:
        return f"{rule.describe()}: the lab doesn't know where that setting is"
    tries = [
        e.details
        for e in finding.evidence
        if e.supports and e.details.get("kind") == "setting" and e.details["value"] == rule.value
    ]
    if int(place.get("plain", -1)) == rule.value:
        return _Pick(rule, place, None, (), f"{rule.place} at {rule.value}: no choice needed")
    if not tries:
        return f"{rule.describe()}: the lab never saw which choice gives {rule.value}"
    best = min(tries, key=lambda d: (int(d["taps"]), int(d["screen"]), str(d["button"])))
    taps, gap = int(best["taps"]), int(best.get("gap", DEFAULT_GAP))
    length = int(best.get("length", taps * gap))
    steps = tap_steps(Button(str(best["button"])), taps, gap, length)
    times = "once" if taps == 1 else f"{taps} times"
    how = (
        f"{rule.place} at {rule.value}: {best['button']} tapped {times} on opening screen "
        f"{int(best['screen']) + 1}"
    )
    return _Pick(rule, place, int(best["screen"]), tuple(tuple(s) for s in steps), how)


def _read(adapter: EmulatorAdapter, place: Mapping[str, Any]) -> int:
    size = int(place.get("size", 1))
    data = adapter.read_memory(str(place["region"]), int(place["address"]), size)
    return int.from_bytes(data, "big" if place.get("order") == "big" else "little")


def _path(way: PlayStart, picks: Sequence[_Pick]) -> list[tuple[Button, ...]]:
    path = way.press_steps()
    steps: list[tuple[Button, ...]] = []
    for screen, press in enumerate(path):
        for pick in picks:
            if pick.screen == screen:
                steps.extend(pick.steps)
        steps.extend(press)
    return steps


def _plan(
    notebook: Notebook, challenge: Challenge, rules: Sequence[Rule]
) -> tuple[PlayStart, list[_Pick]] | str:
    """The way in and the choice for each setting, or why there is none."""
    parts = {r.describe() for r in rules}
    unmet = [
        f"{n.part}: {n.reason}" for n in needs(challenge, notebook) if n.part in parts and not n.met
    ]
    if unmet:
        return "; ".join(unmet)
    finding = notebook.get(PLAY_START)
    way = PlayStart.from_finding(finding) if finding is not None else None
    if way is None or not way.found:
        return "the lab hasn't found its way into play yet"
    picks: list[_Pick] = []
    for rule in rules:
        pick = _pick(rule, notebook)
        if isinstance(pick, str):
            return pick
        if pick.screen is not None and pick.screen >= len(way.presses):
            return f"{rule.describe()}: its choice is on a screen the way in skips"
        picks.append(pick)
    return way, picks


def _reach(adapter: EmulatorAdapter, way: PlayStart, picks: Sequence[_Pick]) -> SetUp:
    writes = len(adapter.write_log)
    adapter.power_on()
    if adapter.current_frame() != way.start:
        return SetUp(
            None,
            f"the way into play was found from frame {way.start.number}, not from power-on, so "
            "it can't be followed from power-on",
        )
    for held in _path(way, picks):
        adapter.set_buttons(held)
        adapter.advance_frames(1)
    adapter.set_buttons([])
    wrong = [
        f"{p.rule.place} was {value}, not {p.rule.value}"
        for p in picks
        if (value := _read(adapter, p.place)) != p.rule.value
    ]
    if wrong:
        return SetUp(None, "after the opening choices, " + "; ".join(wrong))
    if len(adapter.write_log) != writes:
        raise InvalidValueError("memory was written on the way to the start")
    start = adapter.save_state()
    if not adapter.state_history(start).clean_start:
        with contextlib.suppress(GoblinError):
            adapter.release_state(start)
        return SetUp(None, "the start reached isn't clean (something was written on the way)")
    made = "; ".join(p.how for p in picks)
    return SetUp(
        start,
        f"from power-on, the way into play with these choices: {made}; checked at frame "
        f"{adapter.current_frame().number}",
    )


def set_up(adapter: EmulatorAdapter, notebook: Notebook, challenge: Challenge) -> SetUp:
    """Reach the play moment at the challenge's chosen settings; keep it as a clean start."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    rules = [r for r in challenge.rules if r.kind is RuleKind.SETTING]
    if not rules:
        raise InvalidValueError("this challenge sets nothing up: it starts from power-on")
    caps = adapter.capabilities
    for needed in (Capability.POWER_ON, Capability.SAVE_STATES, Capability.INPUT):
        caps.require(needed)
    plan = _plan(notebook, challenge, rules)
    if isinstance(plan, str):
        return SetUp(None, plan)
    watched = {r.name for r in caps.regions}
    for pick in plan[1]:  # a setting in memory left out (T-704) can't be checked: not read
        region = pick.place.get("region")
        if region not in watched:
            return SetUp(
                None,
                f"{pick.rule.describe()}: its memory ({region}) isn't among the memory the lab "
                "watches",
            )
    return _reach(adapter, *plan)
