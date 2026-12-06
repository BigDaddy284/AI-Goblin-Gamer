"""What gets the player out of danger, and how often (DESIGN.md §3.2 "Measuring"; T-614a).

Danger is found the same way in any game: the lab replays its own inputs from its clean
start, and each time the hit value (health, or lives if no health is named) went down, the
moment a few frames before is a moment of danger. From each, the lab plays each action
(nothing, and each button held) twice through a lab test and counts the moments the value did
not go down: the action got out of the hit. Moments that play differently twice are left
out. A moment where the action made the game stand still (a pause, say: far fewer bytes
changing than with nothing held, T-729) is not counted as getting out, and the finding says
so. Nothing is written to memory, and the game is put back where it was.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Capability, InvalidValueError
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.measuring import (
    ActionResult,
    LabTest,
    MomentResult,
    Watched,
    run_lab_test,
    watch_role,
)
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.roles import Role
from ai_goblin_gamer.understanding.stopping import stop_buttons

ESCAPES = "escapes: "
ESCAPE = "escape"  # the check named in each piece of evidence
NOTHING = "nothing"
LEAD = 15  # frames before a hit that a moment of danger is saved
AFTER = 10  # frames after the hit would have come that the value is still followed
MOST = 6  # moments of danger at most


def hold(button: Button) -> str:
    """An action's name: "hold Jump"."""
    return f"hold {button.name}"


def _whole(value: object, what: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{what} must be a whole number of at least {least}")
    return value


def _plays(plays: object) -> list[list[frozenset[Button]]]:
    if isinstance(plays, str | bytes) or not isinstance(plays, Sequence) or not plays:
        raise InvalidValueError("give at least one play, each a list of button sets")
    out = []
    for play in plays:
        if isinstance(play, str | bytes) or not isinstance(play, Sequence) or not play:
            raise InvalidValueError("each play is a non-empty list of button sets, one a frame")
        steps = []
        for held in play:
            if isinstance(held, Button | str) or not isinstance(held, Iterable):
                raise InvalidValueError("each frame of a play holds a set of buttons")
            buttons = frozenset(held)
            if not all(isinstance(b, Button) for b in buttons):
                raise InvalidValueError("a play holds only Buttons")
            steps.append(buttons)
        out.append(steps)
    return out


def _read(adapter: EmulatorAdapter, watched: Watched) -> int:
    raw = adapter.read_memory(watched.region, watched.address, watched.size)
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


def _series(
    adapter: EmulatorAdapter, watched: Watched, play: Sequence[frozenset[Button]]
) -> list[int]:
    """The value before each frame of the play and after the last, from wherever it is now."""
    values = [_read(adapter, watched)]
    for held in play:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        values.append(_read(adapter, watched))
    adapter.set_buttons([])
    return values


def _wanted(series: Sequence[int], lead: int) -> list[int]:
    """Where to save a moment: ``lead`` frames before each hit, after the start and after the
    hit before it, so no two moments' frames overlap."""
    wanted: list[int] = []
    last_hit = 0
    for i in range(1, len(series)):
        if series[i] < series[i - 1]:
            at = i - lead
            if at >= max(1, last_hit):
                wanted.append(at)
            last_hit = i
    return wanted


def danger_moments(
    adapter: EmulatorAdapter,
    watched: Watched,
    start: StateHandle,
    plays: Sequence[Iterable[Iterable[Button]]],
    *,
    lead: int = LEAD,
    most: int = MOST,
) -> tuple[StateHandle, ...]:
    """Save states ``lead`` frames before each hit in the lab's own plays from ``start``.

    A hit is the watched value going down. Each play is replayed twice; a moment whose replay
    doesn't match the first is left out. The game is put back where it was.
    """
    if not isinstance(watched, Watched):
        raise InvalidValueError(f"expected a Watched value, got {watched!r}")
    if not isinstance(start, StateHandle):
        raise InvalidValueError(f"the start must be a save state, got {start!r}")
    steps = _plays(plays)
    _whole(lead, "lead", 1)
    _whole(most, "most", 1)
    caps = adapter.capabilities
    for needed in (Capability.SAVE_STATES, Capability.INPUT, Capability.FRAME_ADVANCE):
        caps.require(needed)
    caps.require(Capability.READ_MEMORY)
    here = adapter.save_state()
    moments: list[StateHandle] = []
    try:
        for play in steps:
            adapter.load_state(start)
            first = _series(adapter, watched, play)
            wanted = _wanted(first, lead)[: most - len(moments)]
            if not wanted:
                continue
            adapter.load_state(start)
            again = [_read(adapter, watched)]
            for i, held in enumerate(play[: wanted[-1]], start=1):
                adapter.set_buttons(held)
                adapter.advance_frames(1)
                again.append(_read(adapter, watched))
                if i in wanted and again == first[: i + 1]:  # played the same way again
                    moments.append(adapter.save_state())
            adapter.set_buttons([])
    finally:
        adapter.load_state(here)
    return tuple(moments)


@dataclass(frozen=True, slots=True)
class Escapes:
    """What the lab measured about getting out of a hit (or why it measured nothing)."""

    watched: Watched | None
    lead: int
    frames: int  # each action's frames from a moment
    moments: int  # moments of danger found
    test: LabTest | None
    findings: tuple[Finding, ...]
    reason: str = ""  # why nothing was measured

    def lines(self) -> tuple[str, ...]:
        """Short lines for the demonstration's step and a console panel."""
        if self.test is None:
            return (f"what gets out of a hit: not measured ({self.reason})",)
        counts = []
        for result in self.test.results:
            n = len(result.moments)
            counts.append(
                f"{result.action} {escaped(result)} of {n}" if n else f"{result.action} unsteady"
            )
        return (
            f"what gets out of a hit, from {self.moments} moment(s) {self.lead} frames before "
            f"one: {', '.join(counts)}",
        )


def escaped(result: ActionResult) -> int:
    """How many of an action's measured moments the value didn't go down, the game not
    standing still (a moment where it stood still is not counted, T-729)."""
    if not isinstance(result, ActionResult):
        raise InvalidValueError(f"expected an ActionResult, got {result!r}")
    return sum(not m.went_down and not m.stood_still for m in result.moments)


def _stood_still(m: MomentResult) -> str:
    return (
        f"; the game stood still ({m.changing} bytes changing against {m.changing_idle} with "
        "nothing held): not counted as getting out"
    )


def _finding(result: ActionResult, role: Role, watched: Watched, lead: int) -> Finding:
    n, got = len(result.moments), escaped(result)
    still = sum(m.stood_still for m in result.moments)
    claim = (
        f"from {n} moment{'s' * (n != 1)} {lead} frames before a hit, {result.action} got out "
        f"of it {got} of {n} times ({round(100 * got / n)}%), out meaning {role.value} didn't "
        f"go down within {result.frames} frames"
    )
    if still:
        claim += f" ({still} moment{'s' * (still != 1)} where the game stood still not counted)"
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            f"from save state {m.state}, {result.action} played twice the same way: "
            f"{watched.subject} went from {m.before} to {m.after}"
            + ("" if m.went_down else " and never went down")
            + (_stood_still(m) if m.stood_still else ""),
            trials=2,
            state=m.state,
            with_cheats=m.with_cheats,
            details={
                "check": ESCAPE,
                "action": result.action,
                "value_subject": watched.subject,
                "region": watched.region,
                "address": watched.address,
                "size": watched.size,
                "order": watched.order,
                "lead": lead,
                "frames": result.frames,
                "before": m.before,
                "after": m.after,
                "escaped": not m.went_down and not m.stood_still,
                **(
                    {
                        "stood_still": True,
                        "changing": m.changing,
                        "changing_idle": m.changing_idle,
                    }
                    if m.stood_still
                    else {}
                ),
            },
        )
        for m in result.moments
    )
    level = Confidence.CONFIRMED if n >= 2 else Confidence.HIGH
    return Finding(f"{ESCAPES}{result.action}", claim, level, evidence)


def hit_value(notebook: Notebook) -> tuple[Role, Watched] | None:
    """The value a hit takes down: health if the lab has named it, else lives."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    for role in (Role.HEALTH, Role.LIVES):
        watched = watch_role(notebook, role)
        if watched is not None:
            return role, watched
    return None


def measure_escapes(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    start: StateHandle,
    plays: Sequence[Iterable[Iterable[Button]]],
    *,
    lead: int = LEAD,
    after: int = AFTER,
    most: int = MOST,
) -> Escapes:
    """Measure which actions get out of a hit, from moments of danger in the lab's own plays.

    Records a "measured: ..." finding per action (through the lab test) and an "escapes: ..."
    finding per action measured at one steady moment or more. Never writes memory.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    _plays(plays)
    _whole(lead, "lead", 1)
    _whole(after, "after", 0)
    _whole(most, "most", 1)
    frames = lead + after
    hit = hit_value(notebook)
    if hit is None:
        return Escapes(None, lead, frames, 0, None, (), "no value is named as health or lives")
    role, watched = hit
    moments = danger_moments(adapter, watched, start, plays, lead=lead, most=most)
    if not moments:
        return Escapes(watched, lead, frames, 0, None, (), "no hit in the lab's own plays")
    actions = {NOTHING: [frozenset[Button]()] * frames}
    stopping = stop_buttons(notebook)  # never tried: holding one stops the game (T-731)
    for button in adapter.capabilities.buttons:
        if button.name not in stopping:
            actions[hold(button)] = [frozenset({button})] * frames
    test = run_lab_test(
        adapter,
        notebook,
        watched,
        moments,
        actions,
        question=f"what gets out of a hit {lead} frames before it comes",
        still=True,
    )
    findings = tuple(
        notebook.record(_finding(result, role, watched, lead))
        for result in test.results
        if result.moments
    )
    return Escapes(watched, lead, frames, len(moments), test, findings)
