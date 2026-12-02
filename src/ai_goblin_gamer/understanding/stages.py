"""Stages that end on their own, and buttons that skip a stage (DESIGN.md §3.5; A-018).

A stage is one value of the lab's progress value (its level-end finding). The lab plays some
inputs from a clean start and keeps a save state where each stage begins. From each, it
leaves the buttons alone: a stage whose progress value rises by itself, the same way twice,
ends on its own (a bonus stage can be idled through). Then it taps each button once and
leaves the game alone again: a button after which the stage ends where doing nothing didn't,
in that time, skips it. It only presses buttons, lets every state go and puts the game back.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.finish import END_OF_LEVEL
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.places import first_details, usable

STAGE = "stage: "
STAGES = "stages"
DEFAULT_WAIT = 1800  # frames left alone at a stage's start (30 seconds at 60 a second)
DEFAULT_SHORT = 120  # frames left alone after tapping a button


@dataclass(frozen=True, slots=True)
class _Stage:
    value: int
    state: StateHandle
    frame: int


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{name} must be a whole number of at least 1")
    return value


def _read(adapter: EmulatorAdapter, place: Mapping[str, Any]) -> int:
    size = int(place.get("size", 1))
    data = adapter.read_memory(str(place["region"]), int(place["address"]), size)
    return int.from_bytes(data, "big" if place.get("order") == "big" else "little")


def _rises_after(
    adapter: EmulatorAdapter, place: Mapping[str, Any], start: int, frames: int
) -> int | None:
    """Frames of nothing pressed until the progress value rises above ``start``, if it does."""
    adapter.set_buttons([])
    for k in range(1, frames + 1):
        adapter.advance_frames(1)
        if _read(adapter, place) > start:
            return k
    return None


def _not_found(why: str, trials: int = 1, values: tuple[int, ...] = ()) -> Finding:
    looked = Evidence(
        EvidenceKind.EXPERIMENT,
        why,
        trials=max(1, trials),
        supports=False,
        details={"kind": "stages", "values": values},  # the stages looked at, if any
    )
    return Finding(
        STAGES,
        "not found: no stage ends on its own and no button skips one",
        Confidence.UNKNOWN,
        (looked,),
    )


def find_stages(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    inputs: Iterable[Iterable[Button]],
    *,
    start: StateHandle | None = None,
    wait: int = DEFAULT_WAIT,
    short: int = DEFAULT_SHORT,
) -> tuple[Finding, ...]:
    """One finding per stage that ends on its own or can be skipped, then a summary."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    steps = [frozenset(step) for step in inputs]
    if not all(isinstance(b, Button) for step in steps for b in step):
        raise InvalidValueError("inputs must be the buttons held on each frame")
    if start is not None and not isinstance(start, StateHandle):
        raise InvalidValueError("start must be a save state, or None for power-on")
    _whole(wait, "wait")
    _whole(short, "short")
    if short >= wait:
        raise InvalidValueError("short must be less than wait")
    caps = adapter.capabilities
    for needed in (Capability.SAVE_STATES, Capability.INPUT, Capability.READ_MEMORY):
        caps.require(needed)
    if start is None:
        caps.require(Capability.POWER_ON)
    level = notebook.get(END_OF_LEVEL)
    place = first_details(level) if level is not None and usable(level) else None
    if place is None or "region" not in place:
        return (_not_found("the lab doesn't know its progress value yet, so stages can't be told"),)
    writes = len(adapter.write_log)
    back = adapter.save_state()
    stages: list[_Stage] = []
    try:
        stages = _stage_starts(adapter, place, steps, start)
        found = _try_stages(adapter, place, stages, wait, short)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
            adapter.load_state(back)
        for state in (*(s.state for s in stages), back):
            with contextlib.suppress(GoblinError):
                adapter.release_state(state)
    if len(adapter.write_log) != writes:
        raise InvalidValueError("memory was written while looking at stages")
    subject = str(place.get("value_subject", "progress"))
    if not found:
        return (
            _not_found(
                f"from the start of {len(stages)} stage(s) of {subject}, nothing pressed for "
                f"{wait} frames ended none, and no button tapped once ended one in {short}",
                2 * len(stages),
                tuple(s.value for s in stages),
            ),
        )
    looked = Evidence(
        EvidenceKind.EXPERIMENT,
        f"looked at {len(stages)} stage(s) of {subject} from their starts",
        trials=2 * len(stages),
        details={"kind": "stages", "values": tuple(s.value for s in stages)},
    )
    summary = Finding(
        STAGES,
        f"{len(found)} stage(s) end on their own or can be skipped, of {len(stages)} looked at",
        Confidence.HIGH,
        (looked, *(e for f in found for e in f.evidence[:1])),
    )
    return (*found, summary)


def _stage_starts(
    adapter: EmulatorAdapter,
    place: Mapping[str, Any],
    steps: Sequence[frozenset[Button]],
    start: StateHandle | None,
) -> list[_Stage]:
    if start is None:
        adapter.power_on()
    else:
        if not adapter.state_history(start).clean_start:
            raise InvalidValueError("start isn't a clean start (written to on the way)")
        adapter.load_state(start)
    stages = [_Stage(_read(adapter, place), adapter.save_state(), adapter.current_frame().number)]
    seen = {stages[0].value}
    for held in steps:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        value = _read(adapter, place)
        if value > stages[-1].value and value not in seen:
            seen.add(value)
            adapter.set_buttons([])
            stages.append(_Stage(value, adapter.save_state(), adapter.current_frame().number))
    adapter.set_buttons([])
    return stages


def _try_stages(
    adapter: EmulatorAdapter,
    place: Mapping[str, Any],
    stages: Sequence[_Stage],
    wait: int,
    short: int,
) -> list[Finding]:
    found = []
    for stage in stages:
        adapter.load_state(stage.state)
        first = _rises_after(adapter, place, stage.value, wait)
        adapter.load_state(stage.state)
        again = _rises_after(adapter, place, stage.value, wait)
        alone = first if first == again else None
        skips = []
        for button in adapter.capabilities.buttons:
            adapter.load_state(stage.state)
            adapter.set_buttons([button])
            adapter.advance_frames(1)
            if _read(adapter, place) > stage.value:
                tapped: int | None = 1
            else:
                later = _rises_after(adapter, place, stage.value, short)
                tapped = None if later is None else later + 1  # the tap's own frame counts
            if tapped is not None and (alone is None or tapped < min(alone, short)):
                skips.append(button.name)
        if alone is not None or skips:
            found.append(_finding(place, stage, alone, skips, wait, short))
    return found


def _finding(
    place: Mapping[str, Any],
    stage: _Stage,
    alone: int | None,
    skips: Sequence[str],
    wait: int,
    short: int,
) -> Finding:
    subject = str(place.get("value_subject", "progress"))
    parts = []
    if alone is not None:
        parts.append(f"ends on its own after {alone} frames with nothing pressed")
    if skips:
        parts.append(f"{' or '.join(skips)}, tapped once, skips it")
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"from the start of this stage (frame {stage.frame}), nothing pressed for up to {wait} "
        f"frames, twice; then each button tapped once and nothing for up to {short}",
        trials=2,
        details={
            "kind": "stage",
            "region": place["region"],
            "address": place["address"],
            "size": place.get("size", 1),
            "order": place.get("order"),
            "value": stage.value,
            "ends_after": alone,
            "skips": tuple(skips),
        },
    )
    return Finding(
        f"{STAGE}{subject} at {stage.value}",
        f"the stage at {subject} {stage.value} " + "; ".join(parts),
        Confidence.HIGH if alone is not None else Confidence.MEDIUM,
        (evidence,),
    )
