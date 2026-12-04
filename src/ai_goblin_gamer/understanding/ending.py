"""The end-of-game signal (DESIGN.md §3.2, §4, §11; decision A-013).

The lab learns the end of the game only by getting there. The best sign it can see, without
knowing what anything means, is that at the furthest progress it has ever seen, the game
stops answering its buttons for a long stretch. That is checked by experiment from a save
state: no buttons twice (the game must repeat itself), then the lab's own inputs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment, same_outcome
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.finish import END_OF_GAME, END_OF_LEVEL
from ai_goblin_gamer.understanding.mapping import lab_inputs
from ai_goblin_gamer.understanding.notebook import Notebook

DEFAULT_FRAMES = 900  # 15 seconds at 60 frames a second
DEFAULT_VARIANTS = 2
BLOCK = 10
CHECK = "ignores every button"


class EndingOutcome(Enum):
    ENDING = "ending"
    NOT_ENDING = "not the ending"
    CANT_TELL = "can't tell"


@dataclass(frozen=True, slots=True)
class EndingLook:
    outcome: EndingOutcome
    reason: str
    finding: Finding | None = None  # the end-of-game finding as recorded, for an ending


def _progress_place(notebook: Notebook) -> tuple[Mapping[str, Any], int] | None:
    """Where the progress value is, and the highest value it has been seen to reach."""
    level = notebook.get(END_OF_LEVEL)
    if level is None or level.confidence <= Confidence.GUESS:
        return None
    supporting = [e.details for e in level.evidence if e.supports]
    if not supporting:
        return None
    place = supporting[0]
    afters = [d.get("after") for d in supporting]
    if (
        not isinstance(place.get("region"), str)
        or not isinstance(place.get("address"), int)
        or not isinstance(place.get("size"), int)
        or not all(isinstance(a, int) for a in afters)
    ):
        return None
    return place, max(a for a in afters if isinstance(a, int))


def _read(adapter: EmulatorAdapter, place: Mapping[str, Any]) -> int:
    data = adapter.read_memory(str(place["region"]), int(place["address"]), int(place["size"]))
    return int.from_bytes(data, "big" if place.get("order") == "big" else "little")


def _check_settings(frames: int, variants: int, seed: int) -> None:
    for value, name, least in ((frames, "frames", 1), (variants, "variants", 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise InvalidValueError(f"{name} must be a whole number of at least {least}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidValueError(f"seed must be a whole number, got {seed!r}")


def look_for_ending(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    *,
    frames: int = DEFAULT_FRAMES,
    variants: int = DEFAULT_VARIANTS,
    seed: int = 0,
) -> EndingLook:
    """Check whether the game, from the current moment, has reached its ending.

    The game is put back afterwards. Only an ending is recorded in the notebook.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    _check_settings(frames, variants, seed)
    caps = adapter.capabilities
    for needed in (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.READ_MEMORY):
        caps.require(needed)
    caps.require(Capability.SAVE_STATES)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    known = _progress_place(notebook)
    if known is None:
        return EndingLook(
            EndingOutcome.CANT_TELL,
            "the lab hasn't seen a level end yet, so it can't tell how far the game has got",
        )
    place, highest = known
    subject = str(place.get("value_subject", f"{place['region']} 0x{place['address']:04X}"))
    if place["region"] not in {r.name for r in caps.regions}:  # left out (T-704): not read
        return EndingLook(
            EndingOutcome.CANT_TELL,
            f"{subject}'s memory ({place['region']}) isn't among the memory the lab watches, "
            "so it can't tell how far the game has got",
        )
    now = _read(adapter, place)
    if now < highest:
        return EndingLook(
            EndingOutcome.NOT_ENDING,
            f"{subject} is at {now}, below the {highest} it has reached before, "
            "so this isn't the furthest point of the game",
        )
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    dirty = not adapter.history.clean
    writes = len(adapter.write_log)
    experiment = Experiment(adapter, regions, keep=False)
    try:
        idle = [experiment.run([[]] * frames, "no buttons") for _ in range(2)]
        played = [
            experiment.run(lab_inputs(caps.buttons, frames, BLOCK, seed + k), f"inputs {k + 1}")
            for k in range(variants)
        ]
    except BaseException:
        with contextlib.suppress(GoblinError):
            experiment.close()
        raise
    experiment.close()
    with_cheats = dirty or len(adapter.write_log) != writes
    if not same_outcome(idle[0], idle[1]):
        return EndingLook(
            EndingOutcome.CANT_TELL,
            "two plays with no buttons from the same moment differed, so the game's answer "
            "to buttons can't be told apart",
        )
    if not all(same_outcome(idle[0], p) for p in played):
        return EndingLook(EndingOutcome.NOT_ENDING, "the game still answers the lab's buttons here")
    start = experiment.start
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"with {subject} at {now}, the furthest it has been seen, the game ignored every "
        f"button for {frames} frames: no buttons twice and {variants} different sets of the "
        "lab's own inputs all played out the same",
        frames=(idle[0].recording.records[0].frame,),
        trials=2 + variants,
        state=start.id,
        with_cheats=with_cheats,
        details={
            "check": CHECK,
            "value_subject": subject,
            "value": now,
            "frames": frames,
            "variants": variants,
        },
    )
    return EndingLook(
        EndingOutcome.ENDING,
        f"the game ignored every button for {frames} frames at the furthest progress seen",
        notebook.record(_ending_finding(notebook.get(END_OF_GAME), evidence, subject, now)),
    )


def _ending_finding(held: Finding | None, evidence: Evidence, subject: str, value: int) -> Finding:
    earlier = (
        tuple(e for e in held.evidence if e.supports and e.details.get("check") == CHECK)
        if held is not None and held.confidence > Confidence.UNKNOWN
        else ()
    )
    trail = (*earlier, evidence)
    moments = {e.frames for e in trail}  # the same frame looked at again is one moment
    times = len(moments)
    return Finding(
        END_OF_GAME,
        f"the game ends once {subject} reaches {value}: the game then ignores every button "
        f"(seen at {times} moment{'s' * (times != 1)})",
        Confidence.HIGH if times >= 2 else Confidence.MEDIUM,
        trail,
    )
