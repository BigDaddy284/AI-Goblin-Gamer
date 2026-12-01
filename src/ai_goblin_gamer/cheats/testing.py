"""Cheat testing: the same moment with and without the cheat (DESIGN.md §3.4)."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.understanding import Evidence, EvidenceKind

DEFAULT_FRAMES = 60
DEFAULT_REPEATS = 2
HELD_SHARE = 0.9


@dataclass(frozen=True, slots=True)
class CheatTest:
    """What a test decided. ``works`` is None when the plays didn't repeat."""

    cheat: Cheat
    works: bool | None
    reason: str


def _values(recording: Recording, cheat: Cheat) -> list[bytes]:
    end = cheat.address + len(cheat.data)
    return [r.memory[cheat.region][cheat.address : end] for r in recording.records]


def _judge(
    cheat: Cheat, with_: list[bytes], without: list[bytes]
) -> tuple[bool, str, dict[str, object]]:
    after = with_[1:]
    if cheat.kind.every_frame:
        # Hold and lock write before each frame; the game may still move the value during
        # the frame (a hit, a tick). So a frame counts as held when every byte is within the
        # largest change that byte made in one frame without the cheat.
        tolerance = [
            max((abs(b[k] - a[k]) for a, b in itertools.pairwise(without)), default=0)
            for k in range(len(cheat.data))
        ]
        held = sum(
            1
            for v in after
            if all(abs(v[k] - cheat.data[k]) <= tolerance[k] for k in range(len(cheat.data)))
        )
        share = held / len(after)
        works = share >= HELD_SHARE
        reason = (
            f"the value stayed at the cheat's value (or within one frame's normal change of it) "
            f"after {held} of {len(after)} frames"
        )
        return works, reason, {"share_held": share, "frames_held": held, "tolerance": tolerance}
    first, natural = with_[1], without[1]
    works = first == cheat.data or first != natural
    if first == cheat.data:
        reason = "after the first frame the value was still the one set"
    elif works:
        reason = "after the first frame the value had moved on from the one set, unlike without it"
    else:
        reason = "the game put the old value straight back"
    return (
        works,
        reason,
        {"after_first_frame": first.hex(), "without": natural.hex(), "set": cheat.data.hex()},
    )


def try_cheat(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheat: Cheat,
    *,
    frames: int = DEFAULT_FRAMES,
    repeats: int = DEFAULT_REPEATS,
    inputs: Iterable[Iterable[Button]] | None = None,
) -> CheatTest:
    """Test ``cheat`` from the current moment; the game is put back afterwards."""
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError(f"frames must be a positive integer, got {frames!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise InvalidValueError(f"repeats must be at least 2, got {repeats!r}")
    if engine.any_on:
        raise InvalidValueError("switch every other cheat off before testing one")
    steps = [[]] * frames if inputs is None else [list(s) for s in inputs]
    if len(steps) != frames:
        raise InvalidValueError(f"give one set of buttons per frame ({frames}), got {len(steps)}")
    experiment = Experiment(adapter, [cheat.region], screen=False, keep=False)
    try:
        result = _run(adapter, engine, cheat, experiment, steps, repeats)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            experiment.close()
        raise
    engine.all_off()
    experiment.close()  # its start state is let go: only the game's moment is put back
    return result


def _run(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheat: Cheat,
    experiment: Experiment,
    steps: Sequence[Sequence[Button]],
    repeats: int,
) -> CheatTest:
    without = [_values(experiment.run(steps, "without").recording, cheat) for _ in range(repeats)]
    with_ = []
    for _ in range(repeats):
        experiment.restore()
        engine.switch_on(cheat)
        recorder = Recorder(adapter, [cheat.region], screen=False)
        recorder.start()
        for held in steps:
            recorder.step(held)
        engine.all_off()
        with_.append(_values(recorder.recording, cheat))
    if any(w != without[0] for w in without) or any(w != with_[0] for w in with_):
        return CheatTest(cheat, None, "the plays didn't repeat exactly, so the test can't tell")
    works, reason, details = _judge(cheat, with_[0], without[0])
    start = experiment.start
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"played {len(steps)} frames from a save state with and without it, {repeats} times "
        f"each: {reason}",
        trials=repeats,
        state=start.id,
        supports=works,
        with_cheats=True,
        details={"kind": cheat.kind.value, "frames": len(steps), **details},
    )
    return CheatTest(cheat.with_result(works, [evidence]), works, reason)
