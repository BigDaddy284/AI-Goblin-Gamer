"""Showing that a cheat can never pass (DESIGN.md §10 step 6, T-512d).

The same inputs as a counted run, from the same start, played as a new counted run with a
working cheat switched on before the first input. The referee judges it like any other run,
so it fails for the cheat's writes. Nothing thinks ahead in it: it only replays.
"""

from __future__ import annotations

from collections.abc import Iterable

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import POWER_ON, CountedRun, play_counted_run
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatStatus
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.understanding import Notebook


class _Replayer:
    """Plays back the run's inputs, switching the cheat on just before the first one."""

    def __init__(
        self,
        engine: CheatEngine,
        cheat: Cheat,
        inputs: tuple[tuple[str, ...], ...],
        buttons: dict[str, Button],
    ) -> None:
        self.engine, self.cheat, self.inputs, self.buttons = engine, cheat, inputs, buttons
        self.next = 0

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        if self.next == 0:
            self.engine.switch_on(self.cheat)
        if self.next >= len(self.inputs):
            return None
        step = self.inputs[self.next]
        self.next += 1
        return [self.buttons[name] for name in step]


def replay_with_cheat(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    run: CountedRun,
    cheat: Cheat,
) -> CountedRun:
    """The run's inputs again from its start, with ``cheat`` on: a new counted run, judged.

    Every cheat is off and verified off afterwards.
    """
    if not isinstance(run, CountedRun):
        raise InvalidValueError(f"expected a CountedRun, got {run!r}")
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    if cheat.status is not CheatStatus.WORKS:
        raise InvalidValueError(
            f"cheat {cheat.id!r} is {cheat.status.value}; only a cheat shown to work is used"
        )
    if not run.inputs:
        raise InvalidValueError("that run has no inputs to play again")
    buttons = {b.name: b for b in adapter.capabilities.buttons}
    unknown = sorted({name for step in run.inputs for name in step} - set(buttons))
    if unknown:
        raise InvalidValueError(f"the run holds buttons this emulator doesn't have: {unknown}")
    start = None if run.start == POWER_ON else StateHandle(run.start)
    if start is not None:
        try:
            adapter.state_history(start)
        except InvalidValueError as exc:
            raise InvalidValueError(f"the run's start can no longer be loaded: {exc}") from exc
    player = _Replayer(engine, cheat, run.inputs, buttons)
    try:
        cheated = play_counted_run(
            adapter,
            engine,
            notebook,
            run.challenge,
            player,
            start=start,
            max_frames=len(run.inputs),
        )
    finally:
        proof = engine.all_off()
    engine.verify_off(proof)
    return cheated
