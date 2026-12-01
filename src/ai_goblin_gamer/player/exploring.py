"""Steered exploration for mapping (DESIGN.md §3.1, §3.2; T-512b).

Random buttons mostly stay near the start, so the lab rarely sees what happens further on,
such as being hurt. Here the lab plays toward memory values it hasn't seen yet, thinking ahead
with save states (the player's novelty aim, T-511), with nothing guarded: being hurt is what
it wants to see. Only the inputs are kept; mapping replays them as fixed steps.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.player import PlayerAI, PlayerSettings, aims_for
from ai_goblin_gamer.player.thinking import WroteWhileThinkingError
from ai_goblin_gamer.understanding import Notebook

# Only used to build the aims; its rules are dropped, so nothing is guarded.
_EXPLORING = Challenge("exploring", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))


def explore_inputs(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    frames: int,
    *,
    settings: PlayerSettings | None = None,
) -> list[list[Button]]:
    """Play ``frames`` frames toward unseen memory values; return the inputs, game put back."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError("frames must be a whole number of at least 1")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError("explore_inputs needs the lab's Notebook")
    aims = replace(aims_for(_EXPLORING, notebook), guards=(), keep=())
    player = PlayerAI(adapter, notebook, _EXPLORING, settings=settings, aims=aims)
    regions = sorted(
        {region for region, _ in aims.explore}
        | ({aims.progress.region} if aims.progress is not None else set())
    )
    writes = len(adapter.write_log)
    start = adapter.save_state()
    steps: list[list[Button]] = []
    try:
        held: frozenset[Button] = frozenset()
        for _ in range(frames):
            memory = {
                r: adapter.read_memory(r, 0, adapter.capabilities.region(r).size) for r in regions
            }
            record = FrameRecord(adapter.current_frame(), held, memory)
            chosen = player(record)
            held = frozenset(() if chosen is None else chosen)
            adapter.set_buttons(held)
            adapter.advance_frames(1)
            steps.append(sorted(held, key=lambda b: b.name))
        adapter.set_buttons([])
    finally:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
            adapter.load_state(start)
        with contextlib.suppress(GoblinError):
            adapter.release_state(start)
    if len(adapter.write_log) != writes:
        raise WroteWhileThinkingError("memory was written while exploring")
    return steps
