"""Steered exploration for mapping (DESIGN.md §3.1, §3.2; T-512b).

Random buttons mostly stay near the start, so the lab rarely sees what happens further on,
such as being hurt. Here the lab plays toward memory values it hasn't seen yet, thinking ahead
with save states (the player's novelty aim, T-511), with nothing guarded: being hurt is what
it wants to see. Only the inputs are kept; mapping replays them as fixed steps.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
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


def explorer_for(
    adapter: EmulatorAdapter, notebook: Notebook, *, settings: PlayerSettings | None = None
) -> PlayerAI:
    """A player that only explores: no guards, nothing to keep, novelty and progress.

    With no settings it looks one move ahead (T-705): it guards nothing, so looking further
    only costs frames. A caller's own settings are used as given.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError("explore_inputs needs the lab's Notebook")
    if settings is None:
        settings = PlayerSettings(depth=1)
    aims = replace(aims_for(_EXPLORING, notebook), guards=(), keep=())
    return PlayerAI(adapter, notebook, _EXPLORING, settings=settings, aims=aims)


def explore_inputs(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    frames: int,
    *,
    settings: PlayerSettings | None = None,
    explorer: PlayerAI | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[list[Button]]:
    """Play ``frames`` frames toward unseen memory values; return the inputs, game put back.

    Pass the ``explorer`` from ``explorer_for`` to carry on from an earlier call: what it has
    seen then still counts as seen. ``progress`` is told ``(done, frames)`` after each real
    frame played, ``done`` counting from 1 (T-702); it changes nothing about the play.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError("frames must be a whole number of at least 1")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError("explore_inputs needs the lab's Notebook")
    if progress is not None and not callable(progress):
        raise InvalidValueError("progress must be a function that takes frames done and frames")
    if explorer is None:
        player = explorer_for(adapter, notebook, settings=settings)
    elif not isinstance(explorer, PlayerAI) or explorer.adapter is not adapter:
        raise InvalidValueError("the explorer must be one made for this adapter")
    else:
        player = explorer
    player.queue.clear()  # a fresh start: nothing half-played from before
    player._last_choice = None  # and nothing to carry on from the play before (T-705)
    player._last_best = None
    player.carried = 0
    aims = player.aims
    regions = sorted(
        {region for region, _ in aims.explore}
        | ({aims.progress.region} if aims.progress is not None else set())
    )
    writes = len(adapter.write_log)
    start = adapter.save_state()
    steps: list[list[Button]] = []
    try:
        held: frozenset[Button] = frozenset()
        for done in range(1, frames + 1):
            memory = {
                r: adapter.read_memory(r, 0, adapter.capabilities.region(r).size) for r in regions
            }
            record = FrameRecord(adapter.current_frame(), held, memory)
            chosen = player(record)
            held = frozenset(() if chosen is None else chosen)
            adapter.set_buttons(held)
            adapter.advance_frames(1)
            steps.append(sorted(held, key=lambda b: b.name))
            if progress is not None:
                progress(done, frames)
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
