"""Exploring with cheats, and checking again without them (DESIGN.md §3.4)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatStatus
from ai_goblin_gamer.core import GoblinError, InvalidValueError
from ai_goblin_gamer.understanding import MappingReport, MappingSettings, Notebook, map_game


@dataclass(frozen=True, slots=True)
class Recheck:
    cleared: tuple[str, ...]  # subjects seen again without cheats: mark removed
    still_marked: tuple[str, ...]  # not seen the same way without cheats


def explore_with_cheats(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheats: Iterable[Cheat],
    settings: MappingSettings | None = None,
) -> MappingReport:
    """Map the game with working cheats on; everything found is marked found with cheats.

    A finding the notebook already holds without cheats is kept as it is.
    """
    chosen = tuple(cheats)
    if not chosen:
        raise InvalidValueError("give at least one cheat to explore with")
    for cheat in chosen:
        if not isinstance(cheat, Cheat):
            raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
        if cheat.status is not CheatStatus.WORKS:
            raise InvalidValueError(
                f"cheat {cheat.id!r} is {cheat.status.value}; only cheats shown to work are used"
            )
    if engine.any_on:
        raise InvalidValueError("switch other cheats off first")
    back = adapter.save_state()
    scratch = Notebook(notebook.game)
    try:
        for cheat in chosen:
            engine.switch_on(cheat)
        report = map_game(adapter, scratch, settings)
    finally:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.load_state(back)
    # What was learned without cheats is never replaced by what was seen with them.
    for finding in scratch:
        held = notebook.get(finding.subject)
        if held is None or held.found_with_cheats:
            notebook.record(finding)
    return report


def recheck_without_cheats(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    clean_start: StateHandle,
    settings: MappingSettings | None = None,
) -> Recheck:
    """Look again from a clean start, and clear the mark of findings seen the same way."""
    if engine.any_on:
        raise InvalidValueError("every cheat must be off to check again without cheats")
    if not adapter.state_history(clean_start).clean:
        raise InvalidValueError(
            "that save state has memory writes in its past, so it isn't a look without cheats"
        )
    # Everything seen only with cheats, including searches that found nothing.
    marked = [f for f in notebook if all(e.with_cheats for e in f.evidence)]
    back = adapter.save_state()
    writes = len(adapter.write_log)
    try:
        adapter.load_state(clean_start)
        clean = Notebook(notebook.game)
        map_game(adapter, clean, settings)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.load_state(back)
    if len(adapter.write_log) != writes:
        raise InvalidValueError("something wrote memory during the recheck; nothing was changed")
    cleared, still = [], []
    for finding in marked:
        again = clean.get(finding.subject)
        if again is not None and again.claim == finding.claim:
            notebook.record(finding.with_evidence(*again.evidence))
            cleared.append(finding.subject)
        else:
            still.append(finding.subject)
    return Recheck(tuple(cleared), tuple(still))
