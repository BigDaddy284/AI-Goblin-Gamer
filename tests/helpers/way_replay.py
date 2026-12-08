"""T-748a plan change 3: a spy that replays the way of every moment the further search judges.

Each moment ``_Further._judge`` judges must be reached by its way: from power-on, the frames
of nothing before the search began, then the way's steps. The spy replays that on a copy of
the scripted game (so the game itself, and what it counts, is untouched) and compares its
memory and frame with the game's at the moment judged. Only scripted games that keep their
memory in ``ram`` and their frame in ``frame`` are checked; others are counted as unchecked.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import pytest

from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.understanding import starting
from ai_goblin_gamer.understanding.starting import PlayStart


@dataclass
class Replays:
    checked: int = 0
    unchecked: int = 0
    wrong: list[str] = field(default_factory=list)


def _replayable(adapter: Any) -> bool:
    return hasattr(adapter, "ram") and hasattr(adapter, "frame")


def spy_on_ways(monkeypatch: pytest.MonkeyPatch) -> Replays:
    """From now on, replay every judged moment's way on a copy of its game (see the module)."""
    seen = Replays()
    init, judge = starting._Further.__init__, starting._Further._judge
    began: dict[int, int] = {}  # id of a further search: the frame its reach_play began at

    def counted_init(self: starting._Further, adapter: Any, sources: Any, *args: Any) -> None:
        init(self, adapter, sources, *args)
        if _replayable(adapter):
            first = sources[0][0]
            twin = copy.deepcopy(adapter)
            twin.load_state(first.state)
            began[id(self)] = twin.current_frame().number - first.waited

    def counted_judge(self: starting._Further, *args: Any) -> Any:
        judged = judge(self, *args)
        if judged is None:
            return judged
        adapter: Any = self.adapter
        if id(self) not in began:
            seen.unchecked += 1
            return judged
        moment, _, at = judged
        start = began[id(self)]
        way = PlayStart(
            Frame(start),
            moment.before,
            moment.presses,
            Frame(at),
            self.bounds.frames,
            self.bounds.settle,
            moment.waited,
            moment.opposed,
        )
        twin = copy.deepcopy(adapter)
        twin.power_on()
        nothing: list[list[Any]] = [[] for _ in range(start)]
        for held in nothing + way.steps():
            twin.set_buttons(held)
            twin.advance_frames(1)
        twin.set_buttons([])
        seen.checked += 1
        if (bytes(twin.ram), twin.frame) != (bytes(adapter.ram), adapter.frame) or at != (
            adapter.frame
        ):
            presses = [(p.button.name, p.rested) for p in moment.presses]
            seen.wrong.append(
                f"{type(adapter).__name__}: judged at frame {adapter.frame}, its way "
                f"(waited {moment.waited}, presses {presses}) leads to frame {twin.frame}"
            )
        return judged

    monkeypatch.setattr(starting._Further, "__init__", counted_init)
    monkeypatch.setattr(starting._Further, "_judge", counted_judge)
    return seen
