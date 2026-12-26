"""What the lab found of a game's ground, kept from one run of the app to the next (T-811).

Storage keeps plain records and ``understanding.ground`` knows no files, so the two meet here.
What is read back is checked like anything from a file: a record that is damaged, or could not
be what a finder said, is no find."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.ground import WAYS, GroundCount

__all__ = ["keep_ground", "kept_ground"]

_PARTS = ("address", "sign", "moving", "agreed", "still", "rested")


def keep_ground(store: LearningStore, counts: Sequence[GroundCount | None]) -> None:
    """Keep what is found now, from side to side and up and down, in place of what was kept."""
    store.save_found([None if count is None else asdict(count) for count in counts])


def kept_ground(
    store: LearningStore, *, wait: bool = False
) -> tuple[GroundCount | None, GroundCount | None]:
    """What was kept. ``wait``: for a file that is busy, which is otherwise as good as none
    (for the window, which asks again and must not wait)."""
    records = store.found(wait=wait)
    if not isinstance(records, list) or len(records) != len(WAYS):
        return (None, None)
    return (_count(records[0]), _count(records[1]))


def _count(record: object) -> GroundCount | None:
    if not isinstance(record, dict) or set(record) != set(_PARTS):
        return None
    if any(isinstance(n, bool) or not isinstance(n, int) for n in record.values()):
        return None
    count = GroundCount(**record)
    fits = (
        count.address >= 0
        and count.sign in (1, -1)
        and 0 <= count.agreed <= count.moving
        and 0 <= count.rested <= count.still
        and count.moving > 0
        and count.still > 0
    )
    return count if fits else None
