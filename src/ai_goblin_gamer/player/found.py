"""What the lab found of a game's ground (T-811) and of a foe's health (T-833), kept from one
run of the app to the next.

Storage keeps plain records and ``understanding.ground`` knows no files, so the two meet here.
What is read back is checked like anything from a file: a record that is damaged, or could not
be what a finder said, is no find."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import TypeGuard

from ai_goblin_gamer.storage.learning import LearningStore
from ai_goblin_gamer.understanding.foe import LEAST, FoeHealth
from ai_goblin_gamer.understanding.ground import WAYS, GroundCount

__all__ = ["keep_foe", "keep_ground", "kept_foe", "kept_ground"]

_PARTS = ("address", "sign", "moving", "agreed", "still", "rested")
_FOE_PARTS = ("address", "full", "past", "stood", "partly")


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


def keep_foe(store: LearningStore, foe: FoeHealth | None) -> None:
    """Keep what is found now of a foe's health, in place of what was kept; None: nothing."""
    store.save_foe(None if foe is None else asdict(foe))


def kept_foe(store: LearningStore, *, wait: bool = False) -> FoeHealth | None:
    """What was kept of a foe's health; ``wait`` as for the ground."""
    record = store.foe(wait=wait)
    if not _whole(record, _FOE_PARTS):
        return None
    foe = FoeHealth(**record)
    fits = foe.address >= 0 and LEAST <= foe.full < 256
    return foe if fits and min(foe.past, foe.stood, foe.partly) > 0 else None


def _whole(record: object, parts: tuple[str, ...]) -> TypeGuard[dict[str, int]]:
    """Whether it is a record of these parts, whole numbers all."""
    return (
        isinstance(record, dict)
        and set(record) == set(parts)
        and all(isinstance(n, int) and not isinstance(n, bool) for n in record.values())
    )


def _count(record: object) -> GroundCount | None:
    if not _whole(record, _PARTS):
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
