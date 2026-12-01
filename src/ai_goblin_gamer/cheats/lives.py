"""The infinite-lives cheat (DESIGN.md §10 step 3), made from the lab's own lives value."""

from __future__ import annotations

from ai_goblin_gamer.cheats.model import Cheat, CheatKind, make_cheat
from ai_goblin_gamer.cheats.proposals import encode
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding import Confidence, Notebook, Role, role_place
from ai_goblin_gamer.understanding.places import first_details

INFINITE_LIVES = "infinite-lives"


def infinite_lives(notebook: Notebook) -> Cheat | None:
    """Keep the named lives value at its highest seen value; untested.

    None when lives isn't named with at least high confidence, or its highest seen value or
    its place isn't known.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    found = role_place(notebook, Role.LIVES)
    if found is None:
        return None
    value, place, confidence = found
    role = notebook.get(Role.LIVES.subject)
    known = notebook.get(value)
    if confidence < Confidence.HIGH or role is None or known is None:
        return None
    details = first_details(known)
    high = None if details is None else details.get("max")
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    if (
        not isinstance(high, int)
        or not isinstance(region, str)
        or not isinstance(address, int)
        or not isinstance(size, int)
    ):
        return None
    order = place.get("order")
    data = encode(high, size, order if isinstance(order, str) else None)
    if data is None:
        return None
    return make_cheat(
        role,
        id=INFINITE_LIVES,
        kind=CheatKind.HOLD,
        region=region,
        address=address,
        data=data,
        description=f"infinite lives: keep {value} (lives) at {high}, its highest seen value",
    )
