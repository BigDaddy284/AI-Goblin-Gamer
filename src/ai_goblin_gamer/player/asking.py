"""What a search on a graphics card is asked to go by (T-843): practice's rules and a moment of
it, in the numbers that ``adapters/swift/swarm.cl`` works with. The rules are those of
``practice_env.py`` and ``search.py``, for any game alike; there is no picture on the card, so
what depends on one is judged only when the emulator's engine has played it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters.nes_engine import BUTTONS
from ai_goblin_gamer.adapters.swift.swarm import NICHES, VALUES, ask_type, way_type
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import (
    FURTHEST_STEP,
    LEVEL_REWARD,
    NEXT_FOE,
    PLACE_GROUND,
    PLACE_SURE,
    POINTS_MOST,
    SETTLED,
    STRETCH,
    PracticeEnv,
)
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.value_maps import ValueMap

__all__ = ["asked", "pads_of", "row_names", "tell_apart", "way_of"]

IS_PROGRESS, IS_SCORE, IS_LEVEL, IS_HEALTH, IS_LIVES = 1, 2, 4, 8, 16  # as in swarm.cl
_OPS = {"zero": 1, "nonzero": 2, "positive": 3, "negative": 4, "equal": 5}


def pads_of(env: PracticeEnv) -> npt.NDArray[np.uint8]:
    """Each of the learner's moves as the bits of the pad."""
    try:
        moves = [sum(BUTTONS[button.name] for button in move) for move in env.moves]
    except KeyError as exc:
        raise InvalidValueError(f"this is no NES pad's button: {exc}") from exc
    return np.array(moves, np.uint8)


def _roles(value_map: ValueMap, name: str) -> int:
    return (
        IS_PROGRESS * (name in value_map.progress_names)
        | IS_SCORE * (name in value_map.score_names)
        | IS_LEVEL * (name in value_map.level_names)
        | IS_HEALTH * (name == value_map.health_name)
        | IS_LIVES * (name == value_map.lives_name)
    )


def row_names(value_map: ValueMap) -> list[str]:
    """The map's values that pay or end a go, in the order the card is told them."""
    return [n for n in value_map.values if _roles(value_map, n) or n in value_map.done]


def tell_apart(ask: npt.NDArray[Any], niches: Sequence[tuple[int, int]]) -> None:
    """``niches``: bytes, and how many of their low bits don't matter, that tell one kind of
    moment from another."""
    ask["niches"] = min(NICHES, len(niches))
    for k, (address, less) in enumerate(niches[:NICHES]):
        ask["niche_at"][k], ask["niche_less"][k] = address, less


def asked(
    env: PracticeEnv,
    *,
    full: int,
    care: float,
    worths: tuple[float, float, float],
    foe: FoeHealth | None = None,
    niches: Sequence[tuple[int, int]] = (),
) -> npt.NDArray[Any]:
    """``full``: the player's health at first; ``worths``: a place's, all the health's and all
    of a foe's; ``niches``: as in ``tell_apart``."""
    ask = np.zeros((), ask_type)
    value_map, names = env.value_map, row_names(env.value_map)
    if len(names) > VALUES:
        raise InvalidValueError("the value map has more values than the card is told of")
    ask["pads"], ask["hold"], ask["values"], ask["full"] = (
        len(env.moves),
        env.hold,
        len(names),
        full,
    )
    counted = False
    for axis, count in enumerate(env.ground):
        ask["count_at"][axis] = -1 if count is None else count.address
        ask["count_sign"][axis] = 1 if count is None else count.sign
        counted |= count is not None
    ask["foe_at"], ask["foe_full"] = (-1, 1) if foe is None else (foe.address, foe.full)
    tell_apart(ask, niches)
    ask["furthest_step"], ask["place_ground"] = FURTHEST_STEP, PLACE_GROUND
    ask["place_sure"], ask["settled"] = PLACE_SURE, SETTLED
    ask["care"], ask["level"], ask["points_most"] = care, LEVEL_REWARD, POINTS_MOST
    ask["place_worth"], ask["health_worth"], ask["foe_worth"] = worths
    ask["stretch"] = STRETCH if counted or value_map.progress_names else 0.0
    ask["next_foe"] = NEXT_FOE
    for row, name in zip(ask["value"], names, strict=False):
        spec, rule = value_map.values[name], value_map.done.get(name)
        row["role"], row["at"], row["size"] = _roles(value_map, name), spec.address, spec.size
        row["letter"], row["big"] = ord(spec.kind[1]), spec.kind[0] == ">"
        row["op"] = 0 if rule is None else _OPS.get(rule.op, 0)
        if rule is not None and rule.op == "equal":
            if rule.reference is None:
                row["op"] = 0
            else:
                row["reference"] = rule.reference
    return ask


def way_of(reached: Reached, env: PracticeEnv, foe: FoeHealth | None = None) -> npt.NDArray[Any]:
    """What practice knew at that moment."""
    moment, way = reached.moment, np.zeros((), way_type)
    here, off = moment.here, moment.off
    way["place"], way["far"], way["front"] = here.place, here.far, here.front
    way["placed"] = [
        placed and count is not None for placed, count in zip(here.placed, env.ground, strict=True)
    ]
    way["share"], way["passed"], way["sure"], way["lasted"] = (
        here.share,
        here.passed,
        here.sure,
        here.lasted,
    )
    way["between"], way["steady"] = here.between, here.steady
    way["paid"], way["hurt"] = reached.paid, moment.hurt
    way["health"] = 1.0 if moment.health is None else moment.health
    way["off_n"] = len(off.last)
    way["off_bits"] = sum(bit << k for k, bit in enumerate(reversed(off.last)))
    way["off_paused"], way["off_lost"], way["off_let"] = off.paused, off.lost, off.let
    way["progress"], way["foe_place"], way["foe_at"] = moment.progress, moment.passed, -1e9
    if moment.foe is not None:
        fared = moment.foe
        way["foe_place"], way["foe_taken"] = fared.place, fared.taken
        way["foe_whole"], way["foe_left"] = fared.whole, fared.left
        way["foe_value"], way["foe_held"] = fared.value, fared.held
        way["foe_at"] = -1e9 if math.isinf(fared.at) else fared.at
    elif foe is not None:
        left = foe.left(moment.memory)
        way["foe_whole"] = way["foe_left"] = way["foe_value"] = left
    way["points_paid"], way["ground_paid"] = moment.stretch
    names = row_names(env.value_map)
    way["rules"] = sum(1 << k for k, name in enumerate(names) if name in moment.rules)
    return way
