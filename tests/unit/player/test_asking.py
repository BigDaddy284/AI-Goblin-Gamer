"""T-843: what the card is asked to go by. It must find every way worth what practice does, so
the same moves are played on the card and in practice, with the tests' own cartridge, and what
they are worth is compared after every move."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from cartridge import A_PRESSES, FRAMES, PAD, POSITION, cartridge_bytes
from made_card import EngineSpikes
from stand_in import any_device, kept, needs_opencl

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.adapters.nes_engine import BUTTONS, RAM_SIZE
from ai_goblin_gamer.adapters.swift.cartridge import read
from ai_goblin_gamer.adapters.swift.hand import hand_over
from ai_goblin_gamer.adapters.swift.swarm import NICHES, VALUES, Swarm
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import search
from ai_goblin_gamer.player.asking import asked, pads_of, row_names, way_of
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap, ValueSpec

WORTHS = (search.PLACE_WORTH, search.HEALTH_WORTH, search.FOE_WORTH)
STEPS = 60
PICTURE = np.random.default_rng(6).integers(0, 256, (24, 32, 3), np.uint8).tobytes()


class Mimic(EngineSpikes):
    """What the tests' cartridge does, frame by frame, without an emulator."""

    def __init__(self, at: int) -> None:
        super().__init__()
        self.ram[:] = bytes(RAM_SIZE)
        self.ram[POSITION] = at

    def _do_advance_frames(self, count: int) -> None:
        held = sum(bit for name, bit in BUTTONS.items() if name in {b.name for b in self.held})
        for _ in range(count):
            self.frame += 1
            # the cartridge reads A first, so it is the highest bit there
            self.ram[PAD] = int(f"{held:08b}"[::-1], 2)
            self._add(FRAMES, 1)
            right, left = bool(held & BUTTONS["P1 Right"]), bool(held & BUTTONS["P1 Left"])
            self._add(POSITION, right - left)
            self._add(A_PRESSES, bool(held & BUTTONS["P1 A"]))

    def _add(self, at: int, n: int) -> None:
        self.ram[at] = (self.ram[at] + n) % 256

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(32, 24, PICTURE)  # one that shows something, as the card takes it to


def _map(done: dict[str, DoneRule] | None = None, **values: tuple[int, str]) -> ValueMap:
    specs = {name: ValueSpec(*spec) for name, spec in values.items()}
    return ValueMap(values=specs, reward={}, done=done or {})


PLAIN = _map(xscroll=(POSITION, "|u1"), score=(A_PRESSES, "|u1"))
HURT = _map({"health": DoneRule("zero", None)}, health=(POSITION, "|u1"), level=(A_PRESSES, "|u1"))
LIVES = _map(lives=(POSITION, "|u1"), score=(A_PRESSES, "<u2"))
WIDE = _map(xscroll=(POSITION, ">u2"))
GROUND = GroundCount(POSITION, 1, 5000, 5000, 5000, 5000)
FOE = FoeHealth(POSITION, 30, 10, 3, 3)
CASES = {
    "progress and points": (PLAIN, 100, None, None),
    "over the byte's end": (PLAIN, 250, None, None),
    "health, levels and an end": (HURT, 24, None, None),
    "lives": (LIVES, 40, None, None),
    "a wide value": (WIDE, 100, None, None),
    "ground the lab found": (_map(score=(A_PRESSES, "|u1")), 100, GROUND, None),
    "a foe": (_map(score=(A_PRESSES, "|u1")), 30, GROUND, FOE),
}


@pytest.fixture(scope="module")
def swarm() -> Swarm:
    made = Swarm(read(cartridge_bytes()), any_device())
    pads = np.random.default_rng(1).integers(0, 256, (4, 30)).astype(np.uint8)
    moment = hand_over(*kept(), 0, made.state)
    made.convert(np.array([moment] * 4, made.state), pads)
    return made


def _env(value_map: ValueMap, at: int, ground: GroundCount | None) -> PracticeEnv:
    game = Mimic(at)
    game.connect()
    finder = GroundFinder(RAM_SIZE)
    if ground is not None:
        finder.recall((ground, None))
    env = PracticeEnv(game, value_map, game.save_state(), spots=False, ground=finder)
    env.reset(at_start=True, idle=0)
    return env


@needs_opencl
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("begun", [0, 7])  # at the start, and from some moves on
def test_a_move_is_worth_on_the_card_what_it_is_in_practice(
    swarm: Swarm, case: str, begun: int
) -> None:
    value_map, at, ground, foe = CASES[case]
    rng = np.random.default_rng(at + begun)
    env = _env(value_map, at, ground)
    env.foe = foe
    moves = {frozenset(b.name.split()[1] for b in move): k for k, move in enumerate(env.moves)}
    some = [moves[frozenset(m)] for m in ({"Left"}, {"Right"}, {"A"}, {"Left", "A"}, set())]
    lanes = 4
    played = rng.choice(some, (lanes, STEPS), p=[0.45, 0.15, 0.2, 0.1, 0.1])
    paid = 0.0
    for move in rng.choice(some[1:3], begun):
        paid += env.explore(int(move))[1]
    begin = Reached(env.moment(), paid)
    memory = begin.moment.memory
    held = np.array([hand_over(*_kept(memory), 0, swarm.state)] * lanes, swarm.state)
    ways = np.array([way_of(begin, env, foe)] * lanes)
    ask = asked(env, full=env._full, care=2.0, worths=WORTHS, foe=foe)
    told = swarm.along(ask, pads_of(env), held, ways, played)
    compared = over = 0
    worths = set()
    for lane in range(lanes):
        env.go_to(begin.moment)
        paid = begin.paid
        for step in range(STEPS):
            _, pay, ended = env.explore(int(played[lane, step]))
            paid += pay
            card = told[lane, step]
            assert ended == (not card["alive"]), (lane, step)
            if ended:
                over += 1
                break
            compared += 1
            worths.add(round(search._worth(env, paid, 2.0), 3))
            assert card["careful"] == pytest.approx(search._worth(env, paid, 2.0), abs=0.01)
            assert card["plain"] == pytest.approx(search._worth(env, paid, 1.0), abs=0.01)
    # Enough that it shows something; the first life lost ends a go, so there it is little.
    assert (compared, len(worths)) > ((3, 1) if case == "lives" else (20, 3))
    assert over > 0 or case not in ("health, levels and an end", "lives")


def _kept(memory: bytes) -> tuple[bytes, bytes]:
    state, ram = kept()
    return state.replace(ram, memory), memory


def test_the_moves_are_the_pads_bits() -> None:
    env = _env(PLAIN, 0, None)
    pads = pads_of(env)
    assert len(pads) == len(env.moves)
    assert pads[0] == 0
    assert {BUTTONS["P1 Right"], BUTTONS["P1 Right"] | BUTTONS["P1 A"]} <= set(pads.tolist())


def test_a_map_with_more_than_the_card_is_told_of_is_refused() -> None:
    names = {f"level{k}": ValueSpec(k, "|u1") for k in range(VALUES + 1)}
    many = ValueMap(values=names, reward={}, done={name: DoneRule("zero", None) for name in names})
    assert len(row_names(many)) == VALUES + 1
    with pytest.raises(InvalidValueError, match="more values"):
        asked(_env(many, 9, None), full=0, care=1, worths=WORTHS)


def test_no_more_kinds_are_told_than_there_is_room_for() -> None:
    ask = asked(
        _env(PLAIN, 0, None),
        full=0,
        care=1,
        worths=WORTHS,
        niches=[(k + 1, 3) for k in range(NICHES + 2)],
    )
    assert ask["niches"] == NICHES
    assert ask["niche_at"].tolist() == list(range(1, NICHES + 1))


def test_an_end_rule_against_a_number_is_told_with_it() -> None:
    rule = _map({"x": DoneRule("equal", 7)}, x=(POSITION, "|u1"))
    ask = asked(_env(rule, 0, None), full=0, care=1, worths=WORTHS)
    assert (int(ask["value"][0]["op"]), int(ask["value"][0]["reference"])) == (5, 7)
    assert dataclasses.is_dataclass(rule)
