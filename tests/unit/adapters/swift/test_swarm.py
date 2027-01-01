"""T-843: a converted game on a card, or on a stand-in for one."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cartridge import A_PRESSES, FRAMES, POSITION, cartridge_bytes
from stand_in import LEFT, RIGHT, A, any_device, ask, needs_opencl, waiting, way

from ai_goblin_gamer.adapters.swift import swarm as swarm_module
from ai_goblin_gamer.adapters.swift.cartridge import read
from ai_goblin_gamer.adapters.swift.swarm import (
    FRAMES_AT_ONCE,
    GROUP,
    NEAR,
    OVER,
    Swarm,
    child_type,
    opencl,
    pick,
)
from ai_goblin_gamer.core import AdapterError

rng = np.random.default_rng(1)


@pytest.fixture(scope="module")
def swarm() -> Swarm:
    made = Swarm(read(cartridge_bytes()), any_device())
    pads = rng.integers(0, 256, (4, 30)).astype(np.uint8)
    made.convert(waiting(4), pads)
    return made


@needs_opencl
def test_a_converted_game_does_what_the_game_does(swarm: Swarm) -> None:
    pads = rng.integers(0, 256, (3, 50)).astype(np.uint8)
    played, seen = swarm.show(waiting(3, at_16=100), pads)
    assert played.tolist() == [50] * 3
    right, left, a = ((pads & key > 0).cumsum(axis=1) for key in (RIGHT, LEFT, A))
    np.testing.assert_array_equal(seen[:, :, FRAMES], np.tile(np.arange(1, 51), (3, 1)))
    np.testing.assert_array_equal(seen[:, :, POSITION], (100 + right - left) % 256)
    np.testing.assert_array_equal(seen[:, :, A_PRESSES], a)
    assert swarm.converted > 0.99


@needs_opencl
def test_a_game_that_does_not_fit_is_refused() -> None:
    whole = bytearray(cartridge_bytes())
    whole[6] = 0x50  # a board the converter does not know
    with pytest.raises(AdapterError, match="not supported"):
        Swarm(read(bytes(whole)), any_device())


@needs_opencl
def test_nothing_is_asked_before_the_game_is_converted() -> None:
    with pytest.raises(AdapterError, match="converted"):
        Swarm(read(cartridge_bytes()), any_device()).show(waiting(), np.zeros((1, 1), np.uint8))


@needs_opencl
def test_the_ways_that_come_furthest_are_found(swarm: Swarm) -> None:
    asked = ask(pads=3, count_at=(POSITION, -1), stretch=8)
    pads = np.array([0, LEFT, RIGHT])
    begin = way(2, placed=(1, 0))
    found = swarm.beam(asked, pads, waiting(2, at_16=100), begin, width=8, depth=3)
    best = found[0]
    # three moves of four frames, an eighth a pixel, the same way all along
    assert best.moves in {(1, 1, 1), (2, 2, 2)}
    assert best.careful == pytest.approx(12 / 8)
    assert best.sure == 0
    assert len({(f.begin, f.moves) for f in found}) == len(found)


@needs_opencl
def test_ways_are_given_as_far_as_was_asked_and_go_well_beyond_it(swarm: Swarm) -> None:
    asked = ask(pads=2, count_at=(POSITION, -1), stretch=8)
    found = swarm.beam(
        asked, np.array([0, RIGHT]), waiting(), way(placed=(1, 0)), width=8, depth=2, beyond=1
    )
    assert found[0].moves == (1, 1)
    assert all(len(f.moves) == 2 for f in found)


@needs_opencl
@pytest.mark.parametrize("seen", [0, 1])
def test_a_place_that_was_seen_before_is_no_new_one_and_is_looked_on_through(
    swarm: Swarm, seen: int
) -> None:
    # T-848: the picture was dark, and has come back; from here on it is another place
    asked = ask(pads=1, count_at=(POSITION, -1), stretch=8, settled=1, place_ground=4)
    begin = way(placed=(1, 0), between=1, share=0.5, seen=seen)
    found = swarm.beam(asked, np.array([RIGHT]), waiting(at_16=100), begin, width=4, depth=9)
    assert [f.sure for f in found] == [1 - seen]
    # once it is a new place that is enough; else all of it is looked at, and pays by halves
    assert [len(f.moves) for f in found] == [9 if seen else 3]
    ground = 7 * 4 * 0.5 if seen else 4
    assert found[0].careful == pytest.approx(ground / 8 + (0 if seen else asked["place_worth"]))


@needs_opencl
@pytest.mark.parametrize(("depth", "through"), [(2, False), (3, True)])
def test_a_way_that_ends_short_of_the_new_place_is_not_said_to_get_there(
    swarm: Swarm, depth: int, through: bool
) -> None:
    # T-848: it is given two moves long, as the place was only got to in what is looked at beyond
    asked = ask(pads=1, count_at=(POSITION, -1), stretch=8, settled=1, place_ground=4)
    begin = waiting(at_16=100), way(placed=(1, 0), between=1)
    found = swarm.beam(asked, np.array([RIGHT]), *begin, width=4, depth=depth, beyond=2)
    assert [f.through for f in found] == [through]
    assert (len(found[0].moves) > 2) == through


@needs_opencl
@pytest.mark.parametrize("seen", [0, 1])
def test_a_level_that_was_seen_before_is_no_new_place(swarm: Swarm, seen: int) -> None:
    asked = ask(pads=1, values=1, level=5)
    asked["value"][0] = (4, A_PRESSES, 1, ord("u"), 1, 0, 0)
    begin = waiting(at_16=100), way(seen=seen)
    # one press a frame: three, at most, are a level
    found = swarm.beam(asked, np.array([A]), *begin, width=4, depth=1)
    assert [f.sure for f in found] == [0]
    asked["hold"] = 2
    found = swarm.beam(asked, np.array([A]), *begin, width=4, depth=1)
    assert [f.sure for f in found] == [1 - seen]


@needs_opencl
def test_a_way_that_ends_the_go_is_none(swarm: Swarm) -> None:
    # a life is lost where the count of A presses goes down; and here a byte that Left takes
    # one from counts the lives
    asked = ask(pads=2, values=1)
    asked["value"][0] = (16, POSITION, 1, ord("u"), 1, 0, 0)
    found = swarm.beam(asked, np.array([LEFT, A]), waiting(at_16=9), way(), width=4, depth=2)
    assert [f.moves for f in found] == [(1, 1)]
    none = swarm.beam(
        ask(pads=1, values=1, value=asked["value"]),
        np.array([LEFT]),
        waiting(at_16=9),
        way(),
        width=4,
        depth=2,
    )
    assert none == []


@needs_opencl
def test_the_memory_after_so_many_frames_of_each(swarm: Swarm) -> None:
    pads = np.full((4, 2 * FRAMES_AT_ONCE + 3), RIGHT, np.uint8)
    after = np.array([1, FRAMES_AT_ONCE, FRAMES_AT_ONCE + 1, pads.shape[1]])
    played, there = swarm.ends(waiting(4, at_16=100), pads, after)
    assert played.tolist() == [pads.shape[1]] * 4
    assert there[:, POSITION].tolist() == (100 + after).tolist()


@needs_opencl
def test_no_way_is_given_into_a_dead_end(swarm: Swarm) -> None:
    # Left takes one from what counts the lives, and here there is nothing but Left: after two
    # moves of four frames the go is over, whatever is held.
    asked = ask(pads=1, values=1)
    asked["value"][0] = (16, POSITION, 1, ord("u"), 1, 0, 0)
    begin = waiting(at_16=9), way()

    def lives_for(moves: int, beyond: int) -> list[Any]:
        return swarm.beam(asked, np.array([0]), *begin, width=4, depth=moves, beyond=beyond)

    assert [f.moves for f in lives_for(3, 2)] == [(0, 0, 0)]
    asked["value"][0] = (16, FRAMES, 1, ord("u"), 1, 0, 0)
    held = waiting(at_16=9)
    held["ram"][:, FRAMES] = 256 - 10  # it goes round to 0 in the third move
    begin = held, way()
    assert lives_for(8, 2) == []
    assert [f.moves for f in lives_for(8, 1)] == [(0,)]


@needs_opencl
def test_a_card_much_slower_than_was_thought_is_not_waited_for(swarm: Swarm) -> None:
    before = swarm.speed
    swarm.speed = 1e12  # so it takes far more on than it can do
    began = time.monotonic()
    begin = waiting(at_16=1), way(placed=(1, 0))
    asked = ask(pads=2, count_at=(POSITION, -1), stretch=8)
    found = swarm.beam(asked, np.array([0, RIGHT]), *begin, seconds=0.2, depth=2000, beyond=1)
    assert time.monotonic() - began < 10 * OVER * 0.2
    assert found
    assert len(found[0].moves) < 2000
    assert swarm.speed < 1e12
    swarm.speed = before


@needs_opencl
def test_a_search_that_is_stopped_gives_nothing(swarm: Swarm) -> None:
    begin = waiting(), way()
    found = swarm.beam(ask(), np.array([0]), *begin, width=4, depth=2, stop=lambda: True)
    assert found == []


def _busy(at: int) -> bytes:
    """A loop there that never waits: it counts in byte 0x14 till the picture interrupts it."""
    return bytes([0xE6, 0x14, 0x4C, at & 0xFF, at >> 8])


@needs_opencl
@pytest.mark.parametrize("at", [0x8038, 0x0300])  # in the game file's program, and in memory
def test_a_game_that_never_waits_is_played_too(at: int) -> None:
    whole, held = bytearray(cartridge_bytes()), waiting(2)
    if at < 0x800:
        held["ram"][:, at : at + 5] = np.frombuffer(_busy(at), np.uint8)
    else:
        whole[16 + at - 0x8000 : 16 + at - 0x8000 + 5] = _busy(at)
    held["pc"] = at
    made = Swarm(read(bytes(whole)), any_device())
    pads = np.full((2, 40), RIGHT, np.uint8)
    made.convert(held, pads)
    played, seen = made.show(held, pads)
    assert played.tolist() == [40, 40]
    np.testing.assert_array_equal(seen[0, :, FRAMES], np.arange(1, 41))
    np.testing.assert_array_equal(seen[0, :, POSITION], np.arange(1, 41))
    # about 29,780 of the processor's steps a frame, 8 for each time round
    counted = np.diff(seen[0, :, 0x14].astype(int)) % 256
    assert abs(counted - (29780 - 300) // 8 % 256).max() <= 45


def test_no_converted_game_is_kept_on_disk() -> None:
    assert opencl()._PYOPENCL_NO_CACHE
    # nor by the drivers themselves
    assert (os.environ["CUDA_CACHE_DISABLE"], os.environ["POCL_KERNEL_CACHE"]) == ("1", "0")


# --- which go on ----------------------------------------------------------------------------------


def _children(*rows: tuple[int, float, float, int, int]) -> np.ndarray:
    some = np.zeros(len(rows), child_type)
    for child, (key, careful, plain, niche, alive) in zip(some, rows, strict=True):
        child["key"], child["careful"], child["plain"] = (key, key), careful, plain
        child["niche"], child["alive"] = niche, alive
    return some


def test_the_best_go_on_and_no_two_alike_and_none_that_is_over() -> None:
    some = _children((1, 5, 5, 0, 1), (1, 6, 6, 0, 1), (2, 9, 9, 0, 0), (3, 1, 1, 0, 1))
    assert pick(some, 8, 8).tolist() == [1, 3]
    assert pick(some[:0], 8, 8).size == 0
    assert pick(_children((1, 5, 5, 0, 0)), 8, 8).size == 0


def test_one_in_four_goes_on_whatever_it_cost() -> None:
    some = _children(*((k, 10 - k, 0, k, 1) for k in range(8)), (9, -5, 7, 9, 1))
    assert sorted(pick(some, 4, 8).tolist()) == [0, 1, 2, 8]


def test_no_more_of_one_kind_than_the_quota_unless_there_are_too_few() -> None:
    some = _children(
        *((k, 20 - k, 20 - k, 0, 1) for k in range(8)),
        *((k + 8, 5 - k, 5 - k, 1, 1) for k in range(4)),
    )
    assert sorted(pick(some, 4, 2).tolist()) == [0, 1, 8, 9]
    assert len(pick(some, 10, 1)) == 10


def test_of_those_worth_about_as_much_some_of_every_kind_go_on() -> None:
    # where nothing pays yet, such as on a long walk, or those that walked there would be lost
    # among very many that stand about
    some = _children(*((k, 5 + (k < 40), 5 + (k < 40), k // 20, 1) for k in range(80)))
    kinds = some["niche"][pick(some, 8, 20)]
    assert sorted(kinds.tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]
    some["careful"][60:] += 10 * NEAR  # and those worth more come first all the same
    kinds = some["niche"][pick(some, 8, 20)]
    assert (kinds == 3).sum() >= 6


def _pick_as_it_was(children: np.ndarray, width: int, quota: int) -> np.ndarray:
    """T-843's picking, with numpy's own stable sorts."""
    alive = np.flatnonzero(children["alive"])
    if not alive.size:
        return alive
    some = children[alive]
    order = np.argsort(-some["careful"], kind="stable")
    key = some["key"].astype(np.uint64)
    first = np.unique((key[:, 0] << np.uint64(32) | key[:, 1])[order], return_index=True)[1]
    order = order[np.sort(first)]
    if order.size <= width:
        return np.asarray(alive[order])

    def rank(order: np.ndarray) -> np.ndarray:
        seen: dict[int, int] = {}
        ranks = []
        for kind in some["niche"][order].tolist():
            ranks.append(seen.get(kind, 0))
            seen[kind] = ranks[-1] + 1
        return np.array(ranks, np.int64)

    def in_turns(order: np.ndarray, worth: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        turns = np.lexsort((ranks, -np.floor(worth[order] / NEAR)))
        return np.asarray(order[turns[ranks[turns] < quota]])

    chosen = in_turns(order, some["careful"], rank(order))[: width * 3 // 4]
    rest = order[~np.isin(order, chosen)]
    by_plain = rest[np.argsort(-some["plain"][rest], kind="stable")]
    ranks = rank(np.concatenate([chosen, by_plain]))[chosen.size :]
    more = in_turns(by_plain, some["plain"], ranks)[: width - chosen.size]
    chosen = np.concatenate([chosen, more])
    rest = order[~np.isin(order, chosen)]
    return np.asarray(alive[np.concatenate([chosen, rest[: width - chosen.size]])])


@pytest.mark.parametrize("seed", range(12))
def test_the_quicker_picking_picks_the_same(seed: int) -> None:
    # T-850: many alike, many worth the same, some over, worths far apart and below nothing
    some = np.random.default_rng(seed)
    count = int(some.integers(1, 4000))
    children = np.zeros(count, child_type)
    children["key"] = some.integers(0, max(2, count // 3), (count, 2)) * [[1, seed % 2]]
    spread = float(some.choice([0.0, 1.0, 40.0, 60_000.0]))
    children["careful"] = np.round(some.normal(0, 1, count) * spread * 8) / 8
    children["plain"] = children["careful"] + np.round(some.normal(0, 3, count))
    children["niche"] = some.integers(0, 2**32, 40, np.uint32)[some.integers(0, 40, count)]
    children["alive"] = some.random(count) > 0.2
    for width in (4, 64, 900):
        quota = max(4, width // 100)
        expected = _pick_as_it_was(children, width, quota)
        assert pick(children, width, quota).tolist() == expected.tolist()


# --- T-853: how much of the card's time it may take -----------------------------------------------


class Clock:
    """Time that goes by only where the card works, or somebody waits."""

    def __init__(self) -> None:
        self.now, self.worked = 100.0, 0.0

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.now += seconds

    def work(self) -> None:
        self.now += 0.02
        self.worked += 0.02


def resting(monkeypatch: pytest.MonkeyPatch, rest: float) -> tuple[Swarm, Clock]:
    clock = Clock()
    monkeypatch.setattr(swarm_module, "time", clock)
    swarm = Swarm.__new__(Swarm)
    swarm._cl = SimpleNamespace(enqueue_nd_range_kernel=lambda *_a, **_k: None)
    swarm._queue = SimpleNamespace(finish=clock.work)
    swarm._at_once, swarm._lanes = 0.02, GROUP
    swarm._worked = swarm._rested = swarm._due = 0.0
    swarm._rest = rest
    return swarm, clock


@pytest.mark.parametrize("rest", [0.0, 0.25, 0.5, 0.9])
def test_the_card_is_left_to_others_for_the_share_asked_for(
    monkeypatch: pytest.MonkeyPatch, rest: float
) -> None:
    swarm, clock = resting(monkeypatch, rest)
    kernel = SimpleNamespace(set_args=lambda *_a: None)
    for _ in range(50):
        swarm._run(kernel, GROUP)
    assert clock.worked / (clock.now - 100.0) == pytest.approx(1 - rest, abs=0.02)


def test_what_the_processor_does_between_counts_as_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    swarm, clock = resting(monkeypatch, 0.5)
    kernel = SimpleNamespace(set_args=lambda *_a: None)
    for _ in range(50):
        swarm._run(kernel, GROUP)
        clock.now += 0.015  # the best are picked
    assert clock.worked / (clock.now - 100.0) == pytest.approx(0.5, abs=0.02)
    assert swarm._rested == pytest.approx(49 * 0.005, abs=0.001)


def test_the_share_can_be_changed_while_it_looks(monkeypatch: pytest.MonkeyPatch) -> None:
    swarm, clock = resting(monkeypatch, 0.5)
    swarm._looking = True
    swarm.leave(0.0)
    began = clock.now
    kernel = SimpleNamespace(set_args=lambda *_a: None)
    for _ in range(10):
        swarm._run(kernel, GROUP)
    assert clock.now - began == pytest.approx(0.2)
    swarm._looking = False  # converting is no look: it is soon over, and nobody waits for it
    swarm._rest = 0.0
    swarm.leave(0.9)
    assert swarm._rest == 0.0
