"""T-802: the ground the lab finds by itself. How far the picture's view moved between two
screens, and which byte of the game's memory keeps step with it. Every picture and every
byte here is made up for the test."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding.ground import (
    LEAST_STEPS,
    GroundCount,
    GroundFinder,
    camera_shift,
    grey,
)

WIDE, HIGH = 128, 96
_TILES = np.random.default_rng(5).integers(0, 256, (40, 60, 3))
ROOM = np.kron(_TILES, np.ones((8, 8, 1), dtype=np.int64)).astype(np.uint8)  # 320 high, 480 wide


def view(x: int, y: int = 100) -> np.ndarray:
    return ROOM[y : y + HIGH, x : x + WIDE].copy()


def screen(picture: np.ndarray) -> ScreenImage:
    return ScreenImage(picture.shape[1], picture.shape[0], picture.tobytes())


def moved(before: np.ndarray, after: np.ndarray) -> tuple[int, int] | None:
    return camera_shift(grey(screen(before)), grey(screen(after)))


@pytest.mark.parametrize(
    ("right", "down"), [(0, 0), (1, 0), (3, 0), (-5, 0), (0, 2), (0, -4), (6, 3), (-8, -2)]
)
def test_the_picture_tells_how_far_the_view_moved(right: int, down: int) -> None:
    assert moved(view(200, 100), view(200 + right, 100 + down)) == (right, down)


def test_a_strip_that_stays_put_does_not_hide_the_move() -> None:
    before, after = view(200), view(204)
    before[:12] = after[:12] = 90
    before[:12, ::2] = after[:12, ::2] = 200
    assert moved(before, after) == (4, 0)


def test_a_small_thing_moving_is_not_the_view_moving() -> None:
    before, after = view(200), view(200)
    before[40:52, 30:38] = 255
    after[40:52, 36:44] = 255
    assert moved(before, after) == (0, 0)


_PANEL = np.random.default_rng(6).integers(0, 256, (HIGH, WIDE, 3)).astype(np.uint8)


def put(picture: np.ndarray, rows: slice, columns: slice) -> None:
    """A made-up panel, or a figure, drawn over part of a picture: the same wherever the
    view is."""
    picture[rows, columns] = _PANEL[rows, columns]


def test_a_panel_and_figures_that_stay_put_do_not_outvote_the_move() -> None:
    """Found with the user's own learner at play (T-804): a score panel along the top and two
    figures the view follows said "nothing moved" as loudly as the room said it had."""
    before, after = view(200), view(204)
    for picture in (before, after):
        put(picture, slice(0, 32), slice(0, WIDE))  # the top third: a panel
        put(picture, slice(34, 62), slice(34, 94))  # most of the two blocks in the middle
    assert moved(before, after) == (4, 0)


def test_one_big_thing_moving_is_still_not_the_view_moving() -> None:
    before, after = view(200), view(200)
    put(before, slice(34, 62), slice(2, 30))  # it fills a block
    after[34:62, 8:36] = _PANEL[34:62, 2:30]  # and has moved 6 to the right
    assert moved(before, after) == (0, 0)


def test_a_few_blocks_moving_alike_in_a_picture_that_rests_cannot_tell() -> None:
    """Three blocks agree that something moved and the rest say nothing did: a big thing
    crossing a room that rests, or a room moving behind much that stays put. The picture
    can't say which."""
    before, after = view(200), view(204)
    for picture in (before, after):
        put(picture, slice(0, 64), slice(0, WIDE))  # the top two thirds stay put
        put(picture, slice(64, HIGH), slice(0, 32))  # and one block of the last third
    assert moved(before, after) is None


def test_a_plain_picture_cannot_tell() -> None:
    plain = np.full((HIGH, WIDE, 3), 120, dtype=np.uint8)
    assert moved(plain, plain) is None


def test_two_pictures_of_different_places_cannot_tell() -> None:
    assert moved(view(0, 0), view(300, 200)) is None


def test_colours_that_add_up_the_same_are_still_told_apart() -> None:
    red = np.zeros((HIGH, WIDE, 3), dtype=np.uint8)
    red[..., 0] = 90
    blue = np.zeros((HIGH, WIDE, 3), dtype=np.uint8)
    blue[..., 2] = 90
    assert not np.array_equal(grey(screen(red)), grey(screen(blue)))


def test_pictures_of_different_sizes_cannot_be_compared() -> None:
    with pytest.raises(InvalidValueError):
        camera_shift(grey(screen(view(0))), grey(screen(view(0)[:, :64])))


# --- the byte that keeps step ---------------------------------------------------------------

SIZE = 32
PLACE, BACKWARDS, CLOCK, TILE, NOISE, AHEAD, UPDOWN = 3, 5, 7, 9, 11, 13, 15


class Walk:
    """A made-up memory beside a made-up view: the view's place is counted at PLACE, backwards
    at BACKWARDS, within an 8-wide tile at TILE and a step early at AHEAD; a clock ticks every
    step; a noise byte changes every step; the view's height is counted at UPDOWN."""

    def __init__(self, finder: GroundFinder) -> None:
        self.path = finder.path()
        self.x = self.y = 400
        self.next_x = self.x
        self.clock = 0
        self.ram = self._ram()

    def _ram(self) -> bytes:
        ram = bytearray(SIZE)
        ram[PLACE] = self.x % 256
        ram[BACKWARDS] = -self.x % 256
        ram[CLOCK] = self.clock % 256
        ram[TILE] = self.x % 8
        ram[NOISE] = (self.clock * 37 + 11) % 256
        ram[AHEAD] = self.next_x % 256
        ram[UPDOWN] = self.y % 256
        return bytes(ram)

    def step(
        self, right: int = 0, down: int = 0, *, coming: int | None = None, shown: int | None = None
    ) -> None:
        """The view moves by (right, down) and the finder is shown the step; ``shown`` is how
        far to the right the picture says it moved, where the picture misreads it."""
        self.x += right
        self.y += down
        self.next_x = self.x + (right if coming is None else coming)
        self.clock += 4
        before, self.ram = self.ram, self._ram()
        self.path.watch((right if shown is None else shown, down), before, self.ram)

    def misread(self, times: int) -> None:
        """The picture says the view moved 3 when it moved 23, ``times`` over; the path is
        laid afresh after each, as at a new try, so each is one step the byte did not keep."""
        for _ in range(times):
            self.step(right=23, shown=3)
            self.path.begin()

    def walk(self, steps: int, right: int = 0, down: int = 0) -> None:
        for _ in range(steps):
            self.step(right, down)


def back_and_forth(walk: Walk, rounds: int = 8) -> None:
    """Enough of everything: steps to the right, rests, steps back, rests."""
    for _ in range(rounds):
        walk.walk(10, right=3)
        walk.walk(10)
        walk.walk(10, right=-2)
        walk.walk(10)


def test_the_byte_that_keeps_step_with_the_picture_is_found_with_what_was_seen() -> None:
    finder = GroundFinder(SIZE)
    back_and_forth(Walk(finder))
    along, up_down = finder.counters()
    seen = GroundCount(address=PLACE, sign=1, moving=160, agreed=160, still=160, rested=160)
    assert along == seen
    assert up_down is None  # the view never moved up or down


def test_a_find_stays_while_its_byte_keeps_step_on_three_steps_in_four() -> None:
    """Found with the user's own learner at play (T-804): a find that came and went paid one
    try for its ground and not the next."""
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    back_and_forth(walk)
    assert finder.counters()[0] is not None
    walk.misread(30)  # 160 of 190: fewer than nine in ten
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.agreed, along.moving) == (PLACE, 160, 190)
    walk.misread(30)  # 160 of 220: fewer than three in four
    assert finder.counters()[0] is None


def test_a_byte_is_not_found_at_first_on_fewer_than_nine_steps_in_ten() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    back_and_forth(walk)
    walk.misread(30)  # nobody asked in between, so nothing was found to hold on to
    assert finder.counters()[0] is None


def test_a_find_let_go_of_is_found_again_only_on_nine_steps_in_ten() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    back_and_forth(walk)
    assert finder.counters()[0] is not None
    walk.misread(60)
    assert finder.counters()[0] is None  # 160 of 220
    back_and_forth(walk, rounds=10)  # 360 of 420: more than three in four, fewer than nine in ten
    assert finder.counters()[0] is None
    back_and_forth(walk, rounds=10)  # 560 of 620
    along = finder.counters()[0]
    assert along is not None
    assert along.address == PLACE


def test_nothing_is_found_before_enough_moving_and_enough_still_steps() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    walk.walk(LEAST_STEPS - 1, right=3)
    walk.walk(LEAST_STEPS + 20)
    assert finder.counters() == (None, None)
    walk.walk(1, right=3)
    assert finder.counters()[0] is not None

    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    walk.walk(LEAST_STEPS + 20, right=3)
    walk.walk(LEAST_STEPS - 1)
    assert finder.counters() == (None, None)


def test_a_picture_that_never_rests_finds_nothing() -> None:
    finder = GroundFinder(SIZE)
    Walk(finder).walk(600, right=2)
    assert finder.counters() == (None, None)


def test_a_clock_that_ticks_as_fast_as_the_view_moves_is_not_ground() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    for _ in range(8):
        walk.walk(10, right=4)  # the clock gains 4 a step too
        walk.walk(10)
    along = finder.counters()[0]
    assert along is not None
    assert along.address == PLACE


def test_a_count_that_runs_the_other_way_is_found_when_it_is_the_only_one() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    path = walk.path
    for _ in range(8):
        for right in (3,) * 10 + (0,) * 10 + (-2,) * 10 + (0,) * 10:
            before = bytearray(SIZE)
            before[BACKWARDS] = -walk.x % 256
            walk.x += right
            now = bytearray(SIZE)
            now[BACKWARDS] = -walk.x % 256
            path.watch((right, 0), bytes(before), bytes(now))
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.sign) == (BACKWARDS, -1)


def test_a_count_within_a_tile_is_not_taken_for_the_whole_way() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    for _ in range(12):
        walk.walk(20, right=1)  # the tile's count goes round every 8 steps
        walk.walk(10)
    along = finder.counters()[0]
    assert along is not None
    assert along.address == PLACE


def test_a_byte_that_counts_a_step_ahead_of_the_picture_still_keeps_step() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    path = walk.path
    shown = counted = 400
    for _ in range(10):
        for coming in (4,) * 10 + (0,) * 20 + (-4,) * 10 + (0,) * 20:
            before = bytearray(SIZE)
            before[AHEAD] = counted % 256
            moved_now = counted - shown  # the picture shows what was counted a step ago
            shown, counted = counted, counted + coming
            now = bytearray(SIZE)
            now[AHEAD] = counted % 256
            path.watch((moved_now, 0), bytes(before), bytes(now))
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.sign) == (AHEAD, 1)
    assert along.agreed == along.moving


def test_up_and_down_is_found_apart_from_left_and_right() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    for _ in range(8):
        walk.walk(10, right=3)
        walk.walk(10, down=2)
        walk.walk(10)
        walk.walk(10, down=-1)
    along, up_down = finder.counters()
    assert along is not None
    assert up_down is not None
    assert (along.address, up_down.address) == (PLACE, UPDOWN)
    assert (up_down.sign, up_down.moving, up_down.still) == (1, 160, 160)


def test_a_new_beginning_lays_the_two_paths_side_by_side_again() -> None:
    """A jump the picture could not follow (a new try, a new screen) is not held against the
    byte: the path is begun again after it."""
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    for _ in range(10):
        walk.walk(10, right=3)
        walk.walk(10)
        walk.x += 100  # the view is somewhere else, and nobody saw it go
        walk.ram = walk._ram()
        walk.path.begin()
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.agreed, along.moving) == (PLACE, 100, 100)


def test_without_a_new_beginning_a_jump_is_held_against_the_byte_only_for_a_while() -> None:
    finder = GroundFinder(SIZE)
    walk = Walk(finder)
    back_and_forth(walk, rounds=2)
    walk.x += 100  # the count jumps, the picture says it moved 3, and nobody says so
    walk.step(right=3)
    back_and_forth(walk, rounds=20)
    along = finder.counters()[0]
    assert along is not None
    assert along.address == PLACE
    assert 0.9 * along.moving <= along.agreed < along.moving


def test_copies_of_a_game_add_to_one_finding() -> None:
    finder = GroundFinder(SIZE)
    walks = [Walk(finder) for _ in range(4)]
    for walk in walks:
        back_and_forth(walk, rounds=2)
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.moving, along.still) == (PLACE, 160, 160)
    assert finder.watched == 320


def test_copies_may_watch_at_the_same_time() -> None:
    finder = GroundFinder(SIZE)
    threads = [
        threading.Thread(target=back_and_forth, args=(Walk(finder),), kwargs={"rounds": 6})
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    along = finder.counters()[0]
    assert along is not None
    assert (along.address, along.moving, along.agreed) == (PLACE, 720, 720)
    assert finder.watched == 1440


def test_memory_of_another_size_is_refused() -> None:
    finder = GroundFinder(SIZE)
    path = finder.path()
    with pytest.raises(InvalidValueError):
        path.watch((1, 0), bytes(SIZE), bytes(SIZE + 1))
    with pytest.raises(InvalidValueError):
        GroundFinder(0)


def test_a_finding_says_how_sure_it_is() -> None:
    counter = GroundCount(address=3, sign=1, moving=200, agreed=190, still=100, rested=99)
    assert "0x0003" in counter.evidence
    assert "190 of 200" in counter.evidence
    assert "99 of 100" in counter.evidence


def test_of_two_bytes_that_keep_step_the_one_that_counts_further_is_taken() -> None:
    """A view that only creeps: a count within an 8-wide tile keeps step as well as the whole
    count does, a few steps at a time. The whole count takes more values, and it is taken."""
    tile, whole = 1, 20  # the tile's count comes first in memory
    finder = GroundFinder(SIZE)
    path = finder.path()
    x = 400

    def ram() -> bytes:
        made = bytearray(SIZE)
        made[tile], made[whole] = x % 8, x % 256
        return bytes(made)

    for _ in range(40):
        path.begin()  # a few steps are watched, then none for a while
        for right in (1, 1, 1, 0, 0, 1, 1, 0, 0, 0):
            before = ram()
            x += right
            path.watch((right, 0), before, ram())
    along = finder.counters()[0]
    assert along is not None
    assert along.address == whole


# T-807: from the fresh review.


def test_a_byte_that_only_flickers_as_the_view_moves_a_little_is_not_named() -> None:
    """A path's travel that stays within LAG says nothing: any byte that changes a little on
    the moving steps and rests on the others is "in step" with it."""
    finder = GroundFinder(SIZE)
    path = finder.path()
    flicker = 0
    for step in range(20 * 4 * LEAST_STEPS):
        ram = bytearray(SIZE)
        ram[PLACE] = flicker
        before = bytes(ram)
        moved = step % 20 == 0
        if moved:
            flicker = (flicker + 1) % 4
        ram[PLACE] = flicker
        path.watch((2 if moved else 0, 0), before, bytes(ram))
    assert finder.counters() == (None, None)


# T-811: what was found in an earlier run of the app is taken up again, and held lightly.

KEPT = GroundCount(address=PLACE, sign=1, moving=5000, agreed=4900, still=9000, rested=9000)


def test_a_finder_told_of_an_earlier_find_answers_with_it_at_once() -> None:
    finder = GroundFinder(SIZE)
    assert not finder.known
    finder.recall((KEPT, None))
    assert finder.counters() == (KEPT, None)  # with what was seen then, no more and no less
    assert finder.known == (PLACE,)


def test_an_earlier_find_that_still_keeps_step_stays_and_adds_to_its_evidence() -> None:
    finder = GroundFinder(SIZE)
    finder.recall((KEPT, None))
    back_and_forth(Walk(finder))
    assert finder.counters()[0] == GroundCount(PLACE, 1, 5160, 5060, 9160, 9160)


def test_an_earlier_find_is_not_lost_over_a_few_bad_steps() -> None:
    """From the fresh review: a find at nine steps in ten was let go after 13 bad steps on
    end, and one run of watching is 16."""
    finder = GroundFinder(SIZE)
    finder.recall((GroundCount(PLACE, 1, 5000, 4500, 9000, 9000), None))
    walk = Walk(finder)
    walk.misread(32)
    along = finder.counters()[0]
    assert along is not None
    assert along.address == PLACE


def test_an_earlier_find_that_no_longer_keeps_step_is_let_go_in_a_few_hundred_steps() -> None:
    finder = GroundFinder(SIZE)
    finder.recall((GroundCount(CLOCK, -1, 5000, 5000, 9000, 9000), None))
    walk = Walk(finder)
    back_and_forth(walk, rounds=6)  # 120 steps of each kind
    # what it was held by goes with it: the right byte needs no more than its own steps
    assert finder.counters()[0] == GroundCount(PLACE, 1, 120, 120, 120, 120)
    assert finder.known == (PLACE,)


def test_an_earlier_find_let_go_with_no_other_to_take_its_place_leaves_none() -> None:
    finder = GroundFinder(SIZE)
    finder.recall((None, GroundCount(CLOCK, 1, 5000, 5000, 9000, 9000)))
    walk = Walk(finder)
    back_and_forth(walk, rounds=6)  # nothing moves up or down, and the clock never rests
    assert finder.counters()[1] is None
    assert UPDOWN not in finder.known


def test_an_earlier_find_with_little_evidence_is_held_by_no_more_than_it_had() -> None:
    finder = GroundFinder(SIZE)
    few = GroundCount(PLACE, 1, 70, 65, 80, 80)
    finder.recall((few, None))
    assert finder.counters() == (few, None)
