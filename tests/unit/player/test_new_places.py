"""T-814: ground is counted afresh when the game puts up another place. The game is made up."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

import numpy as np
import pytest
from door_game import (
    BLANK,
    DOOR,
    NUMBER,
    STEP,
    Doors,
    lose_a_life,
    practice,
    rewards,
    through_the_door,
)
from room_game import HIGH, LIVES, SCORE, START_X, START_Y, WIDE

from ai_goblin_gamer.adapters import ScreenImage, StateHandle
from ai_goblin_gamer.adapters.base import SharesStates
from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.player import search as search_module
from ai_goblin_gamer.player.practice_env import (
    ALIKE_MOST,
    LIFE_REWARD,
    PLACE_SURE,
    SPOT_EVERY,
    PracticeEnv,
)
from ai_goblin_gamer.player.search import Search


@pytest.mark.parametrize("way", ["Right", "Left"])
def test_in_a_new_place_ground_is_paid_whichever_way_it_goes(way: str) -> None:
    env = practice(Doors())
    through_the_door(env)
    before = env.progress
    assert rewards(env, 20, way) == [STEP / 8] * 20
    assert env.progress == before + 20 * STEP


def test_going_back_over_the_new_places_ground_is_not_paid_again() -> None:
    env = practice(Doors())
    through_the_door(env)
    rewards(env, 5, "Right")
    assert rewards(env, 10, "Left") == [0.0] * 5 + [0.0] * 5
    assert rewards(env, 1, "Left") == [STEP / 8]


@pytest.mark.parametrize("ahead", [40, 60, 300, 1207])
def test_the_counts_own_jump_is_never_paid(ahead: int) -> None:
    env = practice(Doors((DOOR + ahead,)))
    assert through_the_door(env) == 9 * STEP / 8
    assert env.progress == 9 * STEP


def test_a_flash_changes_nothing_and_what_the_view_moved_meanwhile_is_counted() -> None:
    game = Doors((), 0)
    env = practice(game)
    rewards(env, 5, "Down")  # 4 a step
    game.flash = 8
    assert rewards(env, 3, "Down") == [0.0, 2 * 4 / 8, 4 / 8]
    assert env.progress == 8 * 4
    assert rewards(env, 8, "Up") == [0.0] * 8  # still counted from where the try began
    assert rewards(env, 8, "Down") == [0.0] * 8
    assert rewards(env, 1, "Down") == [4 / 8]


def test_a_flash_in_a_game_whose_picture_says_little_is_no_new_place() -> None:
    class Dark(Doors):
        """All but black: too little in it to tell how far the view moved."""

        def _do_screen(self) -> ScreenImage:
            screen = super()._do_screen()
            if self.blank or self.flash:
                return screen
            pixels = np.zeros((HIGH, WIDE, 3), np.uint8)
            pixels[10:14, 10:14] = 255
            return ScreenImage(WIDE, HIGH, pixels.tobytes())

    game = Dark((), 0)
    env = practice(game)
    rewards(env, 5, "Right")
    game.flash = 8
    rewards(env, 3)
    assert rewards(env, 5, "Left") == [0.0] * 5
    assert rewards(env, 5, "Right") == [0.0] * 5
    assert rewards(env, 1, "Right") == [STEP / 8]


def test_a_second_place_that_looks_the_same_is_paid_half_and_a_third_a_third() -> None:
    game = Doors((START_X, START_X, START_X))
    env = practice(game)
    assert through_the_door(env) == 9 * STEP / 8  # the first place is the starting point's
    assert through_the_door(env) == pytest.approx(9 * STEP / 8 / 2)
    assert through_the_door(env) == pytest.approx(9 * STEP / 8 / 3)
    # how far it got is told as it is paid: going round and round makes no best run
    assert env.progress == pytest.approx(9 * STEP * (1 + 1 / 2 + 1 / 3))


@pytest.mark.parametrize("fade", [0, 8, 16, 32])
@pytest.mark.parametrize("late", [0, 1, 2, 3])
def test_other_places_that_fade_in_are_each_paid_in_full(fade: int, late: int) -> None:
    # nearly black, all of them look the same
    env = practice(Doors((1000, 1400, 1807), DOOR, fade))
    game = env._adapter
    assert isinstance(game, Doors)
    if late:
        game.advance_frames(late)
    for _ in range(3):
        game.door = game.x - 80
        rewards(env, 10, "Left")
        rewards(env, 7 + fade // 4)
        assert rewards(env, 5, "Left") == [STEP / 8] * 5


@pytest.mark.parametrize("fade", [8, 16])
def test_the_same_place_faded_out_and_in_is_the_same_place(fade: int) -> None:
    game = Doors((), 0, fade)
    env = practice(game)
    rewards(env, 5, "Right")
    game.blank = BLANK
    rewards(env, 3 + fade // 4)
    assert rewards(env, 5, "Left") == [0.0] * 5
    assert rewards(env, 5, "Right") == [0.0] * 5
    assert rewards(env, 1, "Right") == [STEP / 8]


def test_the_next_try_begins_in_the_first_place_again() -> None:
    env = practice(Doors((START_X,)), max_steps=20)
    through_the_door(env)
    rewards(env, 3)  # the try ends
    assert env.progress == 0.0
    assert rewards(env, 3, "Left") == [STEP / 8] * 3
    assert rewards(env, 6, "Right") == [0.0] * 6


def test_a_try_that_ends_while_the_picture_is_blank_leaves_nothing_to_the_next() -> None:
    env = practice(Doors((1807, 1807)), max_steps=12)
    rewards(env, 12, "Left")
    assert env.progress == 0.0
    assert rewards(env, 3, "Left") == [STEP / 8] * 3
    assert rewards(env, 6, "Right") == [0.0] * 6


def test_a_try_from_a_trouble_spot_in_a_new_place_is_counted_from_that_place() -> None:
    game = Doors((1000,))
    env = practice(game, spots=True, seed=3)
    through_the_door(env)
    rewards(env, 3 * SPOT_EVERY, "Right")
    lives = game.ram[LIVES]
    lose_a_life(env)
    assert game.ram[LIVES] == lives  # the next try began at a kept moment
    assert env.spots == 1
    assert game.x > 1000
    ahead = (game.x - 1000) // STEP
    assert rewards(env, ahead, "Left") == [0.0] * ahead
    # as far the other way is nothing new, and one step more is
    assert rewards(env, ahead + 1, "Left") == [0.0] * ahead + [STEP / 8]


def test_a_try_from_a_trouble_spot_is_paid_by_the_share_its_place_had() -> None:
    game = Doors((START_X, START_X))
    env = practice(game, spots=True, seed=3)
    through_the_door(env)
    through_the_door(env)  # to the third place that looks as the first did
    game.door = 0
    rewards(env, 3 * SPOT_EVERY, "Right")
    lose_a_life(env)
    assert env.spots == 1
    ahead = 0
    while not (paid := rewards(env, 1, "Right")[0]):
        ahead += 1
    assert ahead < SPOT_EVERY
    assert paid == pytest.approx(STEP / 8 / 3)


def spot_while(game: Doors, env: PracticeEnv, plain: str) -> None:
    """A trouble spot kept while the picture is plain, and the next try begun at it."""
    rewards(env, SPOT_EVERY - 1, "Right")
    if plain == "flash":
        game.flash = 10
    else:
        game.x, game.blank = 1807, BLANK
        game.shown = (game.x, game.y)
        game._count()
    rewards(env, 1, "Right")  # the moment is kept
    rewards(env, SPOT_EVERY - 1, "Right")
    rewards(env, 12, "Right")
    lose_a_life(env)
    assert env.spots == 1


def test_a_spot_kept_in_a_flash_is_still_in_the_same_place() -> None:
    game = Doors((), 0)
    env = practice(game, spots=True, seed=3)
    spot_while(game, env, "flash")
    rewards(env, 4)
    assert rewards(env, SPOT_EVERY - 2, "Left") == [0.0] * (SPOT_EVERY - 2)


@pytest.mark.parametrize("fade", [0, 16])
def test_a_spot_kept_while_a_place_is_put_up_begins_in_the_new_place(fade: int) -> None:
    game = Doors((), 0, fade)
    env = practice(game, spots=True, seed=3)
    spot_while(game, env, "door")
    rewards(env, 7 + fade // 4)
    assert rewards(env, 5, "Left") == [STEP / 8] * 5


def test_no_ground_is_paid_as_a_life_goes_and_nothing_is_written() -> None:
    game = Doors()
    env = practice(game)
    through_the_door(env)
    reward = lose_a_life(env)
    assert reward == LIFE_REWARD
    assert game.wrote is False


def test_a_game_with_a_picture_that_is_plain_from_the_start_is_counted_when_it_shows() -> None:
    game = Doors((), 0)
    game.flash = 10_000
    env = practice(game)
    rewards(env, 5, "Right")
    game.flash = 0
    rewards(env, 4)
    assert rewards(env, 5, "Right") == [STEP / 8] * 5


def test_the_made_up_game_blanks_its_picture_and_its_door_leads_elsewhere() -> None:
    game = Doors()
    game.connect()
    game.x = DOOR + 2
    game.set_buttons(frozenset(b for b in game.capabilities.buttons if b.name == "P1 Left"))
    game.advance_frames(4)
    assert len(np.unique(np.frombuffer(game.screen().pixels, np.uint8).reshape(-1, 3), axis=0)) == 1
    assert game.x == 1807


# T-838: a later floor that begins like an earlier one is told from a door back.


def floors(*numbers: int) -> tuple[PracticeEnv, Doors]:
    """Places that all begin with the same picture, each with its number."""
    game = Doors((START_X,) * (len(numbers) - 1), numbers=numbers)
    return practice(game), game


def placed(env: PracticeEnv, times: int) -> list[tuple[int, float]]:
    """Through so many doors: how many places further each led, and the share it is paid by."""
    found = []
    for _ in range(times):
        through_the_door(env)
        found.append((env._here.passed, env._here.share))
    return found


def test_a_floor_that_looks_like_an_earlier_one_is_further_on_if_the_game_counts_them() -> None:
    env, _ = floors(4, 5, 6, 7)
    # the first rise may be anything's
    assert placed(env, 3) == [(0, 1 / 2), (1, 1.0), (2, 1.0)]
    assert rewards(env, 3, "Left") == [STEP / 8] * 3


@pytest.mark.parametrize(
    "numbers",
    [
        (4, 5, 4, 5, 4),  # in and out of a door
        (4, 5, 5, 5, 5),  # it went up once, and that was all
        (4, 5, 7, 8, 9),  # up by more
        (4, 4, 4, 4, 5),
        (254, 255, 0, 1, 2),  # and round
    ],
)
def test_without_a_count_of_the_floors_it_is_the_place_it_looks_like(
    numbers: tuple[int, ...],
) -> None:
    env, _ = floors(*numbers)
    assert placed(env, 4) == [(0, 1 / 2), (0, 1 / 3), (0, 1 / 4), (0, 1 / 5)]


def test_a_count_may_stand_still_from_one_place_to_the_next() -> None:
    env, _ = floors(4, 5, 5, 6)
    assert [further for further, _ in placed(env, 3)] == [0, 0, 1]


@pytest.mark.parametrize("after", [0, 1, PLACE_SURE - 1, PLACE_SURE, 3 * PLACE_SURE])
@pytest.mark.parametrize("back", [False, True])
def test_what_changes_while_a_place_shows_does_not_count_the_floors(after: int, back: bool) -> None:
    env, game = floors(4, 5, 5)
    through_the_door(env)
    rewards(env, after)
    game.ram[NUMBER] = 6  # points, or things picked up: the search would do it in every place
    rewards(env, 1)
    if back:
        game.ram[NUMBER] = 5
        game.numbers = [6]
    else:
        game.numbers = [6]
    assert placed(env, 1) == [(0, 1 / 3)]


def test_a_count_of_the_doors_gone_through_is_no_way_on_for_ever() -> None:
    env, _ = floors(*range(4, 4 + ALIKE_MOST + 4))
    found = placed(env, ALIKE_MOST + 3)
    assert max(further for further, _ in found) == ALIKE_MOST
    assert [share for _, share in found[-2:]] == [1 / 2, 1 / 3]


class Shared(Doors, SharesStates):
    """Its save states can go to another copy."""

    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
        return pickle.dumps((self.states[handle.id], self.kept[handle.id])), Frame(self.frame)

    def _do_take_state(self, content: bytes, frame: Frame) -> StateHandle:
        handle = self._do_save_state()
        self.states[handle.id], self.kept[handle.id] = pickle.loads(content)
        return handle


def test_the_count_goes_with_a_moment_to_another_copy() -> None:
    env, other = (practice(Shared((START_X,) * 2, numbers=(4, 5, 6))) for _ in range(2))
    through_the_door(env)
    other.go_to(pickle.loads(pickle.dumps(env.moment())))  # as it goes to another program
    assert placed(other, 1) == [(1, 1.0)]


def test_a_search_goes_round_by_a_door_for_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Points can be gathered in each round, and their digits are bytes that go up by one."""

    class Scored(Shared):
        """Behind the door it always begins with the same picture, and stands for a moment."""

        waits = 0
        wait_of: ClassVar[dict[str, int]] = {}

        def _do_advance_frames(self, count: int) -> None:
            for _ in range(count):
                if self.blank:
                    self.y, self.waits = START_Y, 20
                    self.shown = (self.x, self.y)
                    self._count()
                held = self.held
                if not self.blank and self.waits:
                    self.waits, self.held = self.waits - 1, frozenset()
                super()._do_advance_frames(1)
                self.held = held
            points = int.from_bytes(self.ram[SCORE : SCORE + 2], "little")
            self.ram[NUMBER], self.ram[NUMBER + 1] = points // 1000 % 10, points // 10000

        def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
            content, frame = super()._do_give_state(handle)
            return pickle.dumps((content, self.waits)), frame

        def _do_take_state(self, content: bytes, frame: Frame) -> StateHandle:
            inner, waits = pickle.loads(content)
            handle = super()._do_take_state(inner, frame)
            self.wait_of[handle.id] = waits
            return handle

        def _do_load_state(self, handle: StateHandle) -> None:
            super()._do_load_state(handle)
            self.waits = self.wait_of.get(handle.id, 0)

    monkeypatch.setattr(search_module, "TRIES", 24)
    env = practice(Scored((START_X,) * 400))
    env.reset(at_start=True, idle=0)
    names = {"P1 Left"}
    left = next(i for i, m in enumerate(env.moves) if {b.name for b in m} == names)
    search = Search([env.moment()], seed=1)
    with ThreadPoolExecutor(1) as pool:
        for _ in range(12):
            search.round([env], lambda seen, heat: left, pool)
    assert len(search.best.moment.moves) > 20
    assert max(reached.moment.passed for reached in search.now) == 0


def test_the_count_goes_with_a_try_that_begins_at_a_kept_moment() -> None:
    game = Doors((START_X,) * 2, numbers=(4, 5, 6))
    env = practice(game, spots=True, seed=3)
    through_the_door(env)
    rewards(env, 3 * SPOT_EVERY, "Right")
    lose_a_life(env)
    assert env.spots == 1
    while game.behind:
        rewards(env, 1, "Left")
    rewards(env, 7)
    assert (env._here.passed, env._here.share) == (1, 1.0)


def test_every_try_counts_the_floors_anew() -> None:
    game = Doors((START_X,) * 2, numbers=(4, 5, 6))
    env = practice(game, max_steps=40)
    assert placed(env, 2)[-1] == (1, 1.0)
    rewards(env, 6)  # the try ends
    assert placed(env, 2) == [(0, 1 / 2), (1, 1.0)]
