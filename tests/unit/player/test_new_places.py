"""T-814: ground is counted afresh when the game puts up another place. The game is made up: the
view of ``room_game`` with a door at one side, behind which another part of the room is put up
after a moment of blank picture, as games do."""

from __future__ import annotations

import numpy as np
import pytest
from room_game import HIGH, LIVES, ROOM_MAP, SIZE, START_X, VIEW_X, VIEW_Y, WIDE, Rooms

from ai_goblin_gamer.adapters import ScreenImage, StateHandle
from ai_goblin_gamer.player.practice_env import LIFE_REWARD, SPOT_EVERY, PracticeEnv
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder

STEP = 8
DOOR = START_X - 80  # ten steps to the left of the start
BLANK = 12  # frames without a picture: three steps


class Doors(Rooms):
    """Going left past DOOR blanks the picture for BLANK frames and puts the view at the next
    of ``behind``; its picture then comes up from black over ``fade`` frames. ``flash`` frames
    of plain picture may come at any time, the game going on."""

    def __init__(self, behind: tuple[int, ...] = (1807,), door: int = DOOR, fade: int = 0) -> None:
        super().__init__()
        self.behind = list(behind)
        self.door = door
        self.blank = self.flash = self.dim = 0
        self.fade = fade
        self.plain = (0, 0, 0) if fade else (90, 60, 200)
        self.kept: dict[str, tuple[int, int, int, int, list[int]]] = {}

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            if self.blank:
                self.blank -= 1
                self.frame += 1
                self.dim = 0 if self.blank else self.fade
                continue
            self.dim = max(0, self.dim - 1)
            super()._do_advance_frames(1)
            self.flash = max(0, self.flash - 1)
            if self.behind and self.x <= self.door:
                self.x, self.blank = self.behind.pop(0), BLANK
                self.shown = (self.x, self.y)
                self._count()

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        self.kept[handle.id] = (self.blank, self.flash, self.dim, self.door, self.behind[:])
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.blank, self.flash, self.dim, self.door, behind = self.kept[handle.id]
        self.behind = behind[:]

    def _do_screen(self) -> ScreenImage:
        if self.blank or self.flash:
            return ScreenImage(WIDE, HIGH, bytes(self.plain) * (WIDE * HIGH))
        screen = super()._do_screen()
        if not self.dim:
            return screen
        share = (self.fade + 1 - self.dim) / (self.fade + 1)
        pixels = (np.frombuffer(screen.pixels, np.uint8) * share).astype(np.uint8)
        return ScreenImage(WIDE, HIGH, pixels.tobytes())


def practice(game: Doors, **settings: object) -> PracticeEnv:
    game.connect()
    game.take_over()
    finder = GroundFinder(SIZE)
    seen = (5000, 5000, 5000, 5000)
    finder.recall((GroundCount(VIEW_X, 1, *seen), GroundCount(VIEW_Y, 1, *seen)))
    chosen = {"idle_steps": 10_000, "spots": False, **settings}
    env = PracticeEnv(game, ROOM_MAP, game.save_state(), ground=finder, **chosen)  # type: ignore[arg-type]
    env.reset()
    return env


def rewards(env: PracticeEnv, steps: int, *names: str) -> list[float]:
    wanted = frozenset(f"P1 {name}" for name in names)
    move = next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)
    return [env.step(move)[1] for _ in range(steps)]


def lose_a_life(env: PracticeEnv) -> float:
    """B until the try ends; what its last step was paid."""
    move = next(i for i, m in enumerate(env.moves) if {b.name for b in m} == {"P1 B"})
    while True:
        _, reward, done, _ = env.step(move)
        if done:
            return reward


def through_the_door(env: PracticeEnv) -> float:
    """Left to the door and until the place behind it is up; what was paid on the way: nine
    steps, as the tenth ends behind the door."""
    return sum(rewards(env, 10, "Left")) + sum(rewards(env, 7))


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
