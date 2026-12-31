"""A made-up game with doors, for the tests of new places (T-814, T-821): the view of
``room_game`` with a door at one side, behind which another part of the room is put up after a
moment of blank picture, as games do. No game's facts."""

from __future__ import annotations

import numpy as np
from room_game import HIGH, ROOM_MAP, SIZE, START_X, VIEW_X, VIEW_Y, WIDE, Rooms

from ai_goblin_gamer.adapters import ScreenImage, StateHandle
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder

STEP = 8
DOOR = START_X - 80  # ten steps to the left of the start
NUMBER = 0x24
BLANK = 12  # frames without a picture: three steps


class Doors(Rooms):
    """Going left past DOOR blanks the picture for BLANK frames and puts the view at the next
    of ``behind``; its picture then comes up from black over ``fade`` frames. ``flash`` frames
    of plain picture may come at any time, the game going on. NUMBER holds the first of
    ``numbers``, and the next of them behind each door (T-838)."""

    def __init__(
        self,
        behind: tuple[int, ...] = (1807,),
        door: int = DOOR,
        fade: int = 0,
        numbers: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.behind, self.numbers = list(behind), list(numbers)
        self._number()
        self.door = door
        self.blank = self.flash = self.dim = 0
        self.fade = fade
        self.plain = (0, 0, 0) if fade else (90, 60, 200)
        self.kept: dict[str, tuple[int, int, int, int, list[int], list[int]]] = {}

    def _number(self) -> None:
        if self.numbers:
            self.ram[NUMBER] = self.numbers.pop(0)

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
                self._number()

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        now = (self.blank, self.flash, self.dim, self.door)
        self.kept[handle.id] = (*now, self.behind[:], self.numbers[:])
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.blank, self.flash, self.dim, self.door, behind, numbers = self.kept[handle.id]
        self.behind, self.numbers = behind[:], numbers[:]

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
