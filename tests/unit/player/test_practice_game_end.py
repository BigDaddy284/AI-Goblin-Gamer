"""T-736 Part D (AC 5): practice counts the game ending as losing, by the sign of play. Every game
here is scripted in the test; nothing in it is any real game's."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.player.learning import (
    EPISODE_FRAMES,
    LIVES_PENALTY,
    LOST_CHECKS,
    PLAY_CHECK,
    GameEnvironment,
    practise,
)
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Role,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.starting import StartPress

GAME = GameId("TEST", "crc32", "07360005")
POS, OVER, LIVES = 0, 1, 2
END = 1000  # the frame the game ends at, whatever is done; no lives value falls
LEFT, RIGHT = Button("Left"), Button("Right")
SIGN = (("RAM", POS, "Right", "Left"),)


class Ender(EmulatorAdapter):
    """Right and Left move a position one a frame until frame ``END``: then the game is over and
    the pad moves nothing. Lives (3) never change."""

    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.ram[POS], self.ram[LIVES] = 100, 3
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8, True),), (LEFT, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if self.frame >= END:
                self.ram[OVER] = 1
            if not self.ram[OVER]:
                step = (RIGHT in self.held) - (LEFT in self.held)
                self.ram[POS] = (self.ram[POS] + step) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"e{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def notebook(*, sign: bool = True) -> Notebook:
    """Lives named (it never falls here) and, with ``sign``, the sign of play."""
    book = Notebook(GAME)
    place = {"region": "RAM", "address": LIVES, "size": 1, "order": None}
    seen = tuple(
        Evidence(
            EvidenceKind.RECORDING,
            "seen",
            frames=(Frame(k),),
            details={**place, "kind": "bounded value", "min": 1, "max": 3},
        )
        for k in (1, 2)
    )
    book.record(Finding("RAM 0x0002", "from 1 to 3", Confidence.HIGH, seen))
    named = Evidence(
        EvidenceKind.EXPERIMENT,
        "set",
        trials=2,
        details={**place, "named": "RAM 0x0002", "role": "lives"},
    )
    book.record(Finding(Role.LIVES.subject, "it is lives", Confidence.CONFIRMED, (named,)))
    if sign:
        way = PlayStart(
            Frame(0),
            (),
            (StartPress(RIGHT, Press.TAP, ("Left", "Right")),),
            Frame(40),
            20,
            20,
            opposed=SIGN,
        )
        book.record(way.to_finding())
    return book


def stepped(env: GameEnvironment, action: int) -> list[tuple[int, float, bool]]:
    """One attempt from the start, always the same action: (frame of the attempt, reward,
    done) after each step, until it ends."""
    env.reset()
    steps: list[tuple[int, float, bool]] = []
    while True:
        _, reward, done = env.step(action)
        steps.append(((len(steps) + 1) * env.action_frames, reward, done))
        if done:
            return steps


def test_ac5_the_attempt_ends_at_the_fourth_check_after_the_game_ends_with_the_penalty() -> None:
    """Updated on purpose by T-748b: the game counts as ended only when control stays away at
    ``LOST_CHECKS`` (4) checks in a row. The old name was ``..._ends_at_the_first_check_...``
    and the old lines: "the checks are at 300, 600, 900 (in play) and 1200 (not)",
    ``assert len(steps) == 1200 // env.action_frames`` and
    ``assert steps[-1] == (1200, LIVES_PENALTY, True)``."""
    game = Ender()
    game.connect()
    env = GameEnvironment(game, notebook(), start=game.save_state())
    assert env.sign == SIGN
    assert PLAY_CHECK == 300
    assert LOST_CHECKS == 4
    steps = stepped(env, 0)  # nothing held: the attempt can end only by the check
    # The game ends at frame 1000; the checks are at 300, 600, 900 (in play) and 1200, 1500,
    # 1800 and 2100 (not): it ends at the fourth of those.
    assert len(steps) == 2100 // env.action_frames
    assert steps[-1] == (2100, LIVES_PENALTY, True)
    assert all(reward == 0.0 and not done for _, reward, done in steps[:-1])
    assert env.attempts == [LIVES_PENALTY]
    assert env.ended_games == 1
    assert len(game.write_log) == 0  # nothing written


def test_ac5_with_no_play_sign_the_attempt_runs_its_frames_as_on_main() -> None:
    game = Ender()
    game.connect()
    env = GameEnvironment(game, notebook(sign=False), start=game.save_state())
    assert env.sign == ()
    steps = stepped(env, 0)
    assert len(steps) == EPISODE_FRAMES // env.action_frames
    assert steps[-1][2]
    assert env.attempts == [0.0]
    assert env.ended_games == 0
    assert game.made == 1  # only the start: no check ever saved the game


def test_ac5_the_checks_put_the_game_back_exactly() -> None:
    game = Ender()
    game.connect()
    env = GameEnvironment(game, notebook(), start=game.save_state())
    env.reset()
    for _ in range(300 // env.action_frames - 1):
        env.step(2)  # hold Right
    before = bytes(game.ram), game.frame
    env.step(2)  # frame 300: the check is made here
    assert (bytes(game.ram)[OVER], game.frame) == (before[0][OVER], before[1] + env.action_frames)
    assert game.ram[POS] == (before[0][POS] + env.action_frames) % 256


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ac5_practice_learns_on_attempts_that_end_with_the_game(seed: int) -> None:
    game = Ender()
    game.connect()
    start = game.save_state()
    # Updated on purpose by T-748b (the game is lost at the fourth check without control, at
    # 2100 frames). The old lines: ``frames=6000``, "ended there, at 1200 frames, with the
    # penalty: 6000 frames are five whole attempts" and ``assert len(practice.attempts) == 5``.
    practice = practise(game, CheatEngine(game), notebook(), start=start, frames=6300, seed=seed)
    # Every attempt that reached the end of the game ended there, at 2100 frames, with the
    # penalty: 6300 frames are three whole attempts.
    assert len(practice.attempts) == 3
    assert all(score <= LIVES_PENALTY + 1.0 for score in practice.attempts)
    assert len(game.write_log) == 0
