"""T-766: Play: the lab plays the game in the EmuHawk the user watches, from what it learnt."""

from __future__ import annotations

from pathlib import Path

import pytest
from line_game import LIVES, MAP, PAD, Line, X
from room_game import ROOM_MAP, VIEW_X, Rooms
from room_game import SIZE as ROOM_SIZE

from ai_goblin_gamer.core import Button, GameId
from ai_goblin_gamer.player.found import keep_ground
from ai_goblin_gamer.player.learner import Learner
from ai_goblin_gamer.player.live_play import LivePlayer, NothingLearntError, PlayResult, replay
from ai_goblin_gamer.player.policy import Policy, PolicyError
from ai_goblin_gamer.player.practice_env import moves_for
from ai_goblin_gamer.storage.learning import LearningStore, Run
from ai_goblin_gamer.understanding.ground import GroundCount, GroundFinder

GAME = GameId("TEST", "crc32", "763a0001")
MOVES = moves_for(tuple(Button(name) for name in PAD))


class Watched(Line):
    """The game the user watches; it remembers every set of buttons held."""

    def __init__(self) -> None:
        super().__init__()
        self.pressed: list[frozenset[Button]] = []

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.pressed.append(pressed)
        super()._do_set_buttons(pressed)


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    store = LearningStore(tmp_path, GAME)
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = 10
    game.save_state_file(store.start_path)
    Learner(Policy(len(MOVES), seed=1), seed=1).save(store.checkpoint_path)
    return store


def watched() -> Watched:
    game = Watched()
    game.connect()
    return game


def player(game: Line, store: LearningStore, **settings: float) -> LivePlayer:
    return LivePlayer(game, store, MAP, **{"pace": 0.0, **settings})  # type: ignore[arg-type]


def test_it_plays_tries_until_told_to_stop_and_keeps_each_as_a_run(store: LearningStore) -> None:
    game = watched()
    result = player(game, store).play(lambda: len(store.runs()) >= 3)
    assert isinstance(result, PlayResult)
    assert result.tries == 3
    assert result.frames > 0
    runs = [run for _, run in store.runs()]
    assert len(runs) == 3
    assert all(run.hold == 4 and all(0 <= m < len(MOVES) for m in run.moves) for run in runs)
    assert result.best_progress == max(run.progress for run in runs)
    assert all(run.lost_life for run in runs)  # a life goes the first time Down is drawn


def test_every_press_is_one_of_the_learners_moves_and_nothing_is_written(
    store: LearningStore,
) -> None:
    game = watched()
    player(game, store).play(lambda: len(store.runs()) >= 2)
    assert set(game.pressed) <= set(MOVES)
    assert game.wrote is False
    assert game.history.writes == ()


def test_a_new_try_begins_at_the_starting_point(store: LearningStore) -> None:
    game = watched()
    player(game, store).play(lambda: len(store.runs()) >= 1)
    assert game.ram[LIVES] == 3  # the try ended a life down; the starting point is back
    assert game.ram[X] == 10


def test_stop_is_honoured_within_a_step(store: LearningStore) -> None:
    game = watched()
    asked = []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 2

    result = player(game, store, seed=0).play(stop)
    assert result.tries == 0
    assert store.runs() == []  # a try cut short is not kept
    steps = len(game.pressed)
    assert steps <= 8 + 2  # the idle steps that begin a try, and two steps of play


def test_it_plays_at_the_speed_the_game_runs_for_a_person(store: LearningStore) -> None:
    game = watched()
    slept: list[float] = []
    now = [100.0]

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    live = LivePlayer(game, store, MAP, sleep=sleep, clock=lambda: now[0])
    live.play(lambda: len(slept) >= 10)
    assert slept == [pytest.approx(4 / 60)] * 10


def test_a_step_that_already_took_its_time_is_not_slowed_further(store: LearningStore) -> None:
    game = watched()
    slept: list[float] = []
    now = [0.0]

    def clock() -> float:
        now[0] += 1.0  # every look at the clock is a second later
        return now[0]

    live = LivePlayer(game, store, MAP, sleep=slept.append, clock=clock)
    live.play(lambda: len(game.pressed) >= 20)
    assert slept == []


def test_with_nothing_learnt_yet_it_says_so(tmp_path: Path) -> None:
    empty = LearningStore(tmp_path, GAME)
    with pytest.raises(NothingLearntError, match="starting point"):
        player(watched(), empty).play(lambda: True)
    game = Line()
    game.connect()
    game.take_over()
    game.save_state_file(empty.start_path)
    with pytest.raises(NothingLearntError, match="learnt nothing"):
        player(watched(), empty).play(lambda: True)


def test_learning_for_another_pad_is_refused(store: LearningStore) -> None:
    Learner(Policy(3)).save(store.checkpoint_path)
    with pytest.raises(PolicyError, match="3 moves"):
        player(watched(), store).play(lambda: True)


def test_a_kept_run_plays_back_press_for_press(store: LearningStore) -> None:
    right = next(i for i, m in enumerate(MOVES) if {b.name for b in m} == {"P1 Right"})
    left = next(i for i, m in enumerate(MOVES) if {b.name for b in m} == {"P1 Left"})
    run = Run(
        moves=(0, right, right, right, left, 0), hold=4, progress=16.0, levels=0, lost_life=False
    )
    game = watched()
    done = replay(game, store, run, lambda: False, pace=0.0)
    assert done is True
    assert game.pressed == [MOVES[m] for m in run.moves]
    assert game.ram[X] == 10 + 2 * 4 * (3 - 1)
    assert game.wrote is False


def test_a_playback_can_be_stopped(store: LearningStore) -> None:
    run = Run(moves=(0,) * 50, hold=4, progress=0.0, levels=0, lost_life=False)
    game = watched()
    assert replay(game, store, run, lambda: len(game.pressed) >= 5, pace=0.0) is False
    assert len(game.pressed) == 5


def test_a_run_with_a_move_the_pad_has_not_is_refused(store: LearningStore) -> None:
    run = Run(moves=(0, 99), hold=4, progress=0.0, levels=0, lost_life=False)
    with pytest.raises(NothingLearntError, match="move"):
        replay(watched(), store, run, lambda: False, pace=0.0)


def test_two_plays_of_the_same_learning_are_not_the_same_presses(tmp_path: Path) -> None:
    """Found by the review (T-768): every Play began with the same draws, so it looked like a
    recording. Each Play draws afresh."""
    kept = []
    for name in ("one", "two"):
        store = LearningStore(tmp_path / name, GAME)
        game = Line()
        game.connect()
        game.take_over()
        game.ram[X] = 10
        game.save_state_file(store.start_path)
        Learner(Policy(len(MOVES), seed=1), seed=1).save(store.checkpoint_path)
        player(watched(), store).play(lambda s=store: len(s.runs()) >= 3)  # type: ignore[misc]
        kept.append([run.moves for _, run in store.runs()])
    assert kept[0] != kept[1]


def test_every_play_try_starts_at_the_starting_point_so_its_run_plays_back(
    store: LearningStore,
) -> None:
    """T-775 gave practice trouble spots; Play must not use them: a kept run is played back
    from the starting point, so a try begun anywhere else would play back wrong."""
    game = watched()
    starts = []
    real = game._do_load_state_file

    def loaded(path: Path) -> None:
        real(path)
        starts.append(path)

    game._do_load_state_file = loaded  # type: ignore[method-assign]
    right = next(i for i, m in enumerate(MOVES) if {b.name for b in m} == {"P1 Right"})
    down = next(i for i, m in enumerate(MOVES) if {b.name for b in m} == {"P1 Down"})

    class Walker:
        """Walks right long enough for practice to keep moments, then loses a life."""

        steps = 0

        def act(self, _seen: object) -> tuple[list[int], None, None]:
            Walker.steps += 1
            return ([down if Walker.steps % 150 == 0 else right], None, None)

    the_player = player(game, store)
    the_player._policy = lambda *_args: Walker()  # type: ignore[assignment,method-assign]
    the_player.play(lambda: len(store.runs()) >= 8)
    assert len(starts) >= 8
    assert set(game.states) == set()  # no moment was kept for a trouble spot


# --- T-805: Play goes by the ground practice found --------------------------------------------

ARROWS = ("P1 Up", "P1 Down", "P1 Left", "P1 Right", "P1 Start", "P1 Select")


def a_room_with_arrows_only(tmp_path: Path) -> tuple[Rooms, LearningStore]:
    """A made-up room whose pad has no button that scores or costs a life: only the ground
    gained can keep a try going."""
    store = LearningStore(tmp_path, GameId("TEST", "crc32", "802a0001"))
    game = Rooms(ARROWS)
    game.connect()
    game.take_over()
    game.save_state_file(store.start_path)
    moves = moves_for(tuple(Button(name) for name in ARROWS))
    Learner(Policy(len(moves), seed=1), seed=1).save(store.checkpoint_path)
    return game, store


def first_try(game: Rooms, store: LearningStore, **settings: object) -> int:
    """How many moves the first try of a Play lasted, the idle ones that begin it left out."""
    play = LivePlayer(game, store, ROOM_MAP, pace=0.0, seed=4, **settings)  # type: ignore[arg-type]
    play.play(lambda: len(store.runs()) >= 1)
    run = store.runs()[0][1]
    return len(run.moves) - next(i for i, move in enumerate(run.moves) if move)


def test_with_no_finder_a_try_that_scores_nothing_ends_after_450_moves(tmp_path: Path) -> None:
    game, store = a_room_with_arrows_only(tmp_path)
    assert 442 <= first_try(game, store) <= 450  # its first moves may be "nothing" too


def test_play_goes_by_the_ground_that_practice_found(tmp_path: Path) -> None:
    finder = GroundFinder(ROOM_SIZE)
    path = finder.path()
    teacher = Rooms(ARROWS)
    teacher.connect()
    for held in (["P1 Right"], [], ["P1 Left"], [], ["P1 Down"], [], ["P1 Up"], []) * 4:
        for _ in range(20):
            before, shown = teacher.read_memory("RAM", 0, ROOM_SIZE), teacher.shown
            teacher.set_buttons(
                frozenset(b for b in teacher.capabilities.buttons if b.name in held)
            )
            teacher.advance_frames(4)
            shift = (teacher.shown[0] - shown[0], teacher.shown[1] - shown[1])
            path.watch(shift, before, teacher.read_memory("RAM", 0, ROOM_SIZE))
    assert None not in finder.counters()
    game, store = a_room_with_arrows_only(tmp_path)
    assert first_try(game, store, ground=finder) > 460  # new ground kept the try going
    run = store.runs()[0][1]
    assert run.found is True  # and the kept run is counted by it (T-810)
    assert run.progress > 0
    assert game.wrote is False


def test_play_goes_by_the_ground_kept_from_an_earlier_run_of_the_app(tmp_path: Path) -> None:
    """T-811: Play pressed before Learn has no farm's finder to go by."""
    game, store = a_room_with_arrows_only(tmp_path)
    along, up_down = GroundCount(VIEW_X, 1, 500, 500, 500, 500), None
    keep_ground(store, (along, up_down))
    assert first_try(game, store) > 450
    assert store.runs()[0][1].found is True


def test_a_try_whose_learning_is_put_aside_meanwhile_ends_play_quietly(
    store: LearningStore,
) -> None:
    """From the fresh review of T-812: Learn pressed during a try moved the learner's file
    away under it; Play ended with a raw error, and the old learner's try was kept as the
    new one's best run."""
    asked = [0]

    def stop() -> bool:
        asked[0] += 1
        if asked[0] == 1:  # its first try has begun
            store.put_aside()
        return asked[0] > 20_000

    result = player(watched(), store).play(stop)
    assert result.tries == 0
    assert asked[0] < 20_000
    assert store.runs() == []
    assert store.best() is None
