"""T-765: the practice farm: several copies of the game practising at once for one learner.
The copies here are a made-up game (``line_game``)."""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from line_game import MAP, PAD, Line, X
from room_game import ROOM_MAP

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, ScreenImage
from ai_goblin_gamer.core import AdapterError, Button, GameId, InvalidValueError, StorageError
from ai_goblin_gamer.player.farm import Farm, FarmError, copies_for, rest_seconds
from ai_goblin_gamer.storage.learning import LearningStore

GAME = GameId("TEST", "crc32", "763a0001")
ROLLOUT, HOLD = 8, 4


GB = 1 << 30


class Copies:
    """Makes the farm's copies and remembers them."""

    def __init__(self, line: type[Line] = Line, broken: frozenset[int] = frozenset()) -> None:
        self.made: list[tuple[int, Line]] = []
        self.line = line
        self.broken = broken

    def __call__(self, index: int) -> Line:
        if index in self.broken:
            raise AdapterError(f"copy {index} would not start")
        game = self.line()
        game.connect()
        self.made.append((index, game))
        return game

    def of(self, index: int) -> list[Line]:
        return [game for i, game in self.made if i == index]


_BREAKING = threading.Lock()


class Brittle(Line):
    """A copy whose emulator is closed after 100 frames of work, the first time only."""

    broke = False
    worked = 0

    def _do_advance_frames(self, count: int) -> None:
        self.worked += count
        # was: checked and set without a lock; two copies at work side by side (T-781) could
        # both see it unbroken and both break
        with _BREAKING:
            breaks = self.worked > 100 and not Brittle.broke
            Brittle.broke = Brittle.broke or breaks
        if breaks:
            raise AdapterError("lost the emulator")
        super()._do_advance_frames(count)


@pytest.fixture
def store(tmp_path: Path) -> LearningStore:
    store = LearningStore(tmp_path, GAME)
    game = Line()
    game.connect()
    game.take_over()
    game.ram[X] = 10
    game.save_state_file(store.start_path)
    return store


_MADE: list[Farm] = []


def farm_of(store: LearningStore, copies: Copies, count: int = 2, **settings: object) -> Farm:
    chosen = {
        "rollout": ROLLOUT,
        "hold": HOLD,
        "checkpoint_seconds": 0.0,
        "max_steps": 5,
        "free_memory": lambda: 64 * GB,  # whatever this computer has (T-793)
        **settings,
    }
    farm = Farm(copies, count, store, MAP, **chosen)  # type: ignore[arg-type]
    _MADE.append(farm)
    return farm


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    """A test that fails half way must not leave its farm running."""
    yield
    while _MADE:
        _MADE.pop().stop()


def wait_for(what: Callable[[], bool], seconds: float = 120.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


def test_frames_are_counted_exactly_and_the_learning_is_saved_at_the_stop(
    store: LearningStore,
) -> None:
    copies = Copies()
    farm = farm_of(store, copies)
    assert farm.status().state == "stopped"
    farm.start()
    wait_for(lambda: farm.status().frames >= 3 * ROLLOUT * 2 * HOLD)
    farm.stop()
    status = farm.status()
    assert status.state == "stopped"
    assert status.frames == farm.updates * ROLLOUT * 2 * HOLD
    assert status.copies == 0
    assert store.checkpoint_path.is_file()
    assert all(not game.is_connected for _, game in copies.made)
    assert [index for index, _ in copies.made] == [0, 1]


def test_the_curve_gets_a_point_at_each_checkpoint(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: len(store.curve()) >= 2)
    farm.stop()
    curve = store.curve()
    assert [p.frames for p in curve] == sorted({p.frames for p in curve})
    assert all(p.frames % (ROLLOUT * 2 * HOLD) == 0 and 0 <= p.cleared <= 1 for p in curve)
    assert farm.status().last_point == curve[-1]
    assert farm.status().attempts > 0


def test_pause_stops_the_stepping_and_resume_carries_on(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies)
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    at = [game.frame for _, game in copies.made], farm.status().frames
    time.sleep(0.3)
    assert ([game.frame for _, game in copies.made], farm.status().frames) == at
    farm.resume()
    wait_for(lambda: farm.status().frames > at[1])
    assert farm.status().state == "learning"
    farm.stop()


def test_a_copy_that_dies_is_started_again_and_the_others_carry_on(store: LearningStore) -> None:
    Brittle.broke = False
    copies = Copies(Brittle)
    farm = farm_of(store, copies)
    farm.start()
    wait_for(lambda: Brittle.broke and farm.status().frames >= 4 * ROLLOUT * 2 * HOLD)
    status = farm.status()
    farm.stop()
    assert status.copies == 2
    assert len(copies.made) == 3  # one copy was made a second time
    assert "started again" in status.message
    assert status.state == "learning"


def test_a_copy_that_will_not_start_is_left_out_and_said(store: LearningStore) -> None:
    farm = farm_of(store, Copies(broken=frozenset({1})))
    farm.start()
    wait_for(lambda: farm.status().frames >= 2 * ROLLOUT * HOLD)
    status = farm.status()
    farm.stop()
    assert status.copies == 1
    assert "1 of 2" in status.message


def test_with_no_copy_at_all_the_farm_says_so_and_keeps_trying(store: LearningStore) -> None:
    copies = Copies(broken=frozenset({0}))
    farm = farm_of(store, copies, count=1, retry_seconds=0.01)
    farm.start()
    wait_for(lambda: "no copy" in farm.status().message)
    assert farm.status().state == "learning"
    copies.broken = frozenset()
    wait_for(lambda: farm.status().frames > 0)
    farm.stop()


def test_a_new_farm_carries_on_from_the_saved_learning(store: LearningStore) -> None:
    first = farm_of(store, Copies())
    first.start()
    wait_for(lambda: first.status().frames >= 2 * ROLLOUT * 2 * HOLD)
    first.stop()
    done, updates, points = first.status().frames, first.updates, store.curve()
    second = farm_of(store, Copies())
    assert second.status().frames == 0
    second.start()
    wait_for(lambda: second.status().frames > done)
    second.stop()
    assert second.updates > updates
    assert store.curve()[: len(points)] == points
    assert second.status().seconds >= first.status().seconds


def test_a_half_written_save_is_ignored(store: LearningStore) -> None:
    (store.root / "learning.pt.tmp").write_bytes(b"cut off")
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    farm.stop()
    assert farm.status().message == ""


def test_learning_that_cannot_be_read_is_put_aside_not_lost(store: LearningStore) -> None:
    store.checkpoint_path.write_bytes(b"not a learner's file")
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    message = farm.status().message
    farm.stop()
    assert "put aside" in message
    assert (store.root / "learning.unreadable.pt").read_bytes() == b"not a learner's file"
    assert store.checkpoint_path.stat().st_size > 1000


def test_more_or_fewer_copies_can_be_asked_for_while_it_runs(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies, count=1)
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    farm.set_copies(3)
    wait_for(lambda: farm.status().copies == 3)
    farm.set_copies(2)
    wait_for(lambda: farm.status().copies == 2)
    gone = copies.of(2)[0]
    wait_for(lambda: not gone.is_connected)
    farm.stop()
    assert sorted({index for index, _ in copies.made}) == [0, 1, 2]


def test_the_picture_is_of_a_copy_at_work(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    assert farm.picture() is None
    farm.start()
    wait_for(lambda: farm.picture() is not None)
    picture = farm.picture()
    farm.stop()
    assert isinstance(picture, ScreenImage)
    assert (picture.width, picture.height) == (16, 12)


def test_no_copy_ever_has_its_memory_written(store: LearningStore) -> None:
    copies = Copies()
    farm = farm_of(store, copies)
    farm.start()
    wait_for(lambda: farm.status().frames >= 3 * ROLLOUT * 2 * HOLD)
    farm.stop()
    assert all(game.wrote is False for _, game in copies.made)


def test_without_a_starting_point_the_farm_will_not_start(tmp_path: Path) -> None:
    farm = farm_of(LearningStore(tmp_path, GAME), Copies())
    with pytest.raises(FarmError, match="starting point"):
        farm.start()
    assert farm.status().state == "stopped"


def test_starting_twice_is_refused_and_stopping_twice_is_fine(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    farm.start()
    with pytest.raises(FarmError, match="already"):
        farm.start()
    farm.stop()
    farm.stop()


def test_a_farm_that_was_stopped_can_be_started_again(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().frames > 0)
    farm.stop()
    done = farm.status().frames
    farm.start()
    wait_for(lambda: farm.status().frames > done)
    farm.stop()


@pytest.mark.parametrize(
    "settings",
    [
        {"count": 0},
        {"count": True},
        {"rollout": 0},
        {"rest": 1.0},
        {"rest": -0.1},
        {"checkpoint_seconds": -1.0},
    ],
)
def test_settings_that_make_no_sense_are_refused(
    store: LearningStore, settings: dict[str, Any]
) -> None:
    with pytest.raises(InvalidValueError):
        farm_of(store, Copies(), **settings)


def test_asking_for_no_copies_is_refused(store: LearningStore) -> None:
    farm = farm_of(store, Copies())
    for bad in (0, -1, True, 1.5):
        with pytest.raises(InvalidValueError):
            farm.set_copies(bad)  # type: ignore[arg-type]


def test_how_many_copies_each_way_of_working_runs() -> None:
    assert copies_for("pc", 16) == 2
    assert copies_for("pc", 2) == 2
    # was: at most 18 (T-793); 18 were no faster than 12 on the user's PC (T-800)
    assert [copies_for("away", cpus) for cpus in (1, 4, 8, 14, 20, 32)] == [2, 2, 6, 12, 12, 12]
    with pytest.raises(InvalidValueError):
        copies_for("asleep", 8)


def test_resting_half_the_time_rests_as_long_as_it_worked() -> None:
    assert rest_seconds(3.0, 0.5) == pytest.approx(3.0)
    assert rest_seconds(3.0, 0.0) == 0.0
    assert rest_seconds(3.0, 0.25) == pytest.approx(1.0)


# --- the whole loop learns (T-768) ----------------------------------------------------------


class Walk(Line):
    """The line with only left and right working, so walking right is all there is to learn."""

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        super()._do_set_buttons(
            frozenset(b for b in pressed if b.name.split()[-1] in ("Left", "Right"))
        )


def test_the_farm_learns_to_walk_the_line(store: LearningStore) -> None:
    """Pictures in, moves out, the map's reward, the learner's updates: put together, tries
    get further. A random player gets nowhere much (left undoes right)."""
    farm = farm_of(store, Copies(Walk), count=4, rollout=32, max_steps=20, seed=3)
    farm.start()
    wait_for(lambda: farm.updates >= 45, seconds=900.0)  # slow when the machine is busy
    farm.stop()
    curve = store.curve()
    early = sum(p.progress for p in curve[:3]) / 3
    late = sum(p.progress for p in curve[-5:]) / 5
    furthest = 20 * HOLD * 2  # every step walking right
    assert early < furthest / 2, early
    assert late > furthest * 0.75, (early, late)


# --- found by the review of stage 1 (T-768) -------------------------------------------------


def test_a_copy_the_farm_lets_go_of_is_closed_for_good(store: LearningStore) -> None:
    """Disconnecting alone leaves the emulator running by itself: its program is ended too."""
    closed: list[int] = []
    farm = farm_of(store, Copies(), count=3, close_copy=closed.append)
    farm.start()
    wait_for(lambda: farm.status().copies == 3)
    farm.set_copies(1)
    wait_for(lambda: farm.status().copies == 1)
    assert sorted(closed) == [1, 2]
    farm.stop()
    assert sorted(closed) == [0, 1, 2]


def test_a_copy_that_died_is_closed_before_it_is_started_again(store: LearningStore) -> None:
    Brittle.broke = False
    closed: list[int] = []
    farm = farm_of(store, Copies(Brittle), close_copy=closed.append)
    farm.start()
    wait_for(lambda: Brittle.broke and farm.status().frames >= 4 * ROLLOUT * 2 * HOLD)
    assert len(closed) == 1
    farm.stop()


class Timed(Line):
    """A copy that remembers the speed it was asked to run at."""

    speeds: list[int] = []  # noqa: RUF012 - one list for every copy, on purpose

    def _do_set_speed(self, percent: int) -> None:
        Timed.speeds.append(percent)


def test_every_copy_runs_as_fast_as_the_emulator_can(store: LearningStore) -> None:
    Timed.speeds = []
    farm = farm_of(store, Copies(Timed))
    farm.start()
    wait_for(lambda: farm.status().copies == 2)
    farm.stop()
    assert Timed.speeds == [MAX_SPEED_PERCENT, MAX_SPEED_PERCENT]


def test_a_save_that_fails_is_said_and_learning_carries_on(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program holding the file for a moment (Windows) must not end days of learning."""
    from ai_goblin_gamer.player.learner import Learner  # noqa: PLC0415
    from ai_goblin_gamer.player.policy import PolicyError  # noqa: PLC0415

    real, failures = Learner.save, [0]

    def sometimes(self: Learner, path: Path, extra: dict[str, Any] | None = None) -> None:
        if failures[0] < 2:
            failures[0] += 1
            raise PolicyError("the file is in use")
        real(self, path, extra)

    monkeypatch.setattr(Learner, "save", sometimes)
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: failures[0] == 1)
    assert "could not be saved" in farm.status().message or failures[0] == 2
    wait_for(lambda: store.checkpoint_path.is_file() and len(store.curve()) >= 1)
    # was: the message was read straight away. The file is on disk a moment before the farm
    # drops its note, and a busy Windows runner read it in between (CI, 20 December 2026).
    wait_for(lambda: "could not be saved" not in farm.status().message)
    status = farm.status()
    assert status.state == "learning"
    assert "could not be saved" not in status.message
    farm.stop()


def test_each_save_writes_where_the_time_went_in_the_log(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    """The user's PC (20 December 2026) used a sixth of its graphics card: the log must say
    whether the time goes on choosing moves, on the games, or on learning."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().frames >= 3 * ROLLOUT * 2 * HOLD)
    farm.stop()
    lines = [r.getMessage() for r in caplog.records if "frames a second" in r.getMessage()]
    assert lines
    found = re.fullmatch(
        r"Practice pace: (\d+) frames a second with 2 copies: "
        r"choosing moves (\d+)%, the games (\d+)%, learning (\d+)%\.",
        lines[-1],
    )
    assert found, lines[-1]
    assert int(found.group(1)) > 0
    assert 98 <= sum(int(found.group(n)) for n in (2, 3, 4)) <= 102


def _notes(store: LearningStore, caplog: pytest.LogCaptureFixture, note: object) -> list[str]:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(store, Copies(), pc_note=note)
    farm.start()
    wait_for(lambda: farm.status().frames >= 3 * ROLLOUT * 2 * HOLD)
    farm.stop()
    assert "stopped" not in farm.status().message
    return [r.getMessage() for r in caplog.records]


def test_the_pcs_speed_is_written_beside_the_pace(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    # T-819: the user's practice ran at half speed for a night, and the log couldn't say why.
    said = _notes(store, caplog, lambda: "This PC: last used 9 minutes ago.")
    paces = [k for k, line in enumerate(said) if line.startswith("Practice pace")]
    assert paces
    assert all(said[k + 1] == "This PC: last used 9 minutes ago." for k in paces)


def test_no_line_where_the_pc_does_not_tell(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    said = _notes(store, caplog, lambda: "")
    assert any(line.startswith("Practice pace") for line in said)
    assert all(line and not line.startswith("This PC") for line in said)


def test_each_save_writes_the_size_of_the_learning_steps_in_the_log(
    store: LearningStore, caplog: pytest.LogCaptureFixture
) -> None:
    # T-798: so that the user's log says whether the steps find their size on a real game.
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer.player.farm")
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().frames >= 3 * ROLLOUT * 2 * HOLD)
    farm.stop()
    lines = [r.getMessage() for r in caplog.records if "Learning steps" in r.getMessage()]
    assert lines
    for line in lines:
        found = re.fullmatch(
            r"Learning steps: (\d+) since the last save; each moved the play by about "
            r"(\d+\.\d{4}) \(the aim is 0\.01\); their size is now (\d\.\de-\d\d)\.",
            line,
        )
        assert found, line
        assert int(found[1]) >= 1


# --- T-776: only tries from the starting point count (the user: "prove to it's self it can
# make it to the end in 1 go") --------------------------------------------------------------

from ai_goblin_gamer.player.farm import point_of  # noqa: E402
from ai_goblin_gamer.player.practice_env import Attempt  # noqa: E402


def tried(levels: int, progress: float = 10.0, *, from_start: bool = True) -> Attempt:
    return Attempt(progress, 0.0, 50, levels, lost_life=True, from_start=from_start)


def test_a_curve_point_counts_only_tries_from_the_starting_point() -> None:
    tries = [tried(0, 10.0), tried(1, 30.0), tried(5, 999.0, from_start=False)]
    point = point_of(100, 2.0, tries, MAP, ())
    assert point is not None
    assert point.progress == 20.0
    assert point.cleared == 0.5
    assert point.by_level == (0.5,)


def test_a_curve_point_keeps_the_share_that_cleared_at_least_each_level() -> None:
    point = point_of(100, 2.0, [tried(0), tried(1), tried(2), tried(2)], MAP, ())
    assert point is not None
    assert point.by_level == (0.75, 0.5)
    assert point.cleared == 0.75


def test_with_no_try_from_the_start_there_is_no_point() -> None:
    assert point_of(100, 2.0, [tried(3, from_start=False)], MAP, ()) is None
    assert point_of(100, 2.0, [], MAP, ()) is None


# T-810: by how far the tries got, once the lab has found the ground of the game.


BY = (0x08,)  # the byte these made-up tries were counted by


def by_ground(progress: float, score: float, *, found: bool = True) -> Attempt:
    return Attempt(progress, score, 50, 0, lost_life=True, ground=BY if found else ())


def test_a_curve_point_goes_by_distance_once_the_ground_is_found() -> None:
    tries = [by_ground(0.0, 900.0, found=False), by_ground(40.0, 10.0), by_ground(60.0, 0.0)]
    # a try begun before the find may end after those begun with it
    for order in (tries, tries[::-1]):
        point = point_of(100, 2.0, order, ROOM_MAP, BY)
        assert point is not None
        assert (point.progress, point.found) == (50.0, True)


def test_a_curve_point_goes_by_points_until_the_ground_is_found() -> None:
    tries = [by_ground(0.0, 900.0, found=False), by_ground(0.0, 100.0, found=False)]
    point = point_of(100, 2.0, tries, ROOM_MAP, BY)
    assert point is not None
    assert (point.progress, point.found) == (500.0, False)


def test_a_curve_point_goes_by_points_again_when_the_find_was_let_go() -> None:
    point = point_of(100, 2.0, [by_ground(40.0, 10.0), by_ground(60.0, 0.0)], ROOM_MAP, ())
    assert point is not None
    assert (point.progress, point.found) == (5.0, False)


def test_a_curve_point_by_distance_still_counts_the_levels_of_every_try() -> None:
    tries = [replace(by_ground(0.0, 9.0, found=False), levels=1), by_ground(60.0, 0.0)]
    point = point_of(100, 2.0, tries, ROOM_MAP, BY)
    assert point is not None
    assert point.by_level == (0.5,)


# --- T-781: copies don't wait for each other at every step (the user's PC, 20 December 2026:
# "the games 93%" of the time, a step lasting as long as the slowest of 12 copies) -----------


class Wobbly(Line):
    """A copy whose step is slow half the time, at random, its own random."""

    SLOW = 0.1  # long beside the time a step takes on a busy machine
    made = 0

    def __init__(self) -> None:
        # no Down on its pad: no life is lost, so no try ends (and no extra idle steps begin
        # one) within the rollouts measured
        super().__init__(pad=tuple(name for name in PAD if name != "P1 Down"))
        Wobbly.made += 1
        self.draws = random.Random(Wobbly.made)

    def _do_advance_frames(self, count: int) -> None:
        if self.draws.random() < 0.5:
            time.sleep(Wobbly.SLOW)
        super()._do_advance_frames(count)


def test_a_copy_takes_its_next_step_without_waiting_for_the_slowest(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_goblin_gamer.player.learner import Learner  # noqa: PLC0415

    real, spans = Learner.update, []

    def timed(self: Learner, rollout: Any) -> Any:
        began = time.monotonic()
        try:
            return real(self, rollout)
        finally:
            spans.append((began, time.monotonic()))

    monkeypatch.setattr(Learner, "update", timed)
    steps = 30
    farm = farm_of(store, Copies(Wobbly), count=4, rollout=steps, max_steps=10_000)
    farm.start()
    wait_for(lambda: len(spans) >= 5)
    farm.stop()
    gathering = [spans[k][0] - spans[k - 1][1] for k in range(2, 5)]
    # In step with each other, a step is slow unless all four copies are quick (15 of 16
    # steps): about 2.8 s. Each on its own: about half its steps, a little more for the
    # unluckiest of the four: about 1.8 s.
    assert min(gathering) < 0.8 * steps * Wobbly.SLOW, gathering


def test_the_copies_moves_are_chosen_together(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-783, the user's log with 0.2.0rc5: "choosing moves" 24 to 36% of the time, twelve
    copies asking the policy one at a time. Copies waiting at the same moment are answered
    in one call."""
    from ai_goblin_gamer.player.policy import Policy  # noqa: PLC0415

    real, sizes = Policy.act, []

    def slow_act(self: Policy, pictures: Any, **options: Any) -> Any:
        sizes.append(len(pictures))
        time.sleep(0.02)  # long enough for the others to be waiting by now
        return real(self, pictures, **options)

    monkeypatch.setattr(Policy, "act", slow_act)
    farm = farm_of(store, Copies(), count=4, rollout=10, max_steps=10_000)
    farm.start()
    wait_for(lambda: farm.updates >= 2)
    farm.stop()
    # Copies that ask while a call is running are answered together by the next one (the
    # lab does not hold a copy back to wait for others: on our stand that cost 8%).
    assert max(sizes) >= 3, sizes
    assert sum(sizes) / len(sizes) >= 1.8, sizes


def test_a_policy_that_breaks_while_choosing_for_several_copies_stops_the_farm_cleanly(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-783: when one call answers for several copies and breaks, every copy waiting on it
    # hears so (none is left waiting for ever), and the farm reports the failure.
    from ai_goblin_gamer.player.policy import Policy  # noqa: PLC0415

    calls: list[int] = []

    def broken_act(self: Policy, pictures: Any, **options: Any) -> Any:
        calls.append(len(pictures))
        time.sleep(0.01)
        raise RuntimeError("the policy broke")

    monkeypatch.setattr(Policy, "act", broken_act)
    farm = farm_of(store, Copies(), count=4, rollout=10, max_steps=10_000)
    farm.start()
    wait_for(lambda: farm.status().state == "failed", seconds=30)
    assert calls, "the policy was never asked"
    assert "the policy broke" in farm.status().message


def test_every_copy_waiting_on_a_broken_choice_hears_the_policys_own_error() -> None:
    # T-783: the copies answered by one broken call each get the policy's error, not a
    # puzzling one of their own.
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from ai_goblin_gamer.player.farm import _Chooser  # noqa: PLC0415

    class Broken:
        def act(self, pictures: Any) -> Any:
            time.sleep(0.05)
            raise RuntimeError("the policy broke")

    chooser = _Chooser(Broken(), 3)  # type: ignore[arg-type]
    chooser.GATHER_WAIT = 0.2

    def ask(_: int) -> str:
        try:
            chooser.choose(np.zeros((12, 84, 84), dtype=np.uint8))
        except Exception as error:
            return str(error)
        return "answered"

    with ThreadPoolExecutor(3) as pool:
        heard = list(pool.map(ask, range(3)))
    assert heard == ["the policy broke"] * 3


def test_a_dropped_rollout_leaves_no_half_tries_in_the_memory(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-786 review: a copy that fails is started again and the rollout is dropped; the
    # memory's unfinished tries must not be joined to the steps that come after.
    from ai_goblin_gamer.player.self_imitation import Memory  # noqa: PLC0415

    dropped: list[int] = []
    real = Memory.drop_open

    def drop_open(self: Memory) -> None:
        dropped.append(1)
        real(self)

    monkeypatch.setattr(Memory, "drop_open", drop_open)
    Brittle.broke = False
    farm = farm_of(store, Copies(Brittle))
    farm.start()
    wait_for(lambda: Brittle.broke and farm.status().frames >= 4 * ROLLOUT * 2 * HOLD)
    farm.stop()
    assert dropped


def test_a_copy_that_asks_with_heat_is_answered_with_heat_and_the_others_without() -> None:
    # T-789: each copy says how adventurously its try chooses; the one call for all the
    # waiting copies carries each one's heat. With nobody heated the policy is asked as before.
    from ai_goblin_gamer.player.farm import _Chooser  # noqa: PLC0415

    asked: list[Any] = []

    class Quiet:
        def act(self, pictures: Any, **options: Any) -> Any:
            asked.append(options.get("heat"))
            n = len(pictures)
            return np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32)

    chooser = _Chooser(Quiet(), 1)  # type: ignore[arg-type]
    picture = np.zeros((12, 84, 84), dtype=np.uint8)
    chooser.choose(picture)
    chooser.choose(picture, 2.0)
    assert asked[0] is None
    assert list(asked[1]) == [2.0]


def test_copies_are_added_only_while_memory_is_left(store: LearningStore) -> None:
    # T-793: a copy more on a processor with room, but never so many that the user's
    # computer runs short of memory. Here each copy takes 1 GB of the 8 that are free.
    copies = Copies()
    farm = farm_of(store, copies, count=9, free_memory=lambda: 8 * GB - len(copies.made) * GB)
    farm.start()
    wait_for(lambda: farm.updates >= 2)
    status = farm.status()
    farm.stop()
    assert status.copies == 4  # the 5th would have begun with 4 GB left, under MEMORY_LEFT
    assert len(copies.made) == 4  # and it is not tried over and over
    assert status.message == "More copies would leave too little memory free."


def test_a_copy_that_fails_is_not_opened_again_while_memory_is_short(
    store: LearningStore,
) -> None:
    # T-793 review: an emulator that dies for want of memory must not be started straight
    # back into the shortage (each death also throws the rollout away).
    Brittle.broke = False
    short = [True]
    copies = Copies(Brittle)
    farm = farm_of(
        store,
        copies,
        count=4,
        free_memory=lambda: 0 if Brittle.broke and short[0] else 64 * GB,
    )
    farm.start()
    wait_for(lambda: Brittle.broke)
    done = farm.updates
    wait_for(lambda: farm.updates >= done + 2)
    assert farm.status().copies == 3
    assert len(copies.made) == 4
    assert "More copies would leave too little memory free." in farm.status().message
    short[0] = False
    wait_for(lambda: farm.status().copies == 4)


def test_a_farm_told_to_stop_opens_no_more_copies(store: LearningStore) -> None:
    # T-793 review: closing the window while many emulators are being started must not wait for
    # all of them.
    opening, go_on = threading.Event(), threading.Event()
    made: list[int] = []

    def slow(index: int) -> Line:
        made.append(index)
        opening.set()
        assert go_on.wait(60)
        game = Line()
        game.connect()
        return game

    farm = Farm(slow, 6, store, MAP, rollout=ROLLOUT, hold=HOLD, free_memory=lambda: 64 * GB)
    _MADE.append(farm)
    farm.start()
    assert opening.wait(60)
    stopping = threading.Thread(target=farm.stop)
    stopping.start()
    wait_for(farm._stopping.is_set)
    go_on.set()
    stopping.join(60)
    assert made == [0]


def test_two_copies_practise_however_little_memory_is_left(store: LearningStore) -> None:
    farm = farm_of(store, Copies(), count=4, free_memory=lambda: 0)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    assert farm.status().copies == 2


def test_a_copy_is_added_later_when_memory_is_free_again(store: LearningStore) -> None:
    free = [0]
    farm = farm_of(store, Copies(), count=3, free_memory=lambda: free[0])
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    free[0] = 64 * GB
    wait_for(lambda: farm.status().copies == 3)
    wait_for(lambda: farm.status().message == "")


def test_a_computer_that_does_not_say_its_free_memory_gets_twelve_copies_at_most(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies(), count=14, free_memory=lambda: None)
    farm.start()
    wait_for(lambda: farm.updates >= 1)
    assert farm.status().copies == 12
    assert farm.status().message == "This computer does not say if it has memory for more copies."


def test_the_free_memory_of_this_computer_is_read() -> None:
    from ai_goblin_gamer.player.free_memory import free_memory  # noqa: PLC0415

    free = free_memory()
    assert free is not None
    assert 1 << 20 < free < 1 << 46


def test_practice_keeps_its_best_run_from_the_start_and_it_plays_back(
    store: LearningStore,
) -> None:
    # T-796, the user: "when i click play what it has learnt can it play only it's best run?"
    from ai_goblin_gamer.player.live_play import replay  # noqa: PLC0415

    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().attempts >= 40)
    farm.stop()
    best = store.best()
    assert best is not None
    game = Line()
    game.connect()
    game.take_over()
    assert replay(game, store, best, lambda: False, pace=0.0) is True
    walked = (game.ram[X] - 10 + 128) % 256 - 128
    assert walked == best.progress
    assert best.hold == HOLD


def test_only_a_try_from_the_start_can_be_the_best_and_only_a_better_one(
    store: LearningStore,
) -> None:
    farm = farm_of(store, Copies())
    farm._consider(replace(tried(5, 9000.0, from_start=False), moves=(1, 2)))
    assert store.best() is None
    farm._consider(replace(tried(1, 100.0), moves=(1, 2)))
    farm._consider(replace(tried(1, 50.0), moves=(3,)))
    farm._consider(replace(tried(2, 20.0), moves=(4,)))
    best = store.best()
    assert best is not None
    assert (best.progress, best.levels, best.moves) == (20.0, 2, (4,))


def test_a_best_run_that_cannot_be_written_does_not_stop_the_practice(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = store.save_best

    def full(_run: object) -> bool:
        raise StorageError("the disk is full")

    monkeypatch.setattr(store, "save_best", full)
    farm = farm_of(store, Copies())
    farm.start()
    wait_for(lambda: farm.status().attempts >= 10)
    wait_for(lambda: "The best run could not be saved" in farm.status().message)
    assert farm.status().state == "learning"
    monkeypatch.setattr(store, "save_best", real)
    wait_for(lambda: "best run" not in farm.status().message)


def test_a_learning_file_another_program_holds_is_never_begun_afresh(
    store: LearningStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-797 review: a file that stayed busy was taken for a damaged one, put aside, and the
    # learning began again from nothing.
    import torch  # noqa: PLC0415

    from ai_goblin_gamer.storage import busy  # noqa: PLC0415

    first = farm_of(store, Copies())
    first.start()
    wait_for(lambda: first.updates >= 2)
    first.stop()
    before, frames = store.checkpoint_path.read_bytes(), first.status().frames
    monkeypatch.setattr(busy, "PAUSE", 0.0)
    load, refusing, asked = torch.load, [True], [0]

    def held(*args: Any, **options: Any) -> Any:
        asked[0] += 1
        if refusing[0] and asked[0] > 1:  # the first read goes well, those after it do not
            raise PermissionError("in use")
        return load(*args, **options)

    monkeypatch.setattr(torch, "load", held)
    farm = farm_of(store, Copies(), retry_seconds=0.05)
    farm.start()
    wait_for(lambda: "in use" in farm.status().message)
    assert store.checkpoint_path.read_bytes() == before
    assert not store.checkpoint_path.with_name("learning.unreadable.pt").exists()
    refusing[0] = False
    wait_for(lambda: farm.updates > first.updates)
    assert farm.status().frames > frames  # it carried on from where it was
