"""T-765: what a game's learning leaves on disk: the starting point, the learner's file, how
far it got over time, and the last five runs."""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.core import GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage import busy
from ai_goblin_gamer.storage.learning import RUNS_KEPT, CleanRun, CurvePoint, LearningStore, Run

GAME = GameId("NES", "sha1", "a" * 40)
OTHER = GameId("NES", "sha1", "b" * 40)


def a_run(progress: float = 1.0, moves: tuple[int, ...] = (0, 4, 4, 7)) -> Run:
    return Run(moves=moves, hold=4, progress=progress, levels=1, lost_life=False)


def test_each_game_has_its_own_folder(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    assert store.root == tmp_path / "learning" / GAME.key
    assert store.root.is_dir()
    assert store.checkpoint_path.parent == store.start_path.parent == store.root
    assert LearningStore(tmp_path, OTHER).root != store.root


def test_what_is_not_a_game_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError):
        LearningStore(tmp_path, "game")  # type: ignore[arg-type]


def test_a_folder_that_cannot_be_made_is_a_storage_error(tmp_path: Path) -> None:
    (tmp_path / "learning").write_text("a file in the way")
    with pytest.raises(StorageError):
        LearningStore(tmp_path, GAME)


def test_the_curve_is_kept_in_order_and_survives_a_new_store(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    assert store.curve() == []
    points = [CurvePoint(1000 * n, 60.0 * n, 2.5 * n, n / 10) for n in range(1, 4)]
    for point in points:
        store.append_curve(point)
    assert LearningStore(tmp_path, GAME).curve() == points


def test_a_damaged_line_of_the_curve_is_left_out(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.append_curve(CurvePoint(1, 1.0, 1.0, 0.0))
    with store.curve_path.open("a") as out:
        out.write('{"frames": 2, "seco')  # the app was closed mid-line
    assert store.curve() == [CurvePoint(1, 1.0, 1.0, 0.0)]
    store.append_curve(CurvePoint(3, 3.0, 3.0, 0.0))
    assert [p.frames for p in store.curve()] == [1, 3]


@pytest.mark.parametrize(
    "point",
    [
        (-1, 0.0, 0.0, 0.0),
        (1, -1.0, 0.0, 0.0),
        (1, 1.0, float("nan"), 0.0),
        (1, 1.0, 0.0, 1.5),
        (True, 1.0, 0.0, 0.0),
    ],
)
def test_a_point_that_makes_no_sense_is_refused(point: tuple[float, ...]) -> None:
    with pytest.raises(InvalidValueError):
        CurvePoint(*point)  # type: ignore[arg-type]


def test_a_run_is_saved_and_read_back_newest_first(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    first = store.save_run(a_run(1.0))
    second = store.save_run(a_run(2.0, moves=(1, 2, 3)))
    assert first != second
    runs = LearningStore(tmp_path, GAME).runs()
    assert [run_id for run_id, _ in runs] == [second, first]
    assert runs[0][1] == a_run(2.0, moves=(1, 2, 3))


def test_only_the_last_hundred_runs_are_kept(tmp_path: Path) -> None:
    # was: the last five (RUNS_KEPT == 5, 8 saved, ids[:2:-1]); the user, 20 December 2026:
    # "as the files are only small can we up it to keep the last 100 runs"
    store = LearningStore(tmp_path, GAME)
    ids = [store.save_run(a_run(float(n))) for n in range(103)]
    assert RUNS_KEPT == 100
    assert [run_id for run_id, _ in store.runs()] == ids[:2:-1]
    assert len(list(store.runs_folder.iterdir())) == 100


def test_a_kept_run_is_copied_out_and_stays(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    run_id = store.save_run(a_run())
    kept = store.keep_run(run_id, tmp_path / "mine")
    assert kept.parent == tmp_path / "mine"
    assert kept.read_bytes() == (store.runs_folder / f"{run_id}.json").read_bytes()
    for n in range(6):
        store.save_run(a_run(float(n)))
    assert kept.exists()


def test_keeping_a_run_that_is_gone_is_a_storage_error(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    with pytest.raises(StorageError, match="no run"):
        store.keep_run("000001", tmp_path / "mine")
    with pytest.raises(StorageError, match="no run"):
        store.keep_run("../start", tmp_path / "mine")


def test_a_damaged_run_file_is_left_out(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    good = store.save_run(a_run())
    (store.runs_folder / "000099.json").write_text("{half")
    assert [run_id for run_id, _ in store.runs()] == [good]
    assert store.save_run(a_run()) == "000100"  # numbering goes on past it


@pytest.mark.parametrize(
    "run",
    [
        {"moves": (), "hold": 4},
        {"moves": (0, -1), "hold": 4},
        {"moves": (0, True), "hold": 4},
        {"moves": (0,), "hold": 0},
        {"moves": (0,), "hold": 4, "levels": -1},
        {"moves": [0], "hold": 4},
    ],
)
def test_a_run_that_makes_no_sense_is_refused(run: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        Run(**{"progress": 0.0, "levels": 0, "lost_life": False, **run})  # type: ignore[arg-type]


def test_size_counts_every_file(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    assert store.size_bytes() == 0
    store.checkpoint_path.write_bytes(bytes(1000))
    store.start_path.write_bytes(bytes(300))
    store.save_run(a_run())
    # was: without the best run, which a first run now also is (T-796)
    runs = (store.runs_folder / "000001.json").stat().st_size + store.best_path.stat().st_size
    assert store.size_bytes() == 1300 + runs


def test_trim_removes_leftovers_then_the_oldest_runs_and_never_the_learning(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.checkpoint_path.write_bytes(bytes(5000))
    store.start_path.write_bytes(bytes(500))
    store.append_curve(CurvePoint(1, 1.0, 1.0, 0.0))
    (store.root / "learning.pt.tmp").write_bytes(bytes(2000))  # a save that was cut off
    ids = [store.save_run(a_run(moves=tuple(range(200)))) for _ in range(4)]
    one = (store.runs_folder / f"{ids[0]}.json").stat().st_size
    # was: without the best run, which is kept like the learning (T-796)
    fixed = 5500 + store.curve_path.stat().st_size + store.best_path.stat().st_size
    freed = store.trim(fixed + 2 * one)
    assert freed == 2000 + 2 * one
    assert not (store.root / "learning.pt.tmp").exists()
    assert [run_id for run_id, _ in store.runs()] == [ids[3], ids[2]]
    assert store.trim(10) == 2 * one  # everything that may go has gone
    assert store.checkpoint_path.exists()
    assert store.start_path.exists()
    assert store.curve() != []
    assert store.best() is not None
    assert store.trim(10) == 0


def test_trim_under_the_cap_removes_nothing(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_run(a_run())
    assert store.trim() == 0
    assert len(store.runs()) == 1


def test_a_cap_that_makes_no_sense_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError):
        LearningStore(tmp_path, GAME).trim(-1)


def test_a_file_that_goes_while_the_folder_is_sized_is_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seen on CI (Windows): the learner renames its half-written save while the window asks
    how much disk is used."""
    store = LearningStore(tmp_path, GameId("TEST", "crc32", "763a0001"))
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / "kept.bin").write_bytes(b"x" * 10)
    going = store.root / "learning.pt.tmp"
    going.write_bytes(b"y" * 7)
    real, asked = Path.stat, [0]

    def stat(self: Path, **kwargs: Any) -> Any:
        if self.name == going.name:
            asked[0] += 1
            if asked[0] == 2:  # listed as a file, then gone before it is sized
                real(self).st_size  # noqa: B018 - it is still there now
                going.unlink()
        return real(self, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    assert store.size_bytes() == 10


def test_a_point_keeps_the_share_that_cleared_each_level(tmp_path: Path) -> None:
    """T-776: the headline moves on level by level (the user, 20 December 2026)."""
    store = LearningStore(tmp_path, GAME)
    point = CurvePoint(10, 1.0, 2.0, 0.9, by_level=(0.9, 0.4))
    store.append_curve(point)
    assert store.curve() == [point]
    assert store.curve()[0].by_level == (0.9, 0.4)


def test_a_point_written_before_levels_were_kept_still_loads(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.curve_path.parent.mkdir(parents=True, exist_ok=True)
    store.curve_path.write_text(
        '{"frames": 5, "seconds": 1.0, "progress": 3.0, "cleared": 0.5}\n', encoding="utf-8"
    )
    assert store.curve() == [CurvePoint(5, 1.0, 3.0, 0.5)]
    assert store.curve()[0].by_level == ()


@pytest.mark.parametrize("by_level", [(1.5,), (-0.1,), ("a",), (0.5, 0.6)])
def test_level_shares_that_make_no_sense_are_refused(by_level: tuple[object, ...]) -> None:
    with pytest.raises(InvalidValueError):
        CurvePoint(5, 1.0, 3.0, 0.5, by_level=by_level)  # type: ignore[arg-type]


def test_the_best_run_is_kept_until_a_better_one_comes(tmp_path: Path) -> None:
    # T-796, the user: "when i click play what it has learnt can it play only it's best run?"
    store = LearningStore(tmp_path, GAME)
    assert store.best() is None
    assert store.save_best(a_run(50.0)) is True
    assert store.save_best(a_run(40.0)) is False
    assert store.save_best(a_run(50.0, moves=(3,))) is False  # as good is not better
    assert store.best() == a_run(50.0)
    further = replace(a_run(45.0), levels=9)  # a level further beats more ground
    assert store.save_best(further) is True
    assert LearningStore(tmp_path, GAME).best() == further


def test_a_run_from_play_can_be_the_best_and_outlives_the_last_hundred(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_run(a_run(500.0))
    for n in range(RUNS_KEPT):
        store.save_run(a_run(float(n)))
    assert all(run.progress < 500 for _, run in store.runs())
    assert store.best() == a_run(500.0)


def test_runs_kept_before_there_was_a_best_count(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_run(a_run(500.0))
    store.save_run(a_run(20.0))
    store.best_path.unlink()  # as 0.2.0rc12 leaves it
    store = LearningStore(tmp_path, GAME)
    assert store.best() == a_run(500.0)
    assert store.save_best(a_run(30.0)) is False
    assert store.best() == a_run(500.0)


def test_a_new_starting_point_forgets_the_best_and_the_runs_before_it(tmp_path: Path) -> None:
    # Moves made from another starting point do not play from this one.
    store = LearningStore(tmp_path, GAME)
    store.save_run(a_run(500.0))
    store.forget_best()
    assert store.best() is None
    assert LearningStore(tmp_path, GAME).best() is None
    assert store.save_best(a_run(1.0)) is True
    assert store.best() == a_run(1.0)


def test_a_damaged_best_is_as_none_and_is_replaced(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.best_path.write_text("{half", encoding="utf-8")
    assert store.best() is None
    assert store.save_best(a_run(1.0)) is True
    assert store.best() == a_run(1.0)


def test_only_a_run_can_be_the_best(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError):
        LearningStore(tmp_path, GAME).save_best("the best")  # type: ignore[arg-type]


def test_runs_older_than_the_starting_point_do_not_stand_in_for_the_best(tmp_path: Path) -> None:
    # T-796 review: a user of 0.2.0rc12 who took over again has runs from the old start.
    store = LearningStore(tmp_path, GAME)
    old = store.save_run(a_run(500.0))
    store.save_run(a_run(20.0))
    store.best_path.unlink()
    store.start_path.write_bytes(b"a new start")
    then = store.start_path.stat().st_mtime - 60
    os.utime(store.runs_folder / f"{old}.json", (then, then))
    os.utime(store.start_path, (then + 30, then + 30))
    assert LearningStore(tmp_path, GAME).best() == a_run(20.0)


def test_the_best_is_not_lost_when_its_file_cannot_be_written_or_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-796 review: on Windows a file another program has open can be neither replaced nor read.
    store = LearningStore(tmp_path, GAME)
    store.save_best(a_run(50.0))
    real = Path.replace

    def busy(self: Path, target: Path) -> Path:
        if Path(target) == store.best_path:
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    with pytest.raises(StorageError, match="in use"):
        store.save_best(a_run(70.0))
    assert store.best() == a_run(70.0)  # it is still known,
    assert store.save_run(a_run(90.0))  # a run of play is still kept,
    monkeypatch.setattr(Path, "replace", real)
    assert store.save_best(a_run(1.0)) is False  # and the next time it can, it is written
    assert LearningStore(tmp_path, GAME).best() == a_run(90.0)


def test_a_best_that_cannot_be_read_now_is_not_replaced_by_a_worse_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    LearningStore(tmp_path, GAME).save_best(a_run(50.0))
    store = LearningStore(tmp_path, GAME)
    real = Path.read_text

    def busy(self: Path, *args: Any, **options: Any) -> str:
        if self == store.best_path:
            raise PermissionError("in use")
        return real(self, *args, **options)

    monkeypatch.setattr(Path, "read_text", busy)
    assert store.best() is None
    with pytest.raises(StorageError, match="in use"):
        store.save_best(a_run(1.0))
    monkeypatch.setattr(Path, "read_text", real)
    assert store.best() == a_run(50.0)


def begun(store: LearningStore, content: bytes) -> Path:
    """A starting point that the emulator has just written beside the one there is."""
    new = store.root / "new start.State"
    new.write_bytes(content)
    return new


def test_a_starting_point_and_its_best_runs_are_kept_when_another_takes_its_place(
    tmp_path: Path,
) -> None:
    """T-859: a game may have a harder way to be begun, and the runs of the other are kept."""
    store = LearningStore(tmp_path, GAME)
    assert store.begin_at(begun(store, b"one")) is None  # the first
    assert store.start_path.read_bytes() == b"one"
    assert store.begin_at(begun(store, b"two")) is None  # nothing was made from that one
    store.save_best(a_run(50.0))
    first = store.begin_at(begun(store, b"three"))
    assert first == store.root / "start-1"
    assert sorted(path.name for path in first.iterdir()) == ["best.json", "start.State"]
    assert (first / "start.State").read_bytes() == b"two"
    assert store.start_path.read_bytes() == b"three"
    assert store.best() is None
    clean = CleanRun(a_run(60.0), 1, 1, 0.0)
    store.save_cleanest(clean)
    second = store.begin_at(begun(store, b"four"))
    assert second == store.root / "start-2"
    assert sorted(path.name for path in second.iterdir()) == ["cleanest.json", "start.State"]
    assert store.cleanest() is None
    assert json.loads((first / "best.json").read_text("utf-8"))["progress"] == 50.0
    assert not (store.root / "new start.State").exists()


def test_a_best_run_that_the_disk_had_refused_is_put_aside_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    store.begin_at(begun(store, b"one"))
    store.save_best(a_run(1.0))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", full)
        with pytest.raises(StorageError):
            store.save_best(a_run(99.0))
    aside = store.begin_at(begun(store, b"two"))
    assert aside is not None
    assert json.loads((aside / "best.json").read_text("utf-8"))["progress"] == 99.0


def full(*args: object) -> None:
    raise OSError("the disk is full")


@pytest.mark.parametrize("fails", ["copy", "best", "cleanest", "start"])
def test_a_new_starting_point_that_fails_half_way_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    store = LearningStore(tmp_path, GAME)
    store.begin_at(begun(store, b"one"))
    best, clean = a_run(50.0), CleanRun(a_run(40.0), 1, 1, 0.0)
    store.save_best(best)
    store.save_cleanest(clean)
    new = begun(store, b"two")
    real = Path.replace
    refused = {
        "best": store.best_path,
        "cleanest": store.cleanest_path,
        "start": store.start_path,
    }.get(fails)

    def replace_file(self: Path, to: Path) -> Path:
        if to == refused:
            raise OSError("the disk is full")
        return real(self, to)

    monkeypatch.setattr(Path, "replace", replace_file)
    if fails == "copy":
        monkeypatch.setattr(shutil, "copy2", full)
    with pytest.raises(StorageError, match="the disk is full"):
        store.begin_at(new)
    monkeypatch.undo()
    assert store.start_path.read_bytes() == b"one"
    assert (store.best(), store.cleanest()) == (best, clean)
    # The copy stays only where the disk also refused to take a run back.
    assert (store.root / "start-1").exists() is (fails in ("best", "cleanest"))
    assert LearningStore(tmp_path, GAME).best() == best
    assert LearningStore(tmp_path, GAME).cleanest() == clean


def test_runs_that_the_disk_does_not_take_back_stay_in_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    store.begin_at(begun(store, b"one"))
    best, clean = a_run(50.0), CleanRun(a_run(40.0), 1, 1, 0.0)
    store.save_best(best)
    store.save_cleanest(clean)
    new, real, left = begun(store, b"two"), Path.replace, [1]

    def replace_file(self: Path, to: Path) -> Path:
        if not left:
            raise OSError("the disk is full")
        left.pop()
        return real(self, to)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", replace_file)
        with pytest.raises(StorageError, match="the disk is full"):
            store.begin_at(new)
    assert store.start_path.read_bytes() == b"one"
    assert (store.best(), store.cleanest()) == (best, clean)  # held
    assert LearningStore(tmp_path, GAME).best() is None  # but not on the disk
    kept = json.loads((store.root / "start-1" / "best.json").read_text("utf-8"))
    assert kept["progress"] == 50.0
    store.save_best(a_run(1.0))  # the next one to be saved writes it
    assert LearningStore(tmp_path, GAME).best() == best


def test_a_best_run_that_can_not_be_read_just_now_is_not_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    store.begin_at(begun(store, b"one"))
    store.save_best(a_run(50.0))
    store.save_cleanest(CleanRun(a_run(40.0), 1, 1, 0.0))
    for name in ("best.json", "cleanest.json"):
        again = LearningStore(tmp_path, GAME)
        new = begun(again, b"two")
        real = Path.read_text

        def read(self: Path, *args: Any, busy: str = name, **rest: Any) -> str:
            if self.name == busy:
                raise PermissionError("another program has it")
            return real(self, *args, **rest)  # noqa: B023

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", read)
            with pytest.raises(StorageError):
                again.begin_at(new)
        assert again.start_path.read_bytes() == b"one"
        assert again.best() == a_run(50.0)
        assert again.cleanest() is not None


def test_a_best_that_cannot_be_forgotten_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_best(a_run(50.0))

    def busy(self: Path, target: Path) -> Path:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "replace", busy)
    with pytest.raises(StorageError):
        store.forget_best()
    assert store.best() == a_run(50.0)


def test_asking_for_the_best_never_waits_for_a_busy_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-797 review: the window asks twice a second, on its own thread.
    LearningStore(tmp_path, GAME).save_best(a_run(50.0))
    store = LearningStore(tmp_path, GAME)
    refuse(monkeypatch, "read_text", store.best_path)
    monkeypatch.setattr(busy, "PAUSE", 0.2)
    began = time.monotonic()
    assert store.best() is None
    assert time.monotonic() - began < 0.15


def refuse(monkeypatch: pytest.MonkeyPatch, name: str, *paths: Path, times: int = 10**9) -> None:
    """``Path.<name>`` is refused for ``paths``, as Windows does while a file is open."""
    real, left = getattr(Path, name), [times]

    def refused(self: Path, *args: Any, **options: Any) -> Any:
        if {self, *(a for a in args if isinstance(a, Path))} & set(paths) and left[0] > 0:
            left[0] -= 1
            raise PermissionError("in use")
        return real(self, *args, **options)

    monkeypatch.setattr(Path, name, refused)


def test_a_run_is_saved_though_an_old_one_cannot_be_deleted_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    first = store.save_run(a_run(1.0))
    for n in range(RUNS_KEPT - 1):
        store.save_run(a_run(float(n)))
    with monkeypatch.context() as patch:
        refuse(patch, "unlink", store.runs_folder / f"{first}.json")
        newest = store.save_run(a_run(900.0))
    assert store.runs()[0][0] == newest
    assert store.best() == a_run(900.0)
    store.save_run(a_run(2.0))
    assert len(store.runs()) == RUNS_KEPT  # it is deleted with the next one


def test_a_run_and_a_best_are_written_though_the_file_is_busy_for_a_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    with monkeypatch.context() as patch:
        refuse(patch, "replace", store.best_path, store.runs_folder / "000001.json", times=2)
        store.save_run(a_run(5.0))
    with monkeypatch.context() as patch:
        refuse(patch, "replace", store.best_path, times=2)
        assert store.save_best(a_run(6.0)) is True
    assert LearningStore(tmp_path, GAME).best() == a_run(6.0)


def test_a_kept_run_that_is_busy_is_not_passed_over_for_a_worse_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LearningStore(tmp_path, GAME)
    good = store.save_run(a_run(500.0))
    store.save_run(a_run(20.0))
    store.best_path.unlink()
    store = LearningStore(tmp_path, GAME)
    with monkeypatch.context() as patch:
        refuse(patch, "read_text", store.runs_folder / f"{good}.json")
        assert store.best() is None
    assert store.best() == a_run(500.0)


# --- T-810: a run and a point of the curve say whether they go by ground the lab found -------


def test_a_run_and_a_point_by_found_ground_say_so_after_a_new_start(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.append_curve(CurvePoint(1000, 60.0, 40.0, 0.0, found=True))
    store.save_run(replace(a_run(), found=True))
    again = LearningStore(tmp_path, GAME)
    assert [point.found for point in again.curve()] == [True]
    assert again.runs()[0][1].found is True
    best = again.best()
    assert best is not None
    assert best.found is True


def test_runs_and_points_from_before_go_by_points(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.curve_path.write_text(
        '{"frames": 1, "seconds": 1.0, "progress": 9.0, "cleared": 0.0, "by_level": []}\n'
    )
    (store.runs_folder / "000001.json").write_text(
        '{"moves": [1], "hold": 4, "progress": 9.0, "levels": 0, "lost_life": false}'
    )
    assert store.curve()[0].found is False
    assert store.runs()[0][1].found is False


def test_a_run_whose_distance_is_known_beats_one_counted_in_points(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    points, near, far = a_run(9000.0), a_run(40.0), a_run(60.0)
    assert store.save_best(points)
    assert store.save_best(replace(near, found=True))
    assert not store.save_best(points)
    assert store.save_best(replace(far, found=True))
    assert not store.save_best(replace(near, found=True))
    assert store.save_best(replace(points, levels=2))  # a level further beats any ground


def test_found_is_yes_or_no() -> None:
    with pytest.raises(InvalidValueError):
        replace(a_run(), found=1)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        CurvePoint(1, 1.0, 1.0, 0.0, found="yes")  # type: ignore[arg-type]


# --- T-812: learning by rules that are no longer the rules is put aside, whole, and kept -----


def a_full_store(tmp_path: Path) -> LearningStore:
    store = LearningStore(tmp_path, GAME)
    store.start_path.write_bytes(b"the start")
    store.checkpoint_path.write_bytes(b"the learner")
    store.append_curve(CurvePoint(1000, 60.0, 9000.0, 0.0))
    store.save_run(a_run(100.0))
    store.save_run(a_run(200.0))
    store.save_found([None, None])
    return store


def test_learning_put_aside_is_kept_whole_and_the_game_begins_afresh(tmp_path: Path) -> None:
    store = a_full_store(tmp_path)
    best, curve = store.best_path.read_bytes(), store.curve_path.read_bytes()
    aside = store.put_aside()
    assert aside == store.root / "before-1"
    assert (aside / "learning.pt").read_bytes() == b"the learner"
    assert (aside / "curve.jsonl").read_bytes() == curve
    assert (aside / "best.json").read_bytes() == best
    assert sorted(p.name for p in (aside / "runs").iterdir()) == ["000001.json", "000002.json"]
    for now in (store, LearningStore(tmp_path, GAME)):
        assert not now.checkpoint_path.exists()
        assert now.curve() == []
        assert now.runs() == []
        assert now.best() is None
        assert now.start_path.read_bytes() == b"the start"  # the same place to begin at
        assert now.found_path.exists()  # and what was found is still so
    assert store.save_best(a_run(1.0))  # nothing of before is held to be beaten


def test_a_second_time_goes_beside_the_first(tmp_path: Path) -> None:
    store = a_full_store(tmp_path)
    store.put_aside()
    store.checkpoint_path.write_bytes(b"the second learner")
    assert store.put_aside() == store.root / "before-2"
    assert (store.root / "before-1" / "learning.pt").read_bytes() == b"the learner"
    assert (store.root / "before-2" / "learning.pt").read_bytes() == b"the second learner"


def test_with_only_a_learner_there_is_only_that_to_put_aside(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.checkpoint_path.write_bytes(b"the learner")
    assert [p.name for p in store.put_aside().iterdir() if p.is_file()] == ["learning.pt"]


def test_a_busy_file_leaves_the_learner_to_be_put_aside_the_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(busy, "PAUSE", 0.0)
    store = a_full_store(tmp_path)
    real = Path.replace

    def held(self: Path, target: Path) -> Path:
        if self.name == "best.json":
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", held)
    with pytest.raises(StorageError):
        store.put_aside()
    assert store.checkpoint_path.read_bytes() == b"the learner"  # the last to go
    monkeypatch.setattr(Path, "replace", real)
    aside = store.put_aside()
    assert aside.name == "before-1"
    names = {"learning.pt", "curve.jsonl", "best.json", "runs", "start.State"}
    assert {p.name for p in aside.iterdir()} == names
    assert len(list((aside / "runs").iterdir())) == 2


def test_the_tidying_never_touches_what_was_put_aside(tmp_path: Path) -> None:
    store = a_full_store(tmp_path)
    aside = store.put_aside()
    before = sorted(p.name for p in aside.rglob("*"))
    store.save_run(a_run())
    store.trim(0)
    assert sorted(p.name for p in aside.rglob("*")) == before


# --- from the fresh review of T-809 to T-812 ------------------------------------------------


def test_a_best_run_by_found_ground_is_forgotten_with_the_find(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_run(a_run(900.0, moves=(1,)))
    store.save_run(a_run(700.0, moves=(2,)))
    store.save_run(replace(a_run(2500.0, moves=(3,)), found=True))
    store.forget_found()
    for now in (store, LearningStore(tmp_path, GAME)):
        best = now.best()
        assert best is not None
        assert (best.moves, best.progress) == ((1,), 900.0)  # the best of the runs in points
    assert store.save_best(a_run(1000.0))


def test_with_no_run_in_points_kept_there_is_no_best_until_the_next(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_best(replace(a_run(2500.0), found=True))
    store.forget_found()
    assert store.best() is None
    assert LearningStore(tmp_path, GAME).best() is None


def test_forgetting_a_find_leaves_a_best_run_in_points(tmp_path: Path) -> None:
    store = LearningStore(tmp_path, GAME)
    store.save_best(a_run(50.0))
    store.forget_found()
    best = store.best()
    assert best is not None
    assert best.progress == 50.0


def test_a_move_finished_later_never_writes_over_what_was_put_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(busy, "PAUSE", 0.0)
    store = a_full_store(tmp_path)
    old_best, old_run = store.best_path.read_bytes(), store.runs()[-1][1]
    real = Path.replace

    def held(self: Path, target: Path) -> Path:
        if self.name == "learning.pt":
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", held)
    with pytest.raises(StorageError):
        store.put_aside()
    monkeypatch.setattr(Path, "replace", real)
    store.save_run(a_run(5.0))  # Play was still possible, and kept a run
    aside = store.put_aside()
    assert (aside / "best.json").read_bytes() == old_best
    assert json.loads((aside / "runs" / "000001.json").read_text())["progress"] == old_run.progress
    assert len(list((aside / "runs").iterdir())) == 3  # and the later run is there too


def test_the_starting_point_is_kept_with_the_runs_that_play_from_it(tmp_path: Path) -> None:
    store = a_full_store(tmp_path)
    aside = store.put_aside()
    assert (aside / "start.State").read_bytes() == b"the start"
    assert store.start_path.read_bytes() == b"the start"


def test_a_busy_file_of_finds_is_waited_for_and_never_taken_for_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(busy, "PAUSE", 0.0)
    store = LearningStore(tmp_path, GAME)
    store.save_found([{"address": 1}, None])
    refusals, real = [3], Path.read_text

    def held(self: Path, *args: Any, **options: Any) -> str:
        if self.name == "found.json" and refusals[0]:
            refusals[0] -= 1
            raise PermissionError("in use")
        return real(self, *args, **options)

    monkeypatch.setattr(Path, "read_text", held)
    assert store.found() is None  # the window asks again half a second later
    refusals[0] = 3
    assert store.found(wait=True) == [{"address": 1}, None]
    refusals[0] = 1000
    with pytest.raises(StorageError):
        store.found(wait=True)
