"""What a game's learning leaves on disk (T-765), in ``<folder>/learning/<game key>/``:

- ``start.State``: the user's starting point, a file the emulator wrote (never read here);
- ``learning.pt``: the learner's file, written by ``player.learner`` (never read here);
- ``curve.jsonl``: how far the lab got over time, a line a point;
- ``runs/``: the last ``RUNS_KEPT`` runs, as the moves the lab made. Older ones are deleted
  as new ones come; a run the user wants is copied out with ``keep_run``;
- ``best.json``: the run from the starting point that got furthest, in practice or in play;
- ``cleanest.json``: the run that cleared the most floors, from the first on, without a hit;
- ``found.json``: what the lab found of the game by itself, as ``player.found`` writes it;
- ``start-1/``, ``start-2/`` ...: an earlier starting point with its best and its cleanest run;
- ``before-1/``, ``before-2/`` ...: earlier learning that ``put_aside`` moved out of the way.

``trim`` holds the folder under a cap by deleting what can be made again (a cut-off save,
then the oldest runs); the learning itself, the starting point, the curve and the best run
are never deleted, nor is anything that was put aside. Storage knows nothing about emulators
or learners: paths and plain records only.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import re
import shutil
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from ai_goblin_gamer.core import GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage.busy import is_there, patiently

__all__ = ["DISK_CAP", "RUNS_KEPT", "CleanRun", "CurvePoint", "LearningStore", "Run"]

RUNS_KEPT = 100  # was 5; the user asked for 100 (20 December 2026)
DISK_CAP = 5 * 2**30
_RUN_ID = re.compile(r"\d{6}")


def _whole(value: object, name: str, least: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}")


def _amount(value: object, name: str, most: float = math.inf) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InvalidValueError(f"{name} must be a number")
    if value > most:
        raise InvalidValueError(f"{name} must be at most {most}")


def _yes_or_no(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise InvalidValueError(f"{name} must be True or False")


@dataclass(frozen=True)
class CurvePoint:
    """After ``frames`` frames and ``seconds`` of practice: the mean ground gained in the
    latest attempts, and the share of them that cleared a level. ``by_level`` (T-776): the
    share that cleared at least 1, 2, 3 ... levels; empty in points kept before it.
    ``found`` (T-810): ``progress`` is ground the lab found by itself, not the game's points
    (nor ground of its value map)."""

    frames: int
    seconds: float
    progress: float
    cleared: float
    by_level: tuple[float, ...] = ()
    found: bool = False

    def __post_init__(self) -> None:
        _whole(self.frames, "frames")
        _amount(self.seconds, "seconds")
        _amount(self.progress, "progress")
        _amount(self.cleared, "cleared", 1.0)
        _yes_or_no(self.found, "found")
        if self.seconds < 0 or self.cleared < 0:
            raise InvalidValueError("seconds and cleared must not be below 0")
        if not isinstance(self.by_level, tuple | list):
            raise InvalidValueError("by_level must be a list of shares")
        shares = tuple(self.by_level)
        for share in shares:
            _amount(share, "a level's share", 1.0)
            if share < 0:
                raise InvalidValueError("a level's share must not be below 0")
        if any(later > earlier for earlier, later in itertools.pairwise(shares)):
            raise InvalidValueError("no more tries can clear a level than the one before it")
        object.__setattr__(self, "by_level", shares)  # a list read back from the file


@dataclass(frozen=True)
class Run:
    """One run the lab played: its moves (each held ``hold`` frames) and how it went.
    ``found`` as in ``CurvePoint``."""

    moves: tuple[int, ...]
    hold: int
    progress: float
    levels: int
    lost_life: bool
    found: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.moves, tuple) or not self.moves:
            raise InvalidValueError("a run has at least one move, as a tuple")
        for move in self.moves:
            _whole(move, "a move")
        _whole(self.hold, "hold", 1)
        _whole(self.levels, "levels")
        _amount(self.progress, "progress")
        _yes_or_no(self.lost_life, "lost_life")
        _yes_or_no(self.found, "found")


@dataclass(frozen=True)
class CleanRun:
    """A run that cleared floors without a hit (T-852): the first ``unhurt`` of its ``floors``
    (places the game was got on to), and the shares of the health lost in all of it."""

    run: Run
    unhurt: int
    floors: int
    hurt: float
    walked: int | None = None  # of the unhurt ones, those with any way to go on them (T-857)

    def __post_init__(self) -> None:
        if not isinstance(self.run, Run):
            raise InvalidValueError("a clean run is a Run")
        _whole(self.unhurt, "unhurt")
        _whole(self.floors, "floors", self.unhurt)
        _amount(self.hurt, "hurt")
        if self.walked is not None:
            _whole(self.walked, "walked")
            if self.walked > self.unhurt:
                raise InvalidValueError("no more floors can be walked than were got through unhurt")
        if self.hurt < 0:
            raise InvalidValueError("hurt must not be below 0")

    def cleaner(self, than: CleanRun | None) -> bool:
        """The more floors without a hit, then the more floors, then the fewer hits, then the
        more ground: a game that begins again has no further floors to count (T-856)."""
        if than is None:
            return self.unhurt > 0
        mine = (self.unhurt, self.floors, -self.hurt, self.run.progress)
        return mine > (than.unhurt, than.floors, -than.hurt, than.run.progress)


def _better(run: Run, than: Run | None) -> bool:
    """A level further beats any amount of ground. Ground the lab found and points are never
    set side by side: a run whose ground is known beats one that has only points (T-810)."""
    return than is None or (
        (run.levels, run.found, run.progress) > (than.levels, than.found, than.progress)
    )


def _move(path: Path, folder: Path) -> None:
    """Into ``folder``, beside a file of the same name that is there already."""
    to, n = folder / path.name, 1
    while is_there(to):
        n += 1
        to = folder / f"{path.stem}-{n}{path.suffix}"
    with contextlib.suppress(FileNotFoundError):
        patiently(lambda: path.replace(to))


def _read_run(path: Path) -> Run:
    record = json.loads(path.read_text(encoding="utf-8"))
    return Run(**{**record, "moves": tuple(record["moves"])})


class LearningStore:
    def __init__(self, folder: Path, game: GameId) -> None:
        if not isinstance(game, GameId):
            raise InvalidValueError(f"expected a GameId, got {game!r}")
        self.game = game
        self.root = Path(folder) / "learning" / game.key
        self.runs_folder = self.root / "runs"
        self.checkpoint_path = self.root / "learning.pt"
        self.start_path = self.root / "start.State"
        self.curve_path = self.root / "curve.jsonl"
        self.best_path = self.root / "best.json"
        self.cleanest_path = self.root / "cleanest.json"
        self.found_path = self.root / "found.json"
        self.foe_path = self.root / "foe.json"
        self.times_put_aside = 0  # by this store
        self._best_lock = threading.Lock()  # practice and play may both have a best run
        self._best: Run | None = None
        self._best_known = self._best_written = False  # read from the disk; on it as held
        self._cleanest: CleanRun | None = None
        self._cleanest_known = False
        self._cleanest_lock = threading.Lock()
        try:
            self.runs_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"the learning folder can't be made: {exc}") from exc

    # --- the curve ----------------------------------------------------------------------------

    def append_curve(self, point: CurvePoint) -> None:
        if not isinstance(point, CurvePoint):
            raise InvalidValueError("the curve takes CurvePoints")
        try:
            ends_whole = not self.curve_path.exists() or self.curve_path.read_bytes()[-1:] in (
                b"",
                b"\n",
            )
            with self.curve_path.open("a", encoding="utf-8") as out:
                out.write(("" if ends_whole else "\n") + json.dumps(asdict(point)) + "\n")
        except OSError as exc:
            raise StorageError(f"the curve can't be written: {exc}") from exc

    def curve(self) -> list[CurvePoint]:
        """Every point, oldest first; a line that was cut off is left out."""
        try:
            lines = self.curve_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        points = []
        for line in lines:
            try:
                points.append(CurvePoint(**json.loads(line)))
            except (ValueError, TypeError):
                continue
        return points

    # --- the runs -----------------------------------------------------------------------------

    def _run_files(self) -> list[Path]:
        """Oldest first."""
        return sorted(p for p in self.runs_folder.glob("*.json") if _RUN_ID.fullmatch(p.stem))

    def save_run(self, run: Run) -> str:
        """Keep ``run`` and delete all but the newest ``RUNS_KEPT``; the run's id."""
        if not isinstance(run, Run):
            raise InvalidValueError("a run to save is a Run")
        files = self._run_files()
        run_id = f"{(int(files[-1].stem) if files else 0) + 1:06d}"
        path = self.runs_folder / f"{run_id}.json"
        temp = path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(asdict(run)), encoding="utf-8")
            patiently(lambda: temp.replace(path))
            for old in [*files, path][:-RUNS_KEPT]:
                with contextlib.suppress(PermissionError):  # busy: it goes with the next one
                    old.unlink(missing_ok=True)
        except OSError as exc:
            raise StorageError(f"the run can't be saved: {exc}") from exc
        with contextlib.suppress(StorageError):  # held, and written with the next one
            self.save_best(run)
        return run_id

    # --- the best run (T-796) -----------------------------------------------------------------

    def best(self) -> Run | None:
        """The run from the starting point that got furthest, in practice or in play; None if
        there is none, or if its file can't be read just now."""
        if self._best_known:  # without the lock: a write of it may be waiting for the disk
            return self._best
        with self._best_lock, contextlib.suppress(StorageError):
            return self._load_best()
        return None

    def save_best(self, run: Run) -> bool:
        """Keep ``run`` as the best if it got further than the best so far; whether it did.
        If the disk won't take it, it is still the best, and the next call writes it."""
        if not isinstance(run, Run):
            raise InvalidValueError("a run to save is a Run")
        with self._best_lock:
            better = _better(run, self._load_best())
            if better:
                self._best, self._best_written = run, False
            if not self._best_written:
                self._write_best(self._best)
            return better

    def is_better(self, run: Run) -> bool:
        """Whether ``run`` got further than the best so far (as ``save_best`` judges it). No,
        if the best so far can't be read just now."""
        with self._best_lock, contextlib.suppress(StorageError):
            return _better(run, self._load_best())
        return False

    def begin_at(self, new: Path) -> Path | None:
        """Make ``new``, a file that the emulator wrote beside it, the starting point. The one
        before and the best and the cleanest run from it are copied into a folder of their own
        first (T-859); that folder, or None where no such run was made. If anything fails all
        stays as it was."""
        with self._best_lock:
            best = self._load_best()
        clean = self.cleanest()
        if not self._cleanest_known:
            raise StorageError("the cleanest run can't be read just now")
        aside = self._put_aside(best, clean)
        try:
            self.forget_best()  # first: what was made from the old one must never stay
            patiently(lambda: new.replace(self.start_path), tries=4)
        except (OSError, StorageError) as exc:
            # Both are held at least, if the disk does not take them back; then the copy stays.
            with self._best_lock:
                self._best, self._best_known, self._best_written = best, True, False
            try:
                with self._best_lock:
                    self._write_best(best)
                self.replace_cleanest(clean)
            except StorageError:
                self._cleanest = clean
            else:
                if aside is not None:
                    shutil.rmtree(aside, ignore_errors=True)
            raise StorageError(f"the new starting point can't be kept: {exc}") from exc
        return aside

    def _put_aside(self, best: Run | None, clean: CleanRun | None) -> Path | None:
        """Copy the starting point and write these two runs from it beside it."""
        made = {self.best_path.name: best, self.cleanest_path.name: clean}
        if not is_there(self.start_path) or (best, clean) == (None, None):
            return None
        n = 1
        while (self.root / f"start-{n}").exists():
            n += 1
        aside = self.root / f"start-{n}"
        try:
            aside.mkdir()
            shutil.copy2(self.start_path, aside / self.start_path.name)
            for name, run in made.items():  # as they are held: the disk may have refused them
                if run is not None:
                    (aside / name).write_text(json.dumps(asdict(run)), encoding="utf-8")
        except OSError as exc:
            shutil.rmtree(aside, ignore_errors=True)
            raise StorageError(f"the runs so far can't be put aside: {exc}") from exc
        return aside

    def forget_best(self) -> None:
        """For a new starting point: moves made from the old one do not play from it, nor do
        those of the runs kept so far."""
        with self._best_lock:
            self._write_best(None)
            self._best, self._best_known = None, True
        self.replace_cleanest(None)

    def forget_found(self) -> None:
        """The lab let go of the ground it had found, so distances by it say nothing (T-810):
        a best run counted by them gives way to the best of the kept runs in points."""
        with self._best_lock:
            best = self._load_best()
            if best is not None and best.found:
                points = self._best_kept(points_only=True)
                self._write_best(points)
                self._best = points
        self.replace_cleanest(None)  # its floors were counted by that ground

    # --- the cleanest run (T-852) --------------------------------------------------------------

    def cleanest(self) -> CleanRun | None:
        """The run that cleared the most floors without a hit; None if there is none, or if its
        file can't be read just now. Held once it was read, as the best is."""
        if self._cleanest_known:  # without the lock: a write of it may be waiting for the disk
            return self._cleanest
        with self._cleanest_lock:
            return self._load_cleanest()

    def _load_cleanest(self) -> CleanRun | None:
        if self._cleanest_known:
            return self._cleanest
        try:
            record = json.loads(self.cleanest_path.read_text(encoding="utf-8"))
            run = record["run"]
            self._cleanest = CleanRun(
                **{**record, "run": Run(**{**run, "moves": tuple(run["moves"])})}
            )
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            self._cleanest = None
        except OSError:
            return None  # busy: whoever asks next tries again
        self._cleanest_known = True
        return self._cleanest

    def is_cleaner(self, run: CleanRun) -> bool:
        """Whether ``run`` is cleaner than the one kept. No, if that can't be read just now."""
        kept = self.cleanest()
        return self._cleanest_known and run.cleaner(kept)

    def save_cleanest(self, run: CleanRun) -> bool:
        """Keep ``run`` if it is the cleanest so far; whether it is."""
        if not self.is_cleaner(run):
            return False
        self.replace_cleanest(run)
        return True

    def replace_cleanest(self, run: CleanRun | None) -> None:
        """Keep ``run`` in place of the one there is, whichever is cleaner; None: keep none."""
        with self._cleanest_lock:
            if run is not None or is_there(self.cleanest_path):
                self._keep(self.cleanest_path, None if run is None else asdict(run))
            self._cleanest, self._cleanest_known = run, True

    def _load_best(self) -> Run | None:
        """Read from the disk once, then held: the window asks several times a second, and on
        Windows a file being read can't be replaced. Not waited for if it is busy, since the
        window's thread asks: whoever asks next tries again."""
        if self._best_known:
            return self._best
        try:
            self._best, self._best_written = _read_run(self.best_path), True
        except FileNotFoundError:
            self._best, self._best_written = self._best_kept(), False
        except OSError as exc:  # there may be one: not known, so nothing may replace it
            raise StorageError(f"the best run can't be read: {exc}") from exc
        except (ValueError, TypeError, KeyError):  # forgotten, or damaged
            self._best, self._best_written = None, True
        self._best_known = True
        return self._best

    def _best_kept(self, *, points_only: bool = False) -> Run | None:
        """The best of the kept runs, where none was marked yet (0.2.0rc12 and before); not
        one from before the starting point was saved, whose moves do not play from it."""
        best: Run | None = None
        try:
            since = self.start_path.stat().st_mtime if is_there(self.start_path) else 0.0
            for path in self._run_files():
                with contextlib.suppress(FileNotFoundError, ValueError, TypeError, KeyError):
                    run = _read_run(path)
                    if points_only and run.found:
                        continue
                    if path.stat().st_mtime >= since and _better(run, best):
                        best = run
        except OSError as exc:  # one is busy, and it may be the best: not known yet
            raise StorageError(f"the kept runs can't be read: {exc}") from exc
        return best

    def _write_best(self, run: Run | None) -> None:
        temp = self.best_path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(None if run is None else asdict(run)), encoding="utf-8")
            # Not for long: every copy's try may wait for this, and the next one makes it good.
            patiently(lambda: temp.replace(self.best_path), tries=4)
        except OSError as exc:
            raise StorageError(f"the best run can't be saved: {exc}") from exc
        self._best_written = True

    def runs(self) -> list[tuple[str, Run]]:
        """The kept runs, newest first; a damaged file is left out."""
        found = []
        for path in reversed(self._run_files()):
            try:
                found.append((path.stem, _read_run(path)))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return found

    def keep_run(self, run_id: str, to: Path) -> Path:
        """Copy a run into the folder ``to`` (made if need be), out of reach of the tidying."""
        path = self.runs_folder / f"{run_id}.json"
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id) or not path.is_file():
            raise StorageError(f"there is no run {run_id!r} any more")
        try:
            to.mkdir(parents=True, exist_ok=True)
            return Path(shutil.copy2(path, to / f"{self.game.key}-run-{run_id}.json"))
        except OSError as exc:
            raise StorageError(f"the run can't be copied: {exc}") from exc

    # --- learning put aside (T-812) -----------------------------------------------------------

    def put_aside(self) -> Path:
        """Move the learner's file, the curve, the best run and the kept runs to a folder of
        their own, so that the game's learning begins afresh; that folder. The starting point
        and what the lab found stay: both are still so. The learner's file goes last: until
        it has gone, whoever asks again finishes the same move."""
        n = 1
        while is_there(self.root / f"before-{n}" / self.checkpoint_path.name):
            n += 1
        aside = self.root / f"before-{n}"
        runs = aside / self.runs_folder.name
        self.times_put_aside += 1  # first: a try under way asks before it is kept
        try:
            runs.mkdir(parents=True, exist_ok=True)
            if is_there(self.start_path):  # the runs play back from it and from no other
                shutil.copy2(self.start_path, aside / self.start_path.name)
            for path in self._run_files():
                _move(path, runs)
            _move(self.curve_path, aside)
            with self._best_lock:
                _move(self.best_path, aside)
                self._best, self._best_known, self._best_written = None, True, True
            _move(self.cleanest_path, aside)
            self._cleanest, self._cleanest_known = None, True
            _move(self.checkpoint_path, aside)
        except OSError as exc:
            raise StorageError(f"the learning so far can't be put aside: {exc}") from exc
        return aside

    # --- what the lab found (T-811) -----------------------------------------------------------

    def save_found(self, records: list[dict[str, int] | None]) -> None:
        """Keep these records of a game's ground in place of those kept before."""
        self._keep(self.found_path, records)

    def save_foe(self, record: dict[str, int] | None) -> None:
        """Keep this record of a foe's health (T-833), or that there is none, in place of the
        one kept before."""
        self._keep(self.foe_path, record)

    @staticmethod
    def _keep(path: Path, records: object) -> None:
        temp = path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(records), encoding="utf-8")
            patiently(lambda: temp.replace(path))
        except OSError as exc:
            raise StorageError(f"what the lab found can't be saved: {exc}") from exc

    def found(self, *, wait: bool = False) -> object:
        """What was kept of the ground, as it was read and not checked; None if there is nothing
        to read. ``wait``: for a file that is busy, and an error if it stays so."""
        return self._kept(self.found_path, wait)

    def foe(self, *, wait: bool = False) -> object:
        """What was kept of a foe's health, as ``found``."""
        return self._kept(self.foe_path, wait)

    @staticmethod
    def _kept(path: Path, wait: bool) -> object:
        def read() -> object:
            return json.loads(path.read_text(encoding="utf-8"))

        try:
            return patiently(read) if wait else read()
        except (FileNotFoundError, ValueError):
            return None
        except OSError as exc:
            if not wait:
                return None
            raise StorageError(f"what the lab found can't be read: {exc}") from exc

    # --- the disk -----------------------------------------------------------------------------

    def size_bytes(self) -> int:
        """The bytes this game's folder holds now. A file may go while the folder is being
        sized (the learner renames its half-written save): it is then not counted."""
        total = 0
        for path in self.root.rglob("*"):
            with contextlib.suppress(OSError):
                if path.is_file():
                    total += path.stat().st_size
        return total

    def trim(self, cap: int = DISK_CAP) -> int:
        """Bring the folder under ``cap`` bytes if deleting leftovers and old runs can; the
        bytes freed."""
        _whole(cap, "the cap")
        freed = 0
        for path in [*self.root.rglob("*.tmp"), *self._run_files()]:
            if self.size_bytes() <= cap:
                break
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            freed += size
        return freed
