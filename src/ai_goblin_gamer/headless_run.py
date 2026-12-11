"""The seven steps on a game played here, without a window (T-747, T-747b).

    python -m ai_goblin_gamer.headless_run --rom PATH --store FOLDER [--log FILE]
        [--practise-frames N] [--setback-frames A,B] [--emulator auto|cynes|retro]

Connects a test emulator on our side (A-033) to the game file at PATH: ``RetroAdapter``
(stable-retro, Linux only) or ``HeadlessAdapter`` (cynes); ``auto``, the default, takes
stable-retro when it is installed and cynes otherwise, and the log's first line names the one
used. It runs the same seven steps the window runs (``player.demonstration.demonstrate``), keeps
what is learned in FOLDER as the app keeps it (the game's notebook file, its network, its
cheats and counted runs; what was kept before is picked up), logs as the app does (to FILE, or
to the console) and prints each step's outcome. Before the lab starts, the runner stands in for
the user (T-751b): it powers the game on and searches its way into play with the old way-in
search (``reach_play``), and the lab takes over from the moment it reaches. The exit code is 0
when the run finished without an error, whatever the steps' outcomes; otherwise it is not 0 and
one line says why.

For the threads that build and check the lab: the Windows app doesn't carry it. It sits beside
``cli.py``, outside the lab's layers; no lab module imports either test emulator's adapter.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.challenges import save_counted_run
from ai_goblin_gamer.cheats import load_cheats, save_cheats
from ai_goblin_gamer.cli import LOG_FORMAT, _CutFormatter, log_to_stderr
from ai_goblin_gamer.core import GoblinError
from ai_goblin_gamer.player import imagining
from ai_goblin_gamer.player.demonstration import (
    Demonstration,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.console import batch_lines, cut
from ai_goblin_gamer.understanding import FIND_ROUNDS, Finding, Notebook, reach_play

PROG = "ai_goblin_gamer.headless_run"
LOG = logging.getLogger("ai_goblin_gamer.headless_run")

# The test emulators: the name on the command line, the name the log gives it, and the name
# its errors give it. ``auto`` takes the first one installed.
EMULATORS: dict[str, tuple[str, str]] = {
    "retro": ("stable-retro", "retro"),
    "cynes": ("cynes", "headless"),
}
AUTO = "auto"

PROGRESS_S = 60.0  # the log says where the run is each time this much of it has gone by
BATCH = 200  # findings logged and kept at most at once
BATCH_S = 0.25  # seconds after the last batch that the findings waiting are logged and kept


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m {PROG}",
        description=(
            "Run the seven steps on an NES game file with the headless test emulator, "
            "without a window."
        ),
    )
    parser.add_argument("--rom", required=True, type=Path, help="the game file to play")
    parser.add_argument(
        "--store",
        required=True,
        type=Path,
        help="the folder the game's notebook is kept in (made if it doesn't exist)",
    )
    parser.add_argument(
        "--log", type=Path, default=None, help="write the log to FILE (default: the console)"
    )
    parser.add_argument(
        "--emulator",
        choices=(AUTO, *EMULATORS),
        default=AUTO,
        help=(
            "the test emulator: retro (stable-retro, Linux only), cynes, or auto (the "
            "default): stable-retro when it is installed, otherwise cynes"
        ),
    )
    parser.add_argument(
        "--practise-frames",
        type=int,
        default=None,
        metavar="N",
        help="frames the network practises without cheats in step 3",
    )
    parser.add_argument(
        "--setback-frames",
        default=None,
        metavar="A,B",
        help=(
            "the frames of each long play of step 2's setback finder, in turn "
            "(default: the app's, " + ",".join(str(f) for f in FIND_ROUNDS) + ")"
        ),
    )
    return parser


def setback_frames(text: str) -> tuple[int, ...] | None:
    """The rounds ``--setback-frames`` gives: one or more whole numbers of at least 1, with
    commas between; None when the text is not that."""
    parts = text.split(",")
    if not all(p.strip().isascii() and p.strip().isdigit() for p in parts):
        return None
    rounds = tuple(int(p) for p in parts)
    return rounds if all(f >= 1 for f in rounds) else None


def _played(frames: int, seconds: float) -> str:
    """What a run played and its pace, as the window's log says it."""
    if seconds <= 0:
        return f"{frames} frames"
    return f"{frames} frames in {seconds:.1f} s, {frames / seconds:.0f} a second"


def _log_to(path: Path | None) -> logging.Handler:
    """The app's log, to ``path`` (in the app's own format) or to the console."""
    if path is None:
        return log_to_stderr()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(_CutFormatter(LOG_FORMAT, cut))
    log = logging.getLogger("ai_goblin_gamer")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    return handler


class _Watch:
    """What the window's worker logs as the lab plays (``ui/lab_worker.py``): what the lab
    says, a line each minute with what it is doing, the frames played and the pace, the
    findings recorded in batches, the choices it makes."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.began = self._told = clock()
        self.watched = 0
        self.imagined = 0  # of those, the frames of futures the lab was imagining
        self._told_at = 0
        self._said = ""
        self.notebook: Notebook | None = None  # the lab's notebook, watched for the log
        self._waiting: list[Finding] = []
        self._handed = self.began
        self.keep: Callable[[list[Finding]], None] = lambda _: None

    def frames(self, _frame: object, count: int) -> None:
        """An adapter frame watcher: every frame the lab plays, imagined ones too."""
        self.watched += count
        if imagining():
            self.imagined += count
        self._due()

    def said(self, text: str) -> None:
        lines = text.splitlines()
        self._said = lines[0] if len(lines) > 1 else text
        self._due()

    def decide(self, text: str) -> None:
        LOG.info("Decided: %s", text)
        self._due()

    def look(self, notebook: Notebook) -> None:
        """Log each finding recorded in ``notebook`` from now on (the newest the lab has)."""
        self.release()
        notebook.watch(self._recorded)
        self.notebook = notebook

    def release(self) -> None:
        """Log and keep every finding still waiting, and stop watching the notebook."""
        self.hand_over()
        if self.notebook is not None and self.notebook.watcher == self._recorded:
            self.notebook.watch(None)
        self.notebook = None

    def _recorded(self, finding: Finding) -> None:
        self._waiting.append(finding)
        if len(self._waiting) >= BATCH:
            self.hand_over()
        else:
            self._due()

    def hand_over(self) -> None:
        if not self._waiting:
            return
        batch, self._waiting = self._waiting, []
        self._handed = self._clock()
        for line in batch_lines(batch):
            LOG.info("Recorded: %s", line)
        self.keep(batch)

    def _due(self) -> None:
        now = self._clock()
        if self._waiting and now - self._handed >= BATCH_S:
            self.hand_over()
        if now - self._told >= PROGRESS_S:
            frames, seconds = self.watched - self._told_at, now - self._told
            thinking = f" ({self.imagined} of them thinking ahead)" if self.imagined else ""
            LOG.info(
                "Still at work after %d min%s %d frames played so far%s, %d in the last %s "
                "(%.0f a second)",
                (now - self.began) // 60,
                f": {self._said}." if self._said else ".",
                self.watched,
                thinking,
                frames,
                "minute" if seconds < 2 * PROGRESS_S else f"{seconds / 60:.0f} minutes",
                frames / seconds,
            )
            self._told, self._told_at = now, self.watched

    def played(self) -> str:
        return _played(self.watched, self._clock() - self.began)


class _StoppedError(Exception):
    """The run can't go on: one line says why."""


def choose(emulator: str) -> str:
    """The test emulator to use for ``emulator`` (a name of ``EMULATORS`` or ``auto``):
    ``auto`` is stable-retro when it is installed, otherwise cynes."""
    if emulator != AUTO:
        return emulator
    from ai_goblin_gamer.adapters import retro  # noqa: PLC0415

    return "retro" if retro.available() else "cynes"


def _adapter(emulator: str, rom: Path) -> EmulatorAdapter:
    """A new adapter of the test emulator ``emulator`` for the game file ``rom``."""
    if emulator == "retro":
        from ai_goblin_gamer.adapters.retro import RetroAdapter  # noqa: PLC0415

        return RetroAdapter(rom)
    from ai_goblin_gamer.adapters.headless import HeadlessAdapter  # noqa: PLC0415

    return HeadlessAdapter(rom)


def _open(
    rom: Path, store_folder: Path, emulator: str = "cynes"
) -> tuple[EmulatorAdapter, GameStore]:
    """The connected test emulator and the game's store; ``_StoppedError`` if either can't be
    had."""
    try:
        adapter = _adapter(emulator, rom)
    except GoblinError as exc:
        raise _StoppedError(str(exc)) from exc
    try:
        adapter.connect()
        game = adapter.game_id()
    except GoblinError as exc:
        called = EMULATORS[emulator][1]
        raise _StoppedError(f"the {called} emulator can't run {rom}: {exc}") from exc
    try:
        return adapter, GameStore(store_folder, game)
    except GoblinError as exc:
        adapter.disconnect()
        raise _StoppedError(str(exc)) from exc


def _keep(store: GameStore, result: Demonstration, known: Notebook | None) -> None:
    """Keep what the run learned as the window keeps it when the lab's work ends: the
    notebook (its newer findings standing, the rest kept from before), the cheats, the
    counted runs."""
    notebook = result.notebook
    if notebook is not None:
        if known is not None:
            for finding in known:
                if notebook.get(finding.subject) is None:
                    notebook.record(finding)
        notebook.save(store)
    cheats = {c.id: c for c in load_cheats(store)}
    if result.cheat is not None:
        cheats[result.cheat.id] = result.cheat
    save_cheats(store, cheats.values())
    for counted in (result.run, result.cheated):
        if counted is not None:
            save_counted_run(store, counted)


def stand_in_line(presses: int, frame: int) -> str:
    """The one line saying how the runner stood in for the user (T-751b)."""
    return (
        "The runner stands in for the user: it powered the game on and searched its way into "
        f"play ({presses} press(es), frame {frame}); the lab takes over from there"
    )


def _stand_in(adapter: EmulatorAdapter) -> None:
    """The runner stands in for the user (T-751b): it powers the game on and searches its way
    into play, so the lab takes over from there; ``_StoppedError`` on an error."""
    try:
        adapter.power_on()
        way = reach_play(adapter)
    except GoblinError as exc:
        raise _StoppedError(f"the runner couldn't bring the game to play: {exc}") from exc
    line = stand_in_line(len(way.presses), way.reached.number)
    LOG.info("%s", line)
    print(line, flush=True)


def _demonstrate(
    adapter: EmulatorAdapter, store: GameStore, settings: DemoSettings
) -> Demonstration:
    """The seven steps, logged as the window's worker logs them; ``_StoppedError`` on an error."""
    try:
        kept = Notebook.load(store)
    except GoblinError as exc:
        raise _StoppedError(f"what was kept for this game can't be read: {exc}") from exc
    known = kept if len(kept) else None
    watch = _Watch()

    def keep(batch: list[Finding]) -> None:  # as the window keeps each batch, at once
        if watch.notebook is not None:
            watch.notebook.save_findings(store, [f.subject for f in batch])

    def say(text: str) -> None:
        LOG.info("Lab: %s", text)
        watch.said(text)
        print(text, flush=True)

    watch.keep = keep
    _stand_in(adapter)
    LOG.info("The lab starts")
    adapter.watch_frames(watch.frames)
    try:
        result = demonstrate(
            adapter,
            settings=settings,
            say=say,
            look=watch.look,
            decide=watch.decide,
            known=known,
            now=watch.said,
            store=store,
        )
        watch.release()
    except Exception as exc:  # said in one line, the whole story in the log
        LOG.exception("The lab failed after %s", watch.played())
        watch.release()
        raise _StoppedError(f"the run stopped with an error: {type(exc).__name__}: {exc}") from exc
    finally:
        if adapter.is_connected:
            adapter.watch_frames(None)
    LOG.info("The lab finished after %s", watch.played())
    try:
        _keep(store, result, known)
    except GoblinError as exc:
        raise _StoppedError(f"what was learned can't be kept: {exc}") from exc
    return result


def run(
    rom: Path,
    store_folder: Path,
    *,
    practise_frames: int | None = None,
    setback_rounds: tuple[int, ...] | None = None,
    log_file: bool = False,
    emulator: str = AUTO,
) -> int:
    """Run the seven steps on ``rom`` with the test emulator ``emulator`` (see ``choose``),
    keeping what is learned in ``store_folder``: 0 when the run finished without an error,
    whatever the steps' outcomes. With ``log_file`` the log goes to a file, and the line that
    ends a failed run goes there too."""
    chosen = choose(emulator)
    try:
        settings = DemoSettings()
        if practise_frames is not None:
            settings = dataclasses.replace(settings, practise_frames=practise_frames)
        if setback_rounds is not None:
            settings = dataclasses.replace(settings, setback_rounds=setback_rounds)
        adapter, store = _open(rom, store_folder, chosen)
    except (GoblinError, _StoppedError) as exc:
        return _fail(str(exc), log_file=log_file)
    LOG.info("The test emulator: %s", EMULATORS[chosen][0])  # the log's first line
    game = adapter.game_id()
    print(
        f"{PROG} {__version__}: the seven steps on {game.system} game {game.digest}, "
        f"with {EMULATORS[chosen][0]}",
        flush=True,
    )
    try:
        result = _demonstrate(adapter, store, settings)
    except _StoppedError as exc:
        return _fail(str(exc), log_file=log_file)
    finally:
        store.close()
        adapter.disconnect()
    done = sum(1 for step in result.steps if step.outcome is StepOutcome.DONE)
    print(f"Done: {done} of {len(result.steps)} steps done.", flush=True)
    print(f"Kept in {store.path}", flush=True)
    return 0


def _fail(text: str, *, log_file: bool) -> int:
    if log_file:  # on the console the line below is the one
        LOG.error("%s", text)
    print(f"{PROG}: {text}", file=sys.stderr, flush=True)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.practise_frames is not None and args.practise_frames < 1:
        parser.error("--practise-frames must be a whole number of at least 1")
    rounds = None if args.setback_frames is None else setback_frames(args.setback_frames)
    if args.setback_frames is not None and rounds is None:
        parser.error("--setback-frames must be whole numbers of at least 1, with commas between")
    try:
        args.store.mkdir(parents=True, exist_ok=True)
        handler = _log_to(args.log)
    except OSError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr, flush=True)
        return 1
    try:
        return run(
            args.rom,
            args.store,
            practise_frames=args.practise_frames,
            setback_rounds=rounds,
            log_file=args.log is not None,
            emulator=args.emulator,
        )
    finally:
        if args.log is not None:
            logging.getLogger("ai_goblin_gamer").removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
