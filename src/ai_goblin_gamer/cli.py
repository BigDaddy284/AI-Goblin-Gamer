"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import DEFAULT_PORT, BizHawkAdapter, bridge_script
from ai_goblin_gamer.storage import default_folder

if TYPE_CHECKING:
    from ai_goblin_gamer.player.demonstration import DemoSettings

PROG = "ai-goblin-gamer"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_LINE_MOST = 4000  # characters of a message in the app's log; more are cut, and counted


class _AppLogHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """The app's own log handler, so it is added only once."""


class _CutFormatter(logging.Formatter):
    """The app log's format, with any message longer than ``LOG_LINE_MOST`` characters cut as
    the console cuts its lines (T-712). Only this handler's text is cut: the record itself is
    left as it is for every other handler. A traceback is written whole."""

    def __init__(self, fmt: str, cut: Callable[[str, int], str]) -> None:
        super().__init__(fmt)
        self._cut = cut

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 - logging's name
        message = record.message
        if len(message) > LOG_LINE_MOST:
            record = logging.makeLogRecord(record.__dict__)  # a copy: the record is shared
            record.message = self._cut(message, LOG_LINE_MOST)
        return super().formatMessage(record)


def log_to_stderr() -> logging.Handler:
    """Send the app's log (INFO and up) to standard error, once: to ``app.log`` when the window
    was double-clicked (T-621b), to the command prompt otherwise."""
    log = logging.getLogger("ai_goblin_gamer")
    for handler in log.handlers:
        if isinstance(handler, _AppLogHandler):
            return handler
    # Imported here so the command line works without loading the lab.
    from ai_goblin_gamer.ui.console import cut  # noqa: PLC0415

    handler = _AppLogHandler(sys.stderr)
    handler.setFormatter(_CutFormatter(LOG_FORMAT, cut))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    return handler


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a port number: {text!r}") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be 1-65535, got {port}")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "AI Goblin Gamer: learns a retro game purely from the game itself, "
            "then plays and proves the challenges you set."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    parser.add_argument("--window", action="store_true", help="open the main window")
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"loopback port EmuHawk connects to (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--export-bridge",
        metavar="FOLDER",
        type=Path,
        help="write goblin_bridge.lua (the EmuHawk script) into FOLDER",
    )
    parser.add_argument(
        "--check-bizhawk",
        metavar="REPORT",
        type=Path,
        help="run the real-emulator check against EmuHawk and write a report to REPORT",
    )
    parser.add_argument(
        "--demonstrate",
        metavar="REPORT",
        type=Path,
        help=(
            "run the first demonstration (learn the loaded game, make and test an "
            "infinite-lives cheat, then play and prove a no-cheats challenge) against EmuHawk "
            "and write a report to REPORT"
        ),
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="check this copy of the app has everything it needs and that each part works",
    )
    parser.add_argument("--practice-engine", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--card-search", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--close-after-ms", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911 - one a flag
    """Run the CLI. Returns the process exit code.

    argparse handles ``--version``, ``--help`` and bad arguments by raising
    ``SystemExit`` with the right code, which ``python -m`` turns into the exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.practice_engine:  # a practice copy's program, started by the app itself (T-816)
        from ai_goblin_gamer.adapters.nes_engine import main as practise  # noqa: PLC0415

        return practise()
    if args.card_search:  # what asks the graphics card, started by the app itself (T-844)
        from ai_goblin_gamer.adapters.swift.program import main as ask_card  # noqa: PLC0415

        return ask_card()
    if args.export_bridge is not None:
        folder: Path = args.export_bridge
        if not folder.is_dir():
            parser.error(f"not a folder: {folder}")
        target = folder / "goblin_bridge.lua"
        target.write_text(bridge_script(), encoding="utf-8")
        print(f"Wrote {target}")
        print(f"Start EmuHawk with --socket_ip=127.0.0.1 --socket_port={args.port}")
        print("then open goblin_bridge.lua in its Lua Console (Tools > Lua Console).")
        return 0
    if args.self_check:
        return run_self_check(default_folder())
    if args.check_bizhawk is not None:
        log_to_stderr()
        return check_bizhawk(args.port, args.check_bizhawk)
    if args.demonstrate is not None:
        log_to_stderr()
        return demonstrate_bizhawk(args.port, args.demonstrate)
    if args.window:
        log_to_stderr()
        # Imported here so the command line works without loading Qt.
        from ai_goblin_gamer.ui.app import run_window  # noqa: PLC0415

        port = args.port
        return run_window(lambda: BizHawkAdapter(port=port), close_after_ms=args.close_after_ms)
    print(f"{PROG} {__version__}")
    print("Run with --help for options.")
    return 0


def run_self_check(folder: Path) -> int:
    """Check this copy of the app (T-621a): one line per check; 0 only when all pass."""
    # Imported here so the command line works without loading Qt.
    from ai_goblin_gamer.ui.self_check import self_check, summary  # noqa: PLC0415

    print(f"{PROG} {__version__}: checking this copy of the app", flush=True)
    checks = self_check(folder)
    for check in checks:
        print(check.line(), flush=True)
    print(summary(checks), flush=True)
    return 0 if all(check.passed for check in checks) else 1


def check_bizhawk(
    port: int, report: Path, *, wait: float = 600.0, close_wait: float = 180.0
) -> int:
    """The real-emulator check (T-119), run by the person on their own PC."""
    from ai_goblin_gamer.adapters.bizhawk_check import run_checks, wait_for_loss  # noqa: PLC0415

    lines: list[str] = []

    def say(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    adapter = BizHawkAdapter(port=port, accept_timeout=wait)
    passed = False
    try:
        listening = adapter.start_listening()
        say(f"{PROG} {__version__}: real-emulator check")
        say(f"Waiting for EmuHawk on 127.0.0.1 port {listening} (up to {wait / 60:.0f} minutes).")
        say(f"Start EmuHawk with --socket_ip=127.0.0.1 --socket_port={listening}, load a game")
        say("you own, then open goblin_bridge.lua in Tools > Lua Console.")
        adapter.connect()
        say("EmuHawk connected. The game will be paused, stepped and restarted during the check.")
        results = run_checks(adapter, say)
        say(f"Now close EmuHawk to finish the last check (waiting up to {close_wait:.0f} s).")
        results.append(wait_for_loss(adapter, close_wait))
        say(results[-1].line())
        failed = [r for r in results if r.outcome == "FAIL"]
        say(
            f"Done: {len(results) - len(failed)} of {len(results)} checks without a failure"
            + (f"; {len(failed)} failed." if failed else ".")
        )
        passed = not failed
    except Exception as exc:  # report anything, so the person can send it back
        say(f"The check stopped: {exc}")
    finally:
        adapter.close()
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report written to {report}")
    return 0 if passed else 1


def demonstrate_bizhawk(
    port: int, report: Path, *, wait: float = 600.0, settings: DemoSettings | None = None
) -> int:
    """DESIGN.md §10 on the game loaded in EmuHawk, run by the person on their own PC."""
    from ai_goblin_gamer.player.demonstration import demonstrate  # noqa: PLC0415

    lines: list[str] = []

    def say(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    adapter = BizHawkAdapter(port=port, accept_timeout=wait)
    complete = False
    try:
        listening = adapter.start_listening()
        say(f"{PROG} {__version__}: first demonstration")
        say(f"Waiting for EmuHawk on 127.0.0.1 port {listening} (up to {wait / 60:.0f} minutes).")
        say(f"Start EmuHawk with --socket_ip=127.0.0.1 --socket_port={listening}, load a game")
        say("you own, then open goblin_bridge.lua in Tools > Lua Console.")
        adapter.connect()
        say("EmuHawk connected. The lab will restart the game and play it on its own.")
        result = demonstrate(adapter, settings=settings, say=say)
        done = sum(1 for step in result.steps if step.outcome.value == "done")
        say(f"Done: {done} of {len(result.steps)} steps done.")
        complete = result.complete
    except Exception as exc:  # report anything, so the person can send it back
        say(f"The demonstration stopped: {exc}")
    finally:
        adapter.close()
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report written to {report}")
    return 0 if complete else 1
