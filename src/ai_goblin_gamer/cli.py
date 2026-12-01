"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ai_goblin_gamer import __version__

PROG = "ai-goblin-gamer"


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
    parser.add_argument("--close-after-ms", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code.

    argparse handles ``--version``, ``--help`` and bad arguments by raising
    ``SystemExit`` with the right code, which ``python -m`` turns into the exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.window:
        # Imported here so the command line works without loading Qt.
        from ai_goblin_gamer.ui.app import run_window  # noqa: PLC0415

        return run_window(close_after_ms=args.close_after_ms)
    print(f"{PROG} {__version__}")
    print("Run with --help for options.")
    return 0
