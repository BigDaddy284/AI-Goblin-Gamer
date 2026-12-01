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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code.

    argparse handles ``--version``, ``--help`` and bad arguments by raising
    ``SystemExit`` with the right code, which ``python -m`` turns into the exit status.
    """
    parser = build_parser()
    parser.parse_args(argv)
    print(f"{PROG} {__version__}")
    print("Run with --help for options.")
    return 0
