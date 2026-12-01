"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import DEFAULT_PORT, BizHawkAdapter, bridge_script

PROG = "ai-goblin-gamer"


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
    parser.add_argument("--close-after-ms", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code.

    argparse handles ``--version``, ``--help`` and bad arguments by raising
    ``SystemExit`` with the right code, which ``python -m`` turns into the exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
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
    if args.window:
        # Imported here so the command line works without loading Qt.
        from ai_goblin_gamer.ui.app import run_window  # noqa: PLC0415

        port = args.port
        return run_window(lambda: BizHawkAdapter(port=port), close_after_ms=args.close_after_ms)
    print(f"{PROG} {__version__}")
    print("Run with --help for options.")
    return 0
