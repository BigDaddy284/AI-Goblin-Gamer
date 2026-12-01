"""Entry point for the packaged Windows build: with no options it opens the window."""

import sys

from ai_goblin_gamer.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["--window"]))
