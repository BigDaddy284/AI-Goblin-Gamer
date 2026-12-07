"""T-729 Part G, moved on by T-731 (AC 7), by T-734 (Part G), by T-736 (AC 8), by T-739
(AC 5) and by T-741 (AC 7): the version is 0.1.0rc17, and the Windows build's zip is named
for it (G1)."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version

from assemble import release_name

from ai_goblin_gamer import __version__


def test_g1_the_version_is_0_1_0rc17() -> None:
    assert __version__ == "0.1.0rc17"
    assert release_name(__version__) == "AI-Goblin-Gamer-0.1.0rc17"
    said = subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert said.stdout.strip() == "ai-goblin-gamer 0.1.0rc17"


def test_g1_the_installed_metadata_says_so_too() -> None:
    assert version("ai-goblin-gamer") == "0.1.0rc17"
