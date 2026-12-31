"""T-729 Part G, moved on by T-731 (AC 7), by T-734 (Part G), by T-736 (AC 8), by T-739
(AC 5), by T-741 (AC 7), by T-743 (AC 8), by T-746 (AC 7), by T-748d6 (AC 9), by T-748d7
(AC 9), by T-751c (AC 8), by T-751d (AC 12), by T-751e (AC 6), by T-752b (AC 13), by
T-753e (AC 7), by T-755b, by T-756b (AC 10), by T-756c (AC 7), by T-768, by T-770, by
T-783, by T-784, by T-786, by T-788, by T-790, by T-791, by T-793, by T-796, by T-798, by
T-801, by T-808, by T-817, by T-820, by T-822, by T-829 and by T-832: the version is
0.2.0rc27, and the Windows build's zip is named for it (G1)."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version

from assemble import release_name

from ai_goblin_gamer import __version__


def test_g1_the_version() -> None:
    # was: "0.2.0rc12" (T-793); rc13 shows its best run and has a page for its runs (T-796)
    assert __version__ == "0.2.0rc27"
    # was: "AI-Goblin-Gamer-0.2.0rc2"; the user asked for the short name "AIGG" (19 December
    # 2026): the long one ran into the limit on path lengths when unzipped.
    assert release_name(__version__) == "AIGG-0.2.0rc27"
    said = subprocess.run(
        [sys.executable, "-m", "ai_goblin_gamer", "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert said.stdout.strip() == "ai-goblin-gamer 0.2.0rc27"


def test_g1_the_installed_metadata_says_so_too() -> None:
    assert version("ai-goblin-gamer") == "0.2.0rc27"
