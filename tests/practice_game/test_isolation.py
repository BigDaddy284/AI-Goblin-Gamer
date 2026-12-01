"""The lab must never reach into the practice game, and the practice game stands alone."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sources(folder: str) -> list[Path]:
    files = sorted((ROOT / folder).rglob("*.py"))
    assert files, f"no sources found under {folder}"
    return files


def test_lab_never_mentions_practice_game() -> None:
    offenders = [
        p
        for p in sources("src/ai_goblin_gamer")
        if "practice_game" in p.read_text() or "practice_adapter" in p.read_text()
    ]
    assert offenders == []


def test_practice_game_does_not_import_lab() -> None:
    imports_lab = re.compile(r"^\s*(from|import)\s+ai_goblin_gamer\b", re.MULTILINE)
    offenders = [p for p in sources("practice/practice_game") if imports_lab.search(p.read_text())]
    assert offenders == []
