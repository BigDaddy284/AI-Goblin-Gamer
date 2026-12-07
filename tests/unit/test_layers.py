"""Static architecture checks (ARCHITECTURE.md §1, CLAUDE.md §2b and §5).

Dependencies point downward only, storage sits beside the layers, and nothing but the cheat
system may write game memory.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = "ai_goblin_gamer"
SOURCE = Path(__file__).resolve().parents[2] / "src" / PACKAGE

LAYERS = {
    "": 1,  # the package root: version and the offline guard
    "core": 1,
    "adapters": 2,
    "observation": 3,
    "understanding": 4,
    "cheats": 5,
    "challenges": 6,
    "player": 7,
    "ui": 8,
    "cli": 9,
    "__main__": 9,
    "headless_run": 9,  # the runner of the test emulator on our side, beside cli (T-747)
}
STORAGE = "storage"


def part_of(module: str) -> str | None:
    """The top-level part of the package a dotted module name belongs to."""
    if module == PACKAGE:
        return ""
    if not module.startswith(PACKAGE + "."):
        return None
    return module.split(".")[1]


def imported_modules(tree: ast.AST) -> list[tuple[int, str | None]]:
    """(line, module) for every import; module None marks a relative import."""
    found: list[tuple[int, str | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.lineno, None if node.level else node.module))
    return found


def import_violations(source_part: str, path: str, code: str) -> list[str]:
    tree = ast.parse(code)
    problems = []
    for line, module in imported_modules(tree):
        where = f"{path}:{line}"
        if module is None:
            problems.append(f"{where}: relative import; use absolute imports")
            continue
        target = part_of(module)
        if target is None:
            continue  # outside the lab package
        if target not in LAYERS and target != STORAGE:
            problems.append(f"{where}: {module} is in no known layer; add it to the table")
            continue
        if source_part == STORAGE:
            if target not in ("", "core", STORAGE):
                problems.append(f"{where}: storage may use only core, not {module}")
        elif target == STORAGE:
            if LAYERS[source_part] < LAYERS["observation"]:
                problems.append(f"{where}: layer {source_part!r} may not use storage")
        elif LAYERS[target] > LAYERS[source_part]:
            problems.append(
                f"{where}: {source_part!r} (layer {LAYERS[source_part]}) imports {module} "
                f"(layer {LAYERS[target]}); dependencies must point downward"
            )
    return problems


def write_violations(source_part: str, path: str, code: str) -> list[str]:
    problems = []
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = node.func.attr
        if name == "write_memory" and source_part not in ("adapters", "cheats"):
            problems.append(f"{path}:{node.lineno}: only the cheat system may write memory")
        if name == "_do_write_memory" and source_part != "adapters":
            problems.append(f"{path}:{node.lineno}: only adapters may call _do_write_memory")
    return problems


def check(source_part: str, code: str) -> list[str]:
    if source_part not in LAYERS and source_part != STORAGE:
        return [f"{source_part}: not in the layer table"]
    return import_violations(source_part, "x.py", code) + write_violations(
        source_part, "x.py", code
    )


# --- the checker itself -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("part", "code"),
    [
        ("observation", "from ai_goblin_gamer.adapters import EmulatorAdapter"),
        ("observation", "from ai_goblin_gamer.observation.recording import Recorder"),
        ("observation", "import numpy as np"),
        ("ui", "from ai_goblin_gamer.core import Frame\nimport ai_goblin_gamer.observation"),
        ("cli", "from ai_goblin_gamer.ui.app import run_window"),
        ("core", "from ai_goblin_gamer import __version__"),
        ("understanding", "from ai_goblin_gamer.storage import Store"),
        ("storage", "from ai_goblin_gamer.core import GameId"),
        ("cheats", "adapter.write_memory('RAM', 0, b'1', source='c')"),
        ("adapters", "self._do_write_memory(r, a, d)"),
    ],
)
def test_allowed(part: str, code: str) -> None:
    assert check(part, code) == []


@pytest.mark.parametrize(
    ("part", "code", "message"),
    [
        ("observation", "from ai_goblin_gamer.understanding import x", "downward"),
        ("core", "def f():\n    from ai_goblin_gamer.adapters import base", "downward"),
        ("observation", "import ai_goblin_gamer.ui as screen", "downward"),
        (
            "adapters",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from ai_goblin_gamer.observation import Recording",
            "downward",
        ),
        ("observation", "from .recording import Recorder", "relative"),
        ("observation", "from ai_goblin_gamer.mystery import x", "no known layer"),
        ("storage", "from ai_goblin_gamer.observation import Recording", "only core"),
        ("adapters", "from ai_goblin_gamer.storage import Store", "may not use storage"),
        ("observation", "adapter.write_memory('RAM', 0, b'1', source='x')", "cheat system"),
        ("ui", "self.adapter.write_memory(*args)", "cheat system"),
        ("cheats", "adapter._do_write_memory('RAM', 0, b'1')", "only adapters"),
        ("mystery", "", "layer table"),
    ],
)
def test_refused(part: str, code: str, message: str) -> None:
    problems = check(part, code)
    assert problems
    assert any(message in p for p in problems)


# --- the real tree ------------------------------------------------------------------------


def test_source_tree_follows_the_layers() -> None:
    files = sorted(SOURCE.rglob("*.py"))
    assert files
    problems: list[str] = []
    for path in files:
        relative = path.relative_to(SOURCE)
        part = (
            ""
            if len(relative.parts) == 1 and relative.stem == "__init__"
            else (relative.parts[0] if len(relative.parts) > 1 else relative.stem)
        )
        if part not in LAYERS and part != STORAGE:
            problems.append(f"{relative}: {part!r} is not in the layer table")
            continue
        code = path.read_text(encoding="utf-8")
        problems += import_violations(part, str(relative), code)
        problems += write_violations(part, str(relative), code)
    assert problems == []
