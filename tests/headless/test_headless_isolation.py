"""The test emulator stays on our side (T-747): the app works without its package (AC 6), no
lab module imports it (AC 7), and no game file is in the repository (AC 8)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import cartridge

from ai_goblin_gamer import __version__

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "ai_goblin_gamer"
LAB_PARTS = (
    "core",
    "observation",
    "understanding",
    "cheats",
    "challenges",
    "player",
    "ui",
    "storage",
)
HEADLESS = "ai_goblin_gamer.adapters.headless"
BLOCK = "import sys; sys.modules['cynes'] = None\n"  # the package as if not installed


def _python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=ROOT,
    )


# --- AC 6: without the package ------------------------------------------------------------------


def test_without_the_package_the_app_imports_and_says_its_version() -> None:
    done = _python(BLOCK + "from ai_goblin_gamer.cli import main\nmain(['--version'])")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"ai-goblin-gamer {__version__}"


def test_without_the_package_the_adapter_says_how_to_install_it(tmp_path: Path) -> None:
    rom = cartridge.write_cartridge(tmp_path)
    done = _python(
        BLOCK
        + "from ai_goblin_gamer.adapters.headless import HeadlessAdapter\n"
        + "from ai_goblin_gamer.core import AdapterError\n"
        + "try:\n    HeadlessAdapter(sys.argv[1])\n"
        + "except AdapterError as exc:\n    print(exc)\n",
        str(rom),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == (
        "the headless emulator package (cynes) is not installed; install it with: "
        "pip install -e .[dev,headless]"
    )


def test_the_app_never_loads_the_package() -> None:
    done = _python(
        "import sys\n"
        "import ai_goblin_gamer, ai_goblin_gamer.cli, ai_goblin_gamer.ui.app\n"
        "import ai_goblin_gamer.player.demonstration, ai_goblin_gamer.ui.main_window\n"
        f"import {HEADLESS}\n"  # the adapter's module alone doesn't load it either
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'cynes'))\n"
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_the_headless_tests_skip_with_the_stated_reason() -> None:
    assert cartridge.NO_PACKAGE == "the headless emulator package is not installed"
    assert cartridge.needs_headless.kwargs["reason"] == cartridge.NO_PACKAGE


# --- AC 7: no lab module imports the headless adapter -------------------------------------------


def _imports(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
            found.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def _bad(name: str) -> bool:
    return name in (HEADLESS, "cynes") or name.startswith((HEADLESS + ".", "cynes."))


def _offences(paths: list[Path]) -> list[str]:
    offences: list[str] = []
    for path in paths:
        offences.extend(f"{path}: {name}" for name in _imports(path) if _bad(name))
        if "cynes" in path.read_text(encoding="utf-8"):
            offences.append(f"{path}: names the package")
    return offences


def test_no_lab_module_imports_the_headless_adapter() -> None:
    lab = [p for part in LAB_PARTS for p in sorted((SOURCE / part).rglob("*.py"))]
    assert len(lab) > 50
    others = [p for p in sorted((SOURCE / "adapters").rglob("*.py")) if p.name != "headless.py"]
    others += [SOURCE / "__init__.py", SOURCE / "__main__.py", SOURCE / "cli.py"]
    assert _offences(lab + others) == []


def test_the_check_catches_an_import(tmp_path: Path) -> None:
    for number, code in enumerate(
        (
            f"from {HEADLESS} import HeadlessAdapter",
            "from ai_goblin_gamer.adapters import headless",
            f"import {HEADLESS}",
            "def f():\n    import cynes",
            "PACKAGE = 'cynes'",
        )
    ):
        path = tmp_path / f"x{number}.py"
        path.write_text(code, encoding="utf-8")
        assert _offences([path]), code


# --- AC 8: no game file in the repository ------------------------------------------------------


GAME_SUFFIXES = (".nes", ".fds", ".unf", ".unif", ".nsf", ".sfc", ".smc", ".z64", ".n64", ".v64")


def test_no_game_file_or_run_output_is_in_the_repository() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, cwd=ROOT, check=True, timeout=60
    ).stdout.decode("utf-8")
    files = [name for name in listed.split("\0") if name]
    assert len(files) > 100
    for name in files:
        assert not name.lower().endswith(GAME_SUFFIXES), name
        assert not name.lower().endswith((".sqlite", ".network.npz", ".log")), name
        path = ROOT / name
        if path.is_file():
            with path.open("rb") as handle:
                assert handle.read(4) != b"NES\x1a", name  # an NES cartridge image
