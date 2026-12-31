"""Checking an install (T-621a): does this copy of the app have everything it needs?

``self_check`` tries each part the app depends on and says, in plain words, whether it works:
the version, the offline guard, the window's toolkit, the JPEG encoder that videos use (a short
video is written, read back and decoded), the EmuHawk script, the value maps, the learning
engine (which says whether it learns on the graphics card or the processor, T-768), the
program of its own that a practice copy runs as (T-816), the one that asks the graphics card for
the search (T-844; that there is no card is no fault), and the data folder. Every check
runs even when an earlier one fails, so one run shows everything that is missing. Nothing is
sent anywhere, and the data folder is left exactly as it was found.
"""

from __future__ import annotations

import re
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QByteArray
from PySide6.QtGui import QColor, QImage, QImageReader, QImageWriter
from PySide6.QtWidgets import QApplication, QLabel

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import GREETING, PROTOCOL_VERSION, bridge_script
from ai_goblin_gamer.adapters.engine import try_program
from ai_goblin_gamer.adapters.swift.program import card_line
from ai_goblin_gamer.core import InvalidValueError, offline
from ai_goblin_gamer.ui.avi import AviWriter, jpeg_size, read_avi
from ai_goblin_gamer.ui.show_recorder import jpeg_bytes
from ai_goblin_gamer.understanding.value_maps import shipped

VERSION = "Version"
OFFLINE = "Offline guard"
WINDOW = "Window toolkit"
VIDEO = "Video encoder"
SCRIPT = "EmuHawk script"
MAPS = "Value maps"
ENGINE = "Learning engine"
PRACTICE = "Practice program"
CARD = "Graphics card search"
DATA = "Data folder"
NAMES = (VERSION, OFFLINE, WINDOW, VIDEO, SCRIPT, MAPS, ENGINE, PRACTICE, CARD, DATA)
MAP_SYSTEMS = ("nes",)  # the systems whose value maps come with the app

TEST_SIZE = (160, 120)  # the test window and the test video's frames
TEST_FRAMES = 3
_VERSION_FORM = re.compile(r"\d+(\.\d+)+([a-z0-9.+-]*)")
_PROBE_TEXT = "AI Goblin Gamer self-check"


@dataclass(frozen=True, slots=True)
class Check:
    """One check: what was checked, whether it passed, and why."""

    name: str
    passed: bool
    why: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidValueError("a check needs a name")
        if not isinstance(self.passed, bool):
            raise InvalidValueError(f"passed must be True or False, got {self.passed!r}")
        if not isinstance(self.why, str) or not self.why.strip():
            raise InvalidValueError("a check must say why it passed or failed")

    def line(self) -> str:
        return f"{'PASS' if self.passed else 'FAIL'}  {self.name}: {self.why}"


class _CheckFailedError(Exception):
    """A check found a problem; the message says what, in plain words."""


def _run(name: str, check: Callable[[], str]) -> Check:
    try:
        return Check(name, True, check())
    except _CheckFailedError as exc:
        return Check(name, False, str(exc))
    except Exception as exc:  # any failure is this check's answer, not a crash
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else "no details"
        return Check(name, False, f"{type(exc).__name__}: {first}")


def _check_version(version: str) -> str:
    if not isinstance(version, str) or not _VERSION_FORM.fullmatch(version):
        raise _CheckFailedError(f"the version {version!r} is not a version number")
    return f"this is version {version}"


def _check_offline() -> str:
    if not offline.is_installed():
        raise _CheckFailedError(
            "the offline guard is not on, so the app could reach outside this computer"
        )
    return "on: the app can only connect to this computer"


def _application() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _test_picture() -> QImage:
    """A small window drawn off screen (never shown)."""
    _application()
    label = QLabel(_PROBE_TEXT)
    label.resize(*TEST_SIZE)
    picture = QImage(*TEST_SIZE, QImage.Format.Format_RGB32)
    picture.fill(QColor("white"))
    try:
        label.render(picture)
    finally:
        label.deleteLater()
    colours = {picture.pixel(x, y) for x in range(TEST_SIZE[0]) for y in range(TEST_SIZE[1])}
    if len(colours) < 2:
        raise _CheckFailedError("a window was drawn blank")
    return picture


def _check_window() -> str:
    _test_picture()
    platform = QApplication.platformName() or "an unnamed platform"
    return f"started on {platform} and drew a window off screen"


def _check_video(encode: Callable[[QImage], bytes]) -> str:
    formats = {bytes(f.data()).decode().lower() for f in QImageWriter.supportedImageFormats()}
    readable = {bytes(f.data()).decode().lower() for f in QImageReader.supportedImageFormats()}
    if "jpg" not in formats or "jpg" not in readable:
        raise _CheckFailedError("the JPEG encoder is missing, so videos can't be recorded")
    frame = encode(_test_picture())
    if jpeg_size(frame) != TEST_SIZE:
        raise _CheckFailedError("the JPEG encoder didn't make a picture of the right size")
    with tempfile.TemporaryDirectory(prefix="goblin-self-check-") as scratch:
        path = Path(scratch) / "check.avi"
        with AviWriter(path, *TEST_SIZE, fps=8) as writer:
            for _ in range(TEST_FRAMES):
                writer.add(frame)
        video = read_avi(path)
    if len(video.frames) != TEST_FRAMES:
        raise _CheckFailedError(
            f"a {TEST_FRAMES}-frame video read back with {len(video.frames)} frames"
        )
    for picture in video.frames:
        image = QImage.fromData(QByteArray(picture))
        if (image.width(), image.height()) != TEST_SIZE:  # a null image is 0 by 0
            raise _CheckFailedError("a frame of the test video couldn't be decoded")
    return f"a {TEST_FRAMES}-frame test video was written, read back and decoded"


def _check_script(script: Callable[[], str]) -> str:
    text = script()
    if not isinstance(text, str) or not text.strip():
        raise _CheckFailedError("the EmuHawk script is empty")
    greeting = GREETING.rsplit(" ", 1)[0]
    if f"local PROTOCOL = {PROTOCOL_VERSION}\n" not in text or greeting not in text:
        raise _CheckFailedError(
            f"the EmuHawk script isn't the one this version talks to (protocol {PROTOCOL_VERSION})"
        )
    return f"inside the app, protocol {PROTOCOL_VERSION} ({len(text.splitlines())} lines)"


def shipped_maps() -> int:
    """How many games' value maps are inside this copy."""
    return sum(len(shipped(system)) for system in MAP_SYSTEMS)


def _check_maps(maps: Callable[[], int]) -> str:
    count = maps()
    if not isinstance(count, int) or count < 1:
        raise _CheckFailedError("no value maps are inside this copy, so no game can be learnt")
    return f"{count} games' value maps are inside the app"


def engine_line() -> str:
    """What the learning engine says of itself. It is loaded only here, when asked."""
    from ai_goblin_gamer.player.policy import describe_engine  # noqa: PLC0415

    return describe_engine()


def _check_engine(engine: Callable[[], str]) -> str:
    try:
        return engine()
    except ImportError as exc:
        raise _CheckFailedError("the learning engine (PyTorch) is missing from this copy") from exc


def _check_practice(practice: Callable[[], None]) -> str:
    practice()
    return "this copy of the app starts it and it answers"


def _missing_folders(folder: Path) -> list[Path]:
    """``folder`` and any of its parents that aren't there yet, innermost first."""
    return [place for place in (folder, *folder.parents) if not place.exists()]


def _check_data(folder: Path) -> str:
    if folder.exists() and not folder.is_dir():
        raise _CheckFailedError(
            f"{folder} is a file, not a folder, so notebooks can't be kept there"
        )
    made = _missing_folders(folder)
    probe = folder / f".self-check-{uuid.uuid4().hex}.tmp"
    content = f"{_PROBE_TEXT} {probe.name}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe.write_text(content, encoding="utf-8")
        if probe.read_text(encoding="utf-8") != content:
            raise _CheckFailedError(f"a file written to {folder} read back differently")
    finally:
        probe.unlink(missing_ok=True)
        for place in made:  # innermost first, so each is empty when removed
            if place.is_dir():
                place.rmdir()
    return f"{folder} can be written to"


def self_check(
    folder: Path,
    *,
    version: str = __version__,
    encode: Callable[[QImage], bytes] = jpeg_bytes,
    script: Callable[[], str] = bridge_script,
    maps: Callable[[], int] = shipped_maps,
    engine: Callable[[], str] = engine_line,
    practice: Callable[[], None] = try_program,
    card: Callable[[], str] = card_line,
) -> list[Check]:
    """Run every check, in order, and return each one's answer.

    ``folder`` is the data folder the app keeps notebooks in. ``version``, ``encode``,
    ``script``, ``maps``, ``engine``, ``practice`` and ``card`` are the parts being checked;
    they are parameters so a test can make one fail.
    """
    if not isinstance(folder, Path):
        raise InvalidValueError(f"the data folder must be a Path, got {folder!r}")
    if not all(callable(part) for part in (encode, script, maps, engine, practice, card)):
        raise InvalidValueError("encode, script, maps, engine, practice and card must be callables")
    return [
        _run(VERSION, lambda: _check_version(version)),
        _run(OFFLINE, _check_offline),
        _run(WINDOW, _check_window),
        _run(VIDEO, lambda: _check_video(encode)),
        _run(SCRIPT, lambda: _check_script(script)),
        _run(MAPS, lambda: _check_maps(maps)),
        _run(ENGINE, lambda: _check_engine(engine)),
        _run(PRACTICE, lambda: _check_practice(practice)),
        _run(CARD, card),
        _run(DATA, lambda: _check_data(folder)),
    ]


def summary(checks: list[Check]) -> str:
    failed = sum(1 for check in checks if not check.passed)
    if not failed:
        return f"All {len(checks)} checks passed."
    return f"{failed} of {len(checks)} checks failed."
