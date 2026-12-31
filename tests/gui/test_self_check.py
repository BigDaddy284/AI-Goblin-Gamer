"""Checking an install (T-621a): every part passes on a working copy, and a missing part fails
its own check, says why, and leaves the other checks to run."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QByteArray
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import PROTOCOL_VERSION, bridge_script
from ai_goblin_gamer.core import AdapterError, InvalidValueError, offline
from ai_goblin_gamer.player.policy import describe_engine
from ai_goblin_gamer.ui import self_check as module
from ai_goblin_gamer.ui.avi import AviFile, read_avi
from ai_goblin_gamer.ui.self_check import (
    CARD,
    DATA,
    ENGINE,
    MAPS,
    NAMES,
    OFFLINE,
    PRACTICE,
    SCRIPT,
    TEST_FRAMES,
    TEST_SIZE,
    VERSION,
    VIDEO,
    WINDOW,
    Check,
    self_check,
    summary,
)
from ai_goblin_gamer.ui.show_recorder import jpeg_bytes

pytestmark = pytest.mark.gui


def snapshot(folder: Path) -> dict[str, bytes | None]:
    """Every file and folder under ``folder``, with each file's content."""
    return {
        str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else None)
        for p in sorted(folder.rglob("*"))
    }


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {check.name: check for check in checks}


def only_failure(checks: list[Check], name: str) -> Check:
    """The one failed check, which must be ``name``; every other check still ran and passed."""
    assert [c.name for c in checks] == list(NAMES)
    failed = [c for c in checks if not c.passed]
    assert [c.name for c in failed] == [name], [c.line() for c in checks]
    return failed[0]


# --- a working copy -------------------------------------------------------------------------


def test_every_check_passes_on_this_copy(qapp: QApplication, tmp_path: Path) -> None:
    checks = self_check(tmp_path)
    assert [c.name for c in checks] == list(NAMES)
    assert all(c.passed for c in checks), [c.line() for c in checks]
    named = by_name(checks)
    assert named[VERSION].why == f"this is version {__version__}"
    assert str(tmp_path) in named[DATA].why
    assert f"{TEST_FRAMES}-frame" in named[VIDEO].why
    assert f"protocol {PROTOCOL_VERSION}" in named[SCRIPT].why
    assert QApplication.platformName() in named[WINDOW].why
    assert named[MAPS].why == "301 games' value maps are inside the app"
    assert named[ENGINE].why == describe_engine()
    # was: "All 6 checks passed." (T-621a); T-768 added the value maps and the learning engine
    assert summary(checks) == "All 10 checks passed."  # was: 8 (T-816), 9 (T-844)
    assert snapshot(tmp_path) == {}


def test_leaves_the_data_folder_as_it_was(qapp: QApplication, tmp_path: Path) -> None:
    (tmp_path / "game.json").write_bytes(b'{"kept": true}')
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "run.avi").write_bytes(b"RIFF....")
    before = snapshot(tmp_path)
    checks = self_check(tmp_path)
    assert all(c.passed for c in checks)
    assert snapshot(tmp_path) == before


def test_a_folder_not_made_yet_passes_and_is_not_left_behind(
    qapp: QApplication, tmp_path: Path
) -> None:
    folder = tmp_path / "AIGoblinGamer" / "notebooks"
    checks = self_check(folder)
    assert by_name(checks)[DATA].passed
    assert snapshot(tmp_path) == {}


def test_checks_again_and_again(qapp: QApplication, tmp_path: Path) -> None:
    for _ in range(3):
        assert all(c.passed for c in self_check(tmp_path))
    assert snapshot(tmp_path) == {}


# --- a missing piece fails its own check ----------------------------------------------------


def test_jpeg_encoder_failing(qapp: QApplication, tmp_path: Path) -> None:
    def broken(image: QImage) -> bytes:
        raise InvalidValueError("the picture couldn't be saved as a JPEG: Unsupported format")

    failed = only_failure(self_check(tmp_path, encode=broken), VIDEO)
    assert failed.why == (
        "InvalidValueError: the picture couldn't be saved as a JPEG: Unsupported format"
    )
    assert failed.line().startswith("FAIL  Video encoder: ")


def test_jpeg_encoder_missing_from_the_build(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for kind in ("QImageWriter", "QImageReader"):
        real = getattr(module, kind)

        class Without(real):  # type: ignore[valid-type, misc]
            @staticmethod
            def supportedImageFormats() -> list[QByteArray]:  # noqa: N802 - Qt's name
                return [QByteArray(b"png"), QByteArray(b"bmp")]

        monkeypatch.setattr(module, kind, Without)
        failed = only_failure(self_check(tmp_path), VIDEO)
        assert failed.why == "the JPEG encoder is missing, so videos can't be recorded"
        monkeypatch.setattr(module, kind, real)


def test_jpeg_encoder_making_the_wrong_picture(qapp: QApplication, tmp_path: Path) -> None:
    def wrong_size(image: QImage) -> bytes:
        return jpeg_bytes(image.scaled(TEST_SIZE[0] + 1, TEST_SIZE[1]))

    failed = only_failure(self_check(tmp_path, encode=wrong_size), VIDEO)
    assert failed.why == "the JPEG encoder didn't make a picture of the right size"
    failed = only_failure(self_check(tmp_path, encode=lambda image: b"not a picture"), VIDEO)
    assert failed.why == "the JPEG encoder didn't make a picture of the right size"


def test_video_read_back_wrong(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_read = read_avi

    def short(path: Path) -> AviFile:
        video = real_read(path)
        return AviFile(video.width, video.height, video.fps, video.frames[:-1])

    monkeypatch.setattr(module, "read_avi", short)
    failed = only_failure(self_check(tmp_path), VIDEO)
    assert failed.why == f"a {TEST_FRAMES}-frame video read back with {TEST_FRAMES - 1} frames"

    def undecodable(path: Path) -> AviFile:
        video = real_read(path)
        garbled = video.frames[0][:200]  # the start of a JPEG, cut short
        return AviFile(video.width, video.height, video.fps, (garbled,) * TEST_FRAMES)

    monkeypatch.setattr(module, "read_avi", undecodable)
    failed = only_failure(self_check(tmp_path), VIDEO)
    assert failed.why == "a frame of the test video couldn't be decoded"


def test_video_decoding_to_the_wrong_size(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_read = read_avi
    other = jpeg_bytes(QImage(TEST_SIZE[0], TEST_SIZE[1] + 1, QImage.Format.Format_RGB32))

    def other_size(path: Path) -> AviFile:
        video = real_read(path)
        return AviFile(video.width, video.height, video.fps, (other,) * TEST_FRAMES)

    monkeypatch.setattr(module, "read_avi", other_size)
    failed = only_failure(self_check(tmp_path), VIDEO)
    assert failed.why == "a frame of the test video couldn't be decoded"


def test_script_unreadable(qapp: QApplication, tmp_path: Path) -> None:
    def unreadable() -> str:
        raise FileNotFoundError("goblin_bridge.lua isn't in the build")

    failed = only_failure(self_check(tmp_path, script=unreadable), SCRIPT)
    assert failed.why == "FileNotFoundError: goblin_bridge.lua isn't in the build"


@pytest.mark.parametrize("text", ["", "  \n"])
def test_script_empty(qapp: QApplication, tmp_path: Path, text: str) -> None:
    failed = only_failure(self_check(tmp_path, script=lambda: text), SCRIPT)
    assert failed.why == "the EmuHawk script is empty"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (f"local PROTOCOL = {PROTOCOL_VERSION}\n", f"local PROTOCOL = {PROTOCOL_VERSION + 1}\n"),
        (f"local PROTOCOL = {PROTOCOL_VERSION}\n", f"local PROTOCOL = {PROTOCOL_VERSION}0\n"),
        (f"local PROTOCOL = {PROTOCOL_VERSION}\n", f"local PROTOCOL = {PROTOCOL_VERSION - 1}\n"),
        ("HELLO goblin-bridge", "HELLO other-bridge"),
    ],
)
def test_script_for_another_version(qapp: QApplication, tmp_path: Path, old: str, new: str) -> None:
    real = bridge_script()
    assert old in real
    changed = real.replace(old, new)
    failed = only_failure(self_check(tmp_path, script=lambda: changed), SCRIPT)
    assert failed.why == (
        f"the EmuHawk script isn't the one this version talks to (protocol {PROTOCOL_VERSION})"
    )


def test_data_folder_is_a_file(qapp: QApplication, tmp_path: Path) -> None:
    file = tmp_path / "notebooks"
    file.write_bytes(b"not a folder")
    failed = only_failure(self_check(file), DATA)
    assert failed.why == f"{file} is a file, not a folder, so notebooks can't be kept there"
    assert snapshot(tmp_path) == {"notebooks": b"not a folder"}


def test_data_folder_inside_a_file(qapp: QApplication, tmp_path: Path) -> None:
    file = tmp_path / "AIGoblinGamer"
    file.write_bytes(b"not a folder")
    failed = only_failure(self_check(file / "notebooks"), DATA)
    assert failed.why.split(":")[0] in {"FileExistsError", "NotADirectoryError"}
    assert snapshot(tmp_path) == {"AIGoblinGamer": b"not a folder"}


def test_data_folder_read_back_differently(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "made" / "notebooks"
    real_read = Path.read_text

    def misread(self: Path, *args: Any, **kwargs: Any) -> str:
        text = real_read(self, *args, **kwargs)
        return "something else" if self.parent == folder else text

    monkeypatch.setattr(Path, "read_text", misread)
    failed = only_failure(self_check(folder), DATA)
    monkeypatch.undo()
    assert failed.why == f"a file written to {folder} read back differently"
    assert snapshot(tmp_path) == {}


def test_data_folder_write_failing_cleans_up(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, *args: Any, **kwargs: Any) -> int:
        raise PermissionError("access is denied")

    monkeypatch.setattr(Path, "write_text", refuse)
    failed = only_failure(self_check(tmp_path / "a" / "b"), DATA)
    monkeypatch.undo()
    assert failed.why == "PermissionError: access is denied"
    assert snapshot(tmp_path) == {}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_data_folder_read_only(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "locked"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        probe = folder / "probe"
        try:
            probe.write_bytes(b"")
        except PermissionError:
            pass
        else:  # running as an administrator, who can write anywhere
            probe.unlink()
            pytest.skip("permissions are not enforced for this user")
        failed = only_failure(self_check(folder), DATA)
        assert failed.why.startswith("PermissionError: ")
        assert snapshot(folder) == {}
    finally:
        folder.chmod(0o700)


@pytest.mark.parametrize("version", ["", "dev", "1", "one.two", "1.2 beta", "1.2\n"])
def test_bad_version(qapp: QApplication, tmp_path: Path, version: str) -> None:
    failed = only_failure(self_check(tmp_path, version=version), VERSION)
    assert failed.why == f"the version {version!r} is not a version number"


@pytest.mark.parametrize("version", ["0.1.0", "0.1.0.dev0", "1.2", "2.10.3rc1", "1.0+local"])
def test_good_versions(qapp: QApplication, tmp_path: Path, version: str) -> None:
    checks = self_check(tmp_path, version=version)
    assert by_name(checks)[VERSION].why == f"this is version {version}"
    assert all(c.passed for c in checks)


def test_offline_guard_off(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(offline, "is_installed", lambda: False)
    failed = only_failure(self_check(tmp_path), OFFLINE)
    assert failed.why == (
        "the offline guard is not on, so the app could reach outside this computer"
    )


def test_window_drawn_blank(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Blank(QLabel):
        def render(self, *args: Any, **kwargs: Any) -> None:
            return None

    monkeypatch.setattr(module, "QLabel", Blank)
    checks = self_check(tmp_path)
    failed = [c for c in checks if not c.passed]
    assert [c.name for c in failed] == [WINDOW, VIDEO]  # the video needs a picture too
    assert all(c.why == "a window was drawn blank" for c in failed)


def test_window_toolkit_failing(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(QLabel):
        def render(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("could not find the Qt platform plugin\nmore detail")

    monkeypatch.setattr(module, "QLabel", Broken)
    failed = [c for c in self_check(tmp_path) if not c.passed]
    assert [c.name for c in failed] == [WINDOW, VIDEO]
    assert failed[0].why == "RuntimeError: could not find the Qt platform plugin"


def test_a_failure_with_no_message(qapp: QApplication, tmp_path: Path) -> None:
    def silent() -> str:
        raise OSError

    failed = only_failure(self_check(tmp_path, script=silent), SCRIPT)
    assert failed.why == "OSError: no details"


def test_every_failure_at_once_still_runs_every_check(qapp: QApplication, tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.write_bytes(b"")

    def broken(image: QImage) -> bytes:
        raise InvalidValueError("no encoder")

    def missing() -> str:
        raise FileNotFoundError("no script")

    checks = self_check(file, version="", encode=broken, script=missing)
    assert [c.name for c in checks] == list(NAMES)
    # was: six checks, "4 of 6 checks failed." (T-621a)
    # and eight until T-816
    # and nine until T-844
    passed = [False, True, True, False, False, True, True, True, True, False]
    assert [c.passed for c in checks] == passed
    assert summary(checks) == "4 of 10 checks failed."  # was: 8 (T-816), 9 (T-844)


# --- nothing is sent anywhere ---------------------------------------------------------------

_SEEN: list[str] | None = None


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if _SEEN is not None and event.startswith("socket."):
        _SEEN.append(f"{event} {args!r}")


sys.addaudithook(_audit)


def test_makes_no_network_connection(qapp: QApplication, tmp_path: Path) -> None:
    global _SEEN  # noqa: PLW0603 - the audit hook can't be removed, so it reads a switch
    _SEEN = []
    try:
        checks = self_check(tmp_path)
        seen = list(_SEEN)
    finally:
        _SEEN = None
    assert all(c.passed for c in checks)
    assert seen == []


def test_the_socket_watch_sees_a_connection() -> None:
    """The audit hook above would catch a connection (so its silence means something)."""
    import socket  # noqa: PLC0415

    global _SEEN  # noqa: PLW0603
    _SEEN = []
    try:
        with socket.socket() as sock:
            sock.settimeout(0.5)
            sock.connect_ex(("127.0.0.1", 9))
        seen = list(_SEEN)
    finally:
        _SEEN = None
    assert any(event.startswith("socket.connect") for event in seen)


# --- invalid input --------------------------------------------------------------------------


@pytest.mark.parametrize("folder", ["notebooks", None, 3, b"/tmp"])
def test_folder_must_be_a_path(qapp: QApplication, folder: object) -> None:
    with pytest.raises(InvalidValueError, match="must be a Path"):
        self_check(folder)  # type: ignore[arg-type]


@pytest.mark.parametrize("part", ["encode", "script"])
@pytest.mark.parametrize("value", [None, "jpeg_bytes", 5])
def test_parts_must_be_callable(
    qapp: QApplication, tmp_path: Path, part: str, value: object
) -> None:
    with pytest.raises(InvalidValueError, match="must be callables"):
        self_check(tmp_path, **{part: value})  # type: ignore[arg-type]
    assert snapshot(tmp_path) == {}


@pytest.mark.parametrize(
    ("name", "passed", "why", "match"),
    [
        ("", True, "fine", "needs a name"),
        ("  ", True, "fine", "needs a name"),
        (None, True, "fine", "needs a name"),
        ("Version", "yes", "fine", "True or False"),
        ("Version", 1, "fine", "True or False"),
        ("Version", True, "", "say why"),
        ("Version", False, " \n", "say why"),
        ("Version", False, None, "say why"),
    ],
)
def test_check_refuses_bad_values(name: object, passed: object, why: object, match: str) -> None:
    with pytest.raises(InvalidValueError, match=match):
        Check(name, passed, why)  # type: ignore[arg-type]


def test_check_lines() -> None:
    assert Check("Data folder", True, "it works").line() == "PASS  Data folder: it works"
    assert Check("Data folder", False, "it doesn't").line() == "FAIL  Data folder: it doesn't"


def test_summary() -> None:
    good = Check("a", True, "ok")
    bad = Check("b", False, "no")
    assert summary([good]) == "All 1 checks passed."
    assert summary([good, bad, bad]) == "2 of 3 checks failed."
    assert summary([bad]) == "1 of 1 checks failed."


def test_the_test_picture_is_not_blank(qapp: QApplication) -> None:
    picture = module._test_picture()
    assert (picture.width(), picture.height()) == TEST_SIZE
    colours = {picture.pixelColor(x, TEST_SIZE[1] // 2).name() for x in range(TEST_SIZE[0])}
    assert len(colours) > 1
    assert QColor(picture.pixel(0, 0)).isValid()


# --- the value maps and the learning engine (T-768) -----------------------------------------


def test_the_new_checks_sit_before_the_data_folder() -> None:
    # was: no CARD (T-844)
    assert (*NAMES[:8], NAMES[9]) == (
        *(VERSION, OFFLINE, WINDOW, VIDEO, SCRIPT, MAPS, ENGINE, PRACTICE),
        DATA,
    )
    assert NAMES[8] == CARD == "Graphics card search"
    assert MAPS == "Value maps"
    assert ENGINE == "Learning engine"


def test_no_value_maps_is_a_failure(qapp: QApplication, tmp_path: Path) -> None:
    failed = only_failure(self_check(tmp_path, maps=lambda: 0), MAPS)
    assert failed.why == "no value maps are inside this copy, so no game can be learnt"


def test_the_engine_line_is_whatever_the_engine_says(qapp: QApplication, tmp_path: Path) -> None:
    checks = self_check(tmp_path, engine=lambda: "PyTorch 9 on the graphics card (a card)")
    assert by_name(checks)[ENGINE].line() == (
        "PASS  Learning engine: PyTorch 9 on the graphics card (a card)"
    )


def test_a_copy_without_the_engine_says_so(qapp: QApplication, tmp_path: Path) -> None:
    def missing() -> str:
        raise ModuleNotFoundError("No module named 'torch'")

    failed = only_failure(self_check(tmp_path, engine=missing), ENGINE)
    assert failed.why == "the learning engine (PyTorch) is missing from this copy"


def test_the_practice_program_is_checked(qapp: QApplication, tmp_path: Path) -> None:
    """T-816: this copy of the app must be able to start itself as a practice copy."""
    line = by_name(self_check(tmp_path))[PRACTICE].line()
    assert line == "PASS  Practice program: this copy of the app starts it and it answers"

    def broken() -> None:
        raise AdapterError("the practice engine stopped answering")

    failed = only_failure(self_check(tmp_path, practice=broken), PRACTICE)
    assert "the practice engine stopped answering" in failed.why
    with pytest.raises(InvalidValueError):
        self_check(tmp_path, practice=1)  # type: ignore[arg-type]


def test_maps_and_engine_must_be_callables(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError):
        self_check(tmp_path, maps=3)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        self_check(tmp_path, engine="cpu")  # type: ignore[arg-type]


# --- what asks the graphics card (T-844) ----------------------------------------------------


def test_what_is_said_of_the_card_is_on_its_line(qapp: QApplication, tmp_path: Path) -> None:
    checks = self_check(tmp_path, card=lambda: "a made-up card can help the search")
    line = next(c for c in checks if c.name == CARD)
    assert line.passed
    assert line.why == "a made-up card can help the search"


def test_a_copy_without_the_cards_program_fails(qapp: QApplication, tmp_path: Path) -> None:
    def broken() -> str:
        raise InvalidValueError("No module named 'pyopencl'")

    failed = only_failure(self_check(tmp_path, card=broken), CARD)
    assert "No module named 'pyopencl'" in failed.why
