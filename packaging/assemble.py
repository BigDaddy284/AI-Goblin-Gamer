"""Put a Windows release together (T-621b): the app PyInstaller built, its start files, the
EmuHawk script and the README, in one folder named for the version, zipped.

Run on the build machine after PyInstaller::

    python packaging/assemble.py dist/AIGoblinGamer --out release

It prints the zip's path. Nothing is written over: a release folder or zip already there is
refused. The zip is read back and its list of files checked before it is kept.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import bridge_script

HERE = Path(__file__).resolve().parent
APP = "AIGoblinGamer"
APP_EXE = f"{APP}.exe"
SCRIPT = "goblin_bridge.lua"
README = "README.txt"
START_FILES = (
    "Open AI Goblin Gamer.bat",
    "Start EmuHawk.bat",
    "Check this copy.bat",
    "Run the BizHawk check.bat",
)
TEXT_FILES = (*START_FILES, README)  # copied from this folder; they must use Windows line ends
_VERSION = re.compile(r"\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?")


class ReleaseError(Exception):
    """The release can't be put together; the message says why."""


def release_name(version: str, flavour: str = "") -> str:
    """The release's name. ``flavour`` (lower-case letters and digits, such as "gpu") names a
    second build of the same version, so both can sit side by side."""
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ReleaseError(f"{version!r} is not a version number")
    if not isinstance(flavour, str) or not re.fullmatch(r"[a-z0-9]{0,20}", flavour):
        raise ReleaseError(f"{flavour!r} is not a flavour (lower-case letters and digits)")
    return f"AI-Goblin-Gamer-{version}" + (f"-{flavour}" if flavour else "")


def is_prerelease(version: str) -> bool:
    """A release candidate, alpha, beta or development version: published as a pre-release."""
    release_name(version)
    return re.search(r"(a|b|rc)\d+|\.dev\d+", version) is not None


def _check_text(path: Path) -> None:
    data = path.read_bytes()
    if data.replace(b"\r\n", b"").count(b"\n") or not data.endswith(b"\r\n"):
        raise ReleaseError(f"{path.name} must use Windows line endings (CRLF) throughout")


def _expected(folder: str, dist: Path) -> set[str]:
    names = {f"{folder}/{name}" for name in (*TEXT_FILES, SCRIPT)}
    names |= {
        f"{folder}/{APP}/{path.relative_to(dist).as_posix()}"
        for path in dist.rglob("*")
        if path.is_file()
    }
    return names


def assemble(
    dist: Path,
    out: Path,
    *,
    version: str = __version__,
    source: Path = HERE,
    flavour: str = "",
) -> Path:
    """Build ``out/AI-Goblin-Gamer-<version>[-<flavour>].zip`` from ``dist`` (the built app).

    ``source`` is where the start files and README are; it is a parameter for tests.
    """
    for value, what in ((dist, "dist"), (out, "out"), (source, "source")):
        if not isinstance(value, Path):
            raise ReleaseError(f"{what} must be a Path, got {value!r}")
    name = release_name(version, flavour)
    if not dist.is_dir():
        raise ReleaseError(f"there is no built app folder at {dist}")
    if not (dist / APP_EXE).is_file():
        raise ReleaseError(f"{dist} has no {APP_EXE}: build the app with PyInstaller first")
    for text in TEXT_FILES:
        if not (source / text).is_file():
            raise ReleaseError(f"{text} is missing from {source}")
        _check_text(source / text)
    if out.exists() and not out.is_dir():
        raise ReleaseError(f"{out} is a file, not a folder")
    folder = out / name
    archive = out / f"{name}.zip"
    for target in (folder, archive):
        if target.exists():
            raise ReleaseError(f"{target} is already there; a release is never written over")
    out.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(dist, folder / APP)
        for text in TEXT_FILES:
            shutil.copyfile(source / text, folder / text)
        (folder / SCRIPT).write_bytes(bridge_script().encode("utf-8"))
        _zip(folder, archive)
        _check_zip(archive, _expected(name, dist))
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return archive


def _zip(folder: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        # Named as they are in the zip, and sorted by that name: the same order on every system.
        files = {
            p.relative_to(folder.parent).as_posix(): p for p in folder.rglob("*") if p.is_file()
        }
        for name in sorted(files):
            zipped.write(files[name], name)


def _check_zip(archive: Path, expected: set[str]) -> None:
    try:
        with zipfile.ZipFile(archive) as zipped:
            damaged = zipped.testzip() is not None
            names = set(zipped.namelist())
    except (zipfile.BadZipFile, zlib.error):
        damaged = True
    if damaged:
        raise ReleaseError(f"{archive.name} is damaged")
    if names != expected:
        extra = sorted(names - expected)
        missing = sorted(expected - names)
        raise ReleaseError(
            f"{archive.name} holds the wrong files: extra {extra}, missing {missing}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Put the Windows release together.")
    parser.add_argument("dist", type=Path, nargs="?", help=f"PyInstaller's {APP} folder")
    parser.add_argument("--out", type=Path, default=Path("release"), help="where the zip goes")
    parser.add_argument(
        "--print", choices=["name", "prerelease"], help="print the release's name or kind only"
    )
    parser.add_argument("--flavour", default="", help='a second build\'s name, such as "gpu"')
    args = parser.parse_args(argv)
    try:
        if args.print == "name":
            print(release_name(__version__, args.flavour))
            return 0
        if args.print == "prerelease":
            print("true" if is_prerelease(__version__) else "false")
            return 0
        if args.dist is None:
            parser.error("the built app folder is needed")
        print(assemble(args.dist, args.out, flavour=args.flavour))
    except ReleaseError as exc:
        print(f"Release not made: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
