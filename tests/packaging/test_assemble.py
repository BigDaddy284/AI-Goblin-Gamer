"""Putting the Windows release together (T-621b), from a stand-in for PyInstaller's app folder.

The real build runs on the Windows runner (``windows-build.yml``), where the unzipped copy must
pass ``--self-check``; here every rule about what goes in the zip is checked on any machine.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

import assemble
import pytest
from assemble import (
    APP,
    APP_EXE,
    README,
    SCRIPT,
    START_FILES,
    TEXT_FILES,
    ReleaseError,
    is_prerelease,
    release_name,
)

from ai_goblin_gamer import __version__
from ai_goblin_gamer.adapters.bizhawk import PROTOCOL_VERSION, bridge_script

PACKAGING = Path(__file__).parents[2] / "packaging"
WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "windows-build.yml"


def fake_dist(where: Path) -> Path:
    """What PyInstaller leaves: the app and its files, some in folders."""
    dist = where / "dist" / APP
    (dist / "_internal" / "PySide6" / "plugins" / "imageformats").mkdir(parents=True)
    (dist / APP_EXE).write_bytes(b"MZ the app \x00\x01\x02")
    (dist / "_internal" / "python312.dll").write_bytes(bytes(range(256)) * 4)
    (dist / "_internal" / "PySide6" / "plugins" / "imageformats" / "qjpeg.dll").write_bytes(
        b"jpeg plugin"
    )
    (dist / "_internal" / "base_library.zip").write_bytes(b"PK\x05\x06" + bytes(18))
    return dist


def files_under(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def everything(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


# --- what the zip holds (AC 1) --------------------------------------------------------------


def test_the_zip_holds_exactly_the_release(tmp_path: Path) -> None:
    dist = fake_dist(tmp_path)
    out = tmp_path / "release"
    archive = assemble.assemble(dist, out)
    name = f"AIGG-{__version__}"
    assert archive == out / f"{name}.zip"
    assert everything(out) == [f"{name}.zip"]  # the folder it was put together in is gone
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        contents = {info.filename: zipped.read(info) for info in zipped.infolist()}
        assert {info.compress_type for info in zipped.infolist()} == {zipfile.ZIP_DEFLATED}
    app = {f"{name}/{APP}/{path}": data for path, data in files_under(dist).items()}
    texts = {f"{name}/{text}": (PACKAGING / text).read_bytes() for text in TEXT_FILES}
    script = {f"{name}/{SCRIPT}": bridge_script().encode("utf-8")}
    assert contents == app | texts | script
    assert sorted(contents) == list(contents)  # in order, so the listing reads well


def test_the_script_in_the_zip_is_the_one_inside_the_app(tmp_path: Path) -> None:
    archive = assemble.assemble(fake_dist(tmp_path), tmp_path / "out")
    with zipfile.ZipFile(archive) as zipped:
        script = zipped.read(f"{release_name(__version__)}/{SCRIPT}").decode("utf-8")
    assert script == bridge_script()
    assert f"local PROTOCOL = {PROTOCOL_VERSION}\n" in script


def test_start_files_and_readme_use_windows_line_endings() -> None:
    for text in TEXT_FILES:
        data = (PACKAGING / text).read_bytes()
        assert data.endswith(b"\r\n"), text
        assert data.count(b"\n") == data.count(b"\r\n"), text
        data.decode("ascii")  # plain text a console shows correctly


def test_the_release_is_named_for_the_version(tmp_path: Path) -> None:
    archive = assemble.assemble(fake_dist(tmp_path), tmp_path / "out", version="2.3.4")
    assert archive.name == "AIGG-2.3.4.zip"
    with zipfile.ZipFile(archive) as zipped:
        assert {n.split("/")[0] for n in zipped.namelist()} == {"AIGG-2.3.4"}


def test_two_versions_side_by_side(tmp_path: Path) -> None:
    dist = fake_dist(tmp_path)
    out = tmp_path / "out"
    assemble.assemble(dist, out, version="1.0")
    assemble.assemble(dist, out, version="1.1")
    assert everything(out) == ["AIGG-1.0.zip", "AIGG-1.1.zip"]


# --- the README and the start files agree (AC 2) --------------------------------------------


def test_every_start_file_is_described_and_every_file_named_is_there() -> None:
    readme = (PACKAGING / README).read_text(encoding="ascii")
    for start in START_FILES:
        assert f"{start}" in readme, start
    named = set(re.findall(r'"([^"]+\.(?:bat|txt|lua))"', readme))
    named |= set(re.findall(r"\b([\w ]+\.bat)\b", readme))
    shipped = {*TEXT_FILES, SCRIPT, "check_report.txt", "app.log"}  # the last two are written
    for name in named:
        assert name.strip() in shipped, name
    for written in ("check_report.txt", "app.log"):
        assert written in readme
    assert SCRIPT in readme
    assert APP in readme


def test_start_files_run_the_app_in_its_folder() -> None:
    commands = {
        "Open AI Goblin Gamer.bat": r'start "" "AIGoblinGamer\AIGoblinGamer.exe"',
        "Check this copy.bat": r'"AIGoblinGamer\AIGoblinGamer.exe" --self-check',
        "Run the BizHawk check.bat": r'"AIGoblinGamer\AIGoblinGamer.exe" --check-bizhawk',
    }
    for start, command in commands.items():
        text = (PACKAGING / start).read_text(encoding="ascii")
        assert 'cd /d "%~dp0"' in text, start
        assert command in text, start
    emuhawk = (PACKAGING / "Start EmuHawk.bat").read_text(encoding="ascii")
    assert "--lua=%HERE%goblin_bridge.lua" in emuhawk
    assert "--socket_ip=127.0.0.1" in emuhawk


def test_no_old_numbered_names_are_left() -> None:
    for path in PACKAGING.iterdir():
        assert not re.match(r"\d - ", path.name), path.name
        if path.suffix in {".bat", ".txt"}:
            assert path.name in TEXT_FILES, path.name
            assert not re.search(r'"\d - ', path.read_text(encoding="ascii")), path.name


# --- refused, with nothing left behind (AC 3) -----------------------------------------------


def test_a_build_without_the_app_is_refused(tmp_path: Path) -> None:
    dist = fake_dist(tmp_path)
    (dist / APP_EXE).unlink()
    out = tmp_path / "out"
    with pytest.raises(ReleaseError, match=f"has no {re.escape(APP_EXE)}"):
        assemble.assemble(dist, out)
    assert not out.exists()


def test_a_missing_build_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="there is no built app folder"):
        assemble.assemble(tmp_path / "nothing", tmp_path / "out")
    file = tmp_path / "file"
    file.write_bytes(b"")
    with pytest.raises(ReleaseError, match="there is no built app folder"):
        assemble.assemble(file, tmp_path / "out")
    assert everything(tmp_path) == ["file"]


def test_a_release_already_there_is_never_written_over(tmp_path: Path) -> None:
    dist = fake_dist(tmp_path)
    out = tmp_path / "out"
    first = assemble.assemble(dist, out)
    kept = first.read_bytes()
    with pytest.raises(ReleaseError, match="is already there"):
        assemble.assemble(dist, out)
    assert first.read_bytes() == kept
    assert everything(out) == [first.name]
    first.unlink()
    (out / release_name(__version__)).mkdir()
    (out / release_name(__version__) / "mine.txt").write_bytes(b"mine")
    with pytest.raises(ReleaseError, match="is already there"):
        assemble.assemble(dist, out)
    assert everything(out) == [release_name(__version__), f"{release_name(__version__)}/mine.txt"]


def test_an_output_that_is_a_file_is_refused(tmp_path: Path) -> None:
    dist = fake_dist(tmp_path)
    out = tmp_path / "out"
    out.write_bytes(b"a file")
    with pytest.raises(ReleaseError, match="is a file, not a folder"):
        assemble.assemble(dist, out)
    assert out.read_bytes() == b"a file"


@pytest.mark.parametrize("version", ["", "dev", "1.0 beta", "v1.0", "1.0/..", "1.0\n", None])
def test_an_unusable_version_is_refused(tmp_path: Path, version: object) -> None:
    out = tmp_path / "out"
    with pytest.raises(ReleaseError, match="is not a version number"):
        assemble.assemble(fake_dist(tmp_path), out, version=version)  # type: ignore[arg-type]
    assert not out.exists()


def test_a_missing_or_badly_ended_text_file_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(PACKAGING, source)
    dist = fake_dist(tmp_path)
    out = tmp_path / "out"
    (source / "Check this copy.bat").unlink()
    with pytest.raises(ReleaseError, match=r"Check this copy\.bat is missing"):
        assemble.assemble(dist, out, source=source)
    shutil.copyfile(PACKAGING / "Check this copy.bat", source / "Check this copy.bat")
    readme = (PACKAGING / README).read_bytes()
    broken_ones = (
        readme.replace(b"\r\n", b"\n"),  # all Unix line ends
        readme.replace(b"\r\n", b"\n", 1),  # one in the middle
        readme + b"one more line\n",
        readme[:-2],  # no line end at the end
    )
    for broken in broken_ones:
        (source / README).write_bytes(broken)
        with pytest.raises(ReleaseError, match="Windows line endings"):
            assemble.assemble(dist, out, source=source)
    assert not out.exists()


def test_a_failure_while_zipping_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(folder: Path, archive: Path) -> None:
        archive.write_bytes(b"half a zip")
        raise OSError("the disk is full")

    monkeypatch.setattr(assemble, "_zip", broken)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="the disk is full"):
        assemble.assemble(fake_dist(tmp_path), out)
    assert everything(out) == []


def test_a_zip_with_the_wrong_files_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_zip = assemble._zip

    def extra(folder: Path, archive: Path) -> None:
        (folder / "stray.txt").write_bytes(b"not part of the release")
        real_zip(folder, archive)

    monkeypatch.setattr(assemble, "_zip", extra)
    out = tmp_path / "out"
    with pytest.raises(ReleaseError, match=r"wrong files: extra \[.*stray.txt'\], missing \[\]"):
        assemble.assemble(fake_dist(tmp_path), out)
    assert everything(out) == []

    def short(folder: Path, archive: Path) -> None:
        (folder / SCRIPT).unlink()
        real_zip(folder, archive)

    monkeypatch.setattr(assemble, "_zip", short)
    with pytest.raises(ReleaseError, match=rf"extra \[\], missing \[.*{SCRIPT}'\]"):
        assemble.assemble(fake_dist(tmp_path / "again"), out)
    assert everything(out) == []


def test_a_damaged_zip_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_zip = assemble._zip

    def damaged(folder: Path, archive: Path) -> None:
        real_zip(folder, archive)
        data = bytearray(archive.read_bytes())
        with zipfile.ZipFile(archive) as zipped:
            info = zipped.getinfo(f"{folder.name}/{SCRIPT}")
        start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        data[start + 5] ^= 0xFF
        archive.write_bytes(bytes(data))

    monkeypatch.setattr(assemble, "_zip", damaged)
    out = tmp_path / "out"
    with pytest.raises(ReleaseError, match="is damaged"):
        assemble.assemble(fake_dist(tmp_path), out)
    assert everything(out) == []


@pytest.mark.parametrize("what", ["dist", "out", "source"])
def test_paths_must_be_paths(tmp_path: Path, what: str) -> None:
    given: dict[str, object] = {
        "dist": fake_dist(tmp_path),
        "out": tmp_path / "out",
        "source": PACKAGING,
    }
    given[what] = str(given[what])
    with pytest.raises(ReleaseError, match=f"{what} must be a Path"):
        assemble.assemble(**given)  # type: ignore[arg-type]
    assert not (tmp_path / "out").exists()


# --- versions and publishing (AC 6) ---------------------------------------------------------


def test_a_flavour_is_part_of_the_name(tmp_path: Path) -> None:
    # T-768: the graphics-card build sits beside the ordinary one under a name of its own.
    assert release_name("1.0", "gpu") == "AIGG-1.0-gpu"
    assert release_name("1.0", "") == "AIGG-1.0"
    archive = assemble.assemble(fake_dist(tmp_path), tmp_path / "out", version="1.0", flavour="gpu")
    assert archive.name == "AIGG-1.0-gpu.zip"
    with zipfile.ZipFile(archive) as zipped:
        assert {n.split("/")[0] for n in zipped.namelist()} == {"AIGG-1.0-gpu"}


@pytest.mark.parametrize("flavour", ["GPU", "a b", "../x", "-gpu", "x" * 21, 3, None])
def test_an_unusable_flavour_is_refused(flavour: object) -> None:
    with pytest.raises(ReleaseError):
        release_name("1.0", flavour)  # type: ignore[arg-type]


def test_the_command_line_takes_a_flavour(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert assemble.main(["--print", "name", "--flavour", "gpu"]) == 0
    assert capsys.readouterr().out == f"AIGG-{__version__}-gpu\n"
    out = tmp_path / "out"
    assert assemble.main([str(fake_dist(tmp_path)), "--out", str(out), "--flavour", "gpu"]) == 0
    assert capsys.readouterr().out == f"{out / release_name(__version__, 'gpu')}.zip\n"
    assert assemble.main(["--print", "name", "--flavour", "Bad One"]) == 1
    assert "Release not made: " in capsys.readouterr().err


def test_the_readme_describes_the_new_window() -> None:
    readme = (PACKAGING / README).read_text(encoding="ascii")
    for said in ('"Choose game"', '"Take over from here"', '"Learn"', '"Play what it has learnt"'):
        assert said in readme, said
    for gone in ("Challenges tab", "Game tab", "Sections menu", "Start attempt"):
        assert gone not in readme, gone
    assert "graphics card" in readme
    assert max(len(line) for line in readme.splitlines()) <= 79


def test_the_workflow_builds_with_the_learning_engine() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    ordinary, _, card = text.partition("\n  gpu:\n")
    assert card, "the graphics-card build is a job of its own"
    cpu = "pip install torch --index-url https://download.pytorch.org/whl/cpu"
    assert cpu in ordinary
    assert ordinary.index(cpu) < ordinary.index("pyinstaller ")
    # The graphics-card build: only when asked for, checked unzipped, never published.
    assert "https://download.pytorch.org/whl/cu" in card
    assert "[gpu build]" in card.split("steps:")[0]
    assert "workflow_dispatch" in card.split("steps:")[0]
    assert card.count("--flavour gpu") >= 2
    assert 'AIGoblinGamer.exe" --self-check' in card
    assert "+cu" in card  # the self-check's engine line must name the graphics-card build
    assert "actions/upload-artifact@v4" in card
    assert "gh release" not in card


def test_this_version_is_a_release_candidate() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+rc\d+", __version__)
    assert is_prerelease(__version__)


@pytest.mark.parametrize(
    ("version", "pre"),
    [
        ("0.1.0rc1", True),
        ("1.0a2", True),
        ("1.0b1", True),
        ("0.1.0.dev0", True),
        ("1.0rc1.post1", True),
        ("0.1.0", False),
        ("1.2.3", False),
        ("1.0.post2", False),
    ],
)
def test_pre_releases(version: str, pre: bool) -> None:
    assert is_prerelease(version) is pre


def test_is_prerelease_refuses_a_bad_version() -> None:
    with pytest.raises(ReleaseError):
        is_prerelease("soon")


def test_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert assemble.main(["--print", "name"]) == 0
    assert capsys.readouterr().out == f"AIGG-{__version__}\n"
    assert assemble.main(["--print", "prerelease"]) == 0
    assert capsys.readouterr().out == "true\n"
    dist = fake_dist(tmp_path)
    out = tmp_path / "out"
    assert assemble.main([str(dist), "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"{out / release_name(__version__)}.zip\n"
    assert assemble.main([str(dist), "--out", str(out)]) == 1
    assert "Release not made: " in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        assemble.main([])
    assert exc.value.code == 2
    assert "the built app folder is needed" in capsys.readouterr().err


def test_the_workflow_checks_the_unzipped_copy_and_publishes_only_on_a_tag() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    steps = text.split("      - ")
    order = [
        "pyinstaller ",
        "packaging/assemble.py dist/AIGoblinGamer",
        "Expand-Archive",
        'AIGoblinGamer.exe" --self-check',
        "gh release create",
    ]
    where = [text.index(part) for part in order]
    assert where == sorted(where)
    check = next(step for step in steps if 'AIGoblinGamer.exe" --self-check' in step)
    assert "unzipped/$name/AIGoblinGamer/AIGoblinGamer.exe" in check
    assert check.count("if ($LASTEXITCODE -ne 0) { exit 1 }") == 3
    publish = next(step for step in steps if "gh release create" in step)
    assert "if: startsWith(github.ref, 'refs/tags/v')" in publish
    assert "--print prerelease" in publish
    assert text.count("gh release create") == 1
    assert 'tags: ["v*"]' in text
    # The version is checked before anything is published.
    checked = publish.index("doesn't match the app's version")
    assert checked < publish.index("gh release view")


def test_the_workflow_publishes_into_a_release_made_on_github() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    publish = text[text.index("      - name: Publish") :]
    there, _, missing = publish.partition("} else {")
    # A release already there (made on the Releases page) gets the zip, replacing one of the
    # same name, and is marked a pre-release for a release candidate.
    assert "gh release view $tag" in there
    assert there.index("gh release view") < there.index("if ($LASTEXITCODE -eq 0)")
    assert "gh release upload $tag $zip --clobber" in there
    assert 'if ($pre -eq "true")' in there
    assert "gh release edit $tag --prerelease" in there
    # No release yet: one is made, a pre-release for a release candidate.
    assert "gh release create $tag $zip --verify-tag" in missing
    assert 'if ($pre -eq "true") { $flags += "--prerelease" }' in missing
    assert "@flags" in missing
    # Every GitHub command's failure fails the build.
    for command in ("gh release upload", "gh release edit", "gh release create"):
        after = publish[publish.index(command) :]
        line_end = after.index("\n")
        assert after[line_end:].lstrip().startswith("if ($LASTEXITCODE -ne 0) { exit 1 }"), command


def test_builds_delete_themselves_after_a_few_days() -> None:
    """The user (20 December 2026): "can you delete old no longer needed actions from Github,
    you're taking all my free space"; 71 builds had piled up to 35 GB."""
    text = WORKFLOW.read_text(encoding="utf-8")
    uploads = text.count("actions/upload-artifact@")
    assert uploads >= 2
    # was: "retention-days: 5"; the user then asked to "keep only like the last 2 working builds
    # + the latest", which the threads do by hand; 14 days is the safety net
    assert text.count("retention-days: 14") == uploads


def test_the_graphics_card_copy_is_not_built_again_when_main_catches_up() -> None:
    """main is moved up to a branch's commit once it has passed; the branch built it already."""
    text = WORKFLOW.read_text(encoding="utf-8")
    gpu = text[text.index("\n  gpu:") :]
    condition = gpu[: gpu.index("runs-on:")]
    assert "github.ref != 'refs/heads/main'" in condition
