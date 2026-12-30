"""T-762: ready-made value maps, looked up by a game file's fingerprint.

Every map here is made up for the test; no game's facts."""

import hashlib
import json
import logging
from pathlib import Path

import pytest

from ai_goblin_gamer.understanding import value_maps
from ai_goblin_gamer.understanding.value_maps import (
    DoneRule,
    ValueMap,
    ValueSpec,
    decode,
    file_keys,
    find,
    shipped,
)

KEY = "ab" * 20


def bundle(folder: Path, games: object, system: str = "nes") -> Path:
    (folder / f"{system}.json").write_text(json.dumps({"source": "made up", "games": games}))
    return folder


def entry(info: dict[str, object], reward: object = None, done: object = None) -> dict[str, object]:
    return {
        "data": {"info": info},
        "scenario": {"reward": {"variables": reward or {}}, "done": {"variables": done or {}}},
    }


def spec(address: int, kind: str = "|u1") -> dict[str, object]:
    return {"address": address, "type": kind}


@pytest.mark.parametrize(
    ("kind", "raw", "value"),
    [
        ("|u1", b"\xfe", 254),
        ("|i1", b"\xfe", -2),
        ("=u1", b"\x07", 7),
        (">u2", b"\x01\x02", 0x0102),
        ("<u2", b"\x01\x02", 0x0201),
        ("<u3", b"\x01\x02\x03", 0x030201),
        (">u4", b"\x00\x00\x01\x00", 256),
        (">i2", b"\xff\xfe", -2),
        ("<i2", b"\xfe\xff", -2),
        ("<i4", b"\xfe\xff\xff\xff", -2),
        ("|d1", b"\x42", 42),
        (">d2", b"\x12\x34", 1234),
        ("<d2", b"\x34\x12", 1234),
        ("<d3", b"\x56\x34\x12", 123456),
        ("|n1", b"\x07", 7),
        (">n6", b"\x01\x02\x03\x04\x05\x06", 123456),
        ("<n4", b"\x04\x03\x02\x01", 1234),
        (">n3", b"\xf1\xf2\xf3", 123),  # only the low half of each byte counts
    ],
)
def test_every_kind_of_value_decodes(kind: str, raw: bytes, value: int) -> None:
    assert decode(kind, raw) == value


@pytest.mark.parametrize("kind", ["", "u1", "|x1", "|u0", "|u9", "<u", ">f4", "|u1 ", None, 7])
def test_a_kind_it_does_not_know_is_refused(kind: object) -> None:
    with pytest.raises(ValueError, match="kind"):
        decode(kind, b"\x00" * 9)  # type: ignore[arg-type]


def test_too_few_bytes_for_the_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="2 bytes"):
        decode(">u2", b"\x01")


def test_read_gives_every_value_that_lies_inside_the_memory() -> None:
    a_map = ValueMap(
        values={
            "score": ValueSpec(2, ">d2"),
            "lives": ValueSpec(0, "|u1"),
            "far": ValueSpec(7, "<u2"),
        },
        reward={},
        done={},
    )
    ram = bytes([3, 0, 0x12, 0x34, 0, 0, 0, 9])
    assert a_map.read(ram) == {"score": 1234, "lives": 3}  # "far" runs off the end: left out


def test_find_gives_the_map_for_a_key(tmp_path: Path) -> None:
    games = {
        KEY: entry(
            {"score": spec(0x10, ">n6"), "lives": spec(0x20)},
            reward={"score": {"reward": 1.0}},
            done={"lives": {"op": "equal", "reference": 0}},
        )
    }
    found = find(["00" * 20, KEY], "NES", bundle(tmp_path, games))
    assert found == ValueMap(
        values={"score": ValueSpec(0x10, ">n6"), "lives": ValueSpec(0x20, "|u1")},
        reward={"score": 1.0},
        done={"lives": DoneRule("equal", 0)},
    )


def test_a_key_is_matched_whatever_its_case(tmp_path: Path) -> None:
    games = {KEY.upper(): entry({"lives": spec(1)})}
    assert find([KEY], "nes", bundle(tmp_path, games)) is not None


def test_an_unknown_key_or_system_is_none(tmp_path: Path) -> None:
    folder = bundle(tmp_path, {KEY: entry({"lives": spec(1)})})
    assert find(["cd" * 20], "NES", folder) is None
    assert find([KEY], "SNES", folder) is None
    assert find([], "NES", folder) is None


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[]",
        '{"games": []}',
        json.dumps({"games": {KEY: []}}),
        json.dumps(
            {"games": {KEY: {"data": {"info": {"lives": {"address": "x", "type": "|u1"}}}}}}
        ),
        json.dumps({"games": {KEY: {"data": {"info": {"lives": {"address": -1, "type": "|u1"}}}}}}),
        json.dumps({"games": {KEY: {"data": {"info": {"lives": {"address": 1, "type": "|q1"}}}}}}),
        json.dumps(
            {"games": {KEY: {"data": {"info": {"lives": {"address": True, "type": "|u1"}}}}}}
        ),
        json.dumps({"games": {KEY: {"data": {"info": {}}}}}),
        json.dumps({"games": {KEY: entry({"lives": spec(1)}, reward={"lives": {"reward": "a"}})}}),
    ],
)
def test_a_malformed_file_is_none_and_a_logged_line_never_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, text: str
) -> None:
    (tmp_path / "nes.json").write_text(text)
    with caplog.at_level(logging.WARNING, logger=value_maps.__name__):
        assert find([KEY], "NES", tmp_path) is None
    assert "value map" in caplog.text


def test_a_scenario_that_scores_by_a_script_keeps_its_values(tmp_path: Path) -> None:
    game = {
        "data": {"info": {"score": spec(4, "<d3"), "lives": spec(9)}},
        "scenario": {"reward": {"script": "lua:reward"}, "done": {"nodes": {}}, "scripts": ["x"]},
    }
    found = find([KEY], "NES", bundle(tmp_path, {KEY: game}))
    assert found is not None
    assert found.reward == {}
    assert found.done == {}
    assert found.score_names == ("score",)
    assert found.lives_name == "lives"


def a_map(names: list[str], reward: dict[str, float], done: list[str]) -> ValueMap:
    return ValueMap(
        values={name: ValueSpec(i, "|u1") for i, name in enumerate(names)},
        reward=reward,
        done={name: DoneRule("zero", None) for name in done},
    )


@pytest.mark.parametrize(
    ("the_map", "progress", "score", "lives", "levels"),
    [
        (a_map(["score", "lives"], {"score": 1.0}, ["lives"]), (), ("score",), "lives", ()),
        (
            a_map(
                ["xscrollHi", "xscrollLo", "score", "lives", "levelHi", "levelLo"],
                {"xscrollLo": 1.0},
                ["lives"],
            ),
            ("xscrollLo",),
            ("score",),
            "lives",
            ("levelLo",),
        ),
        (
            a_map(["progress", "health", "time"], {"progress": 1.0}, ["health"]),
            ("progress",),
            (),
            None,
            (),
        ),
        (
            a_map(["score0", "score1", "stage", "life"], {"score0": 1.0, "score1": 10.0}, ["life"]),
            (),
            ("score0", "score1"),
            "life",
            ("stage",),
        ),
        (
            a_map(
                ["things_found", "scrolling", "lives", "gameover"],
                {"things_found": 1.0},
                ["gameover"],
            ),
            (),
            ("things_found",),
            "lives",
            (),
        ),
        (
            a_map(["score", "bonus_level_score", "level", "lives"], {"lives": -1.0}, []),
            (),
            ("score", "bonus_level_score"),
            "lives",
            ("level",),
        ),
    ],
)
def test_which_values_mean_what_is_chosen_by_rule(
    the_map: ValueMap,
    progress: tuple[str, ...],
    score: tuple[str, ...],
    lives: str | None,
    levels: tuple[str, ...],
) -> None:
    assert the_map.progress_names == progress
    assert the_map.score_names == score
    assert the_map.lives_name == lives
    assert the_map.level_names == levels


@pytest.mark.parametrize(
    ("names", "health"),
    [
        (["score", "health", "lives"], "health"),
        (["Health"], "Health"),
        (["energy"], "energy"),
        (["energy", "health"], "health"),
        (["enemy_health", "health_1", "health2", "energy_lo", "energy_tanks", "life"], None),
        ([], None),
    ],
)
def test_health_is_the_one_value_so_named(names: list[str], health: str | None) -> None:
    """T-823: not an enemy's, not one of several players', not half of one."""
    assert a_map(names, {}, []).health_name == health


def test_file_keys_are_the_whole_file_and_the_file_past_a_16_byte_header(tmp_path: Path) -> None:
    body = bytes(range(256)) * 3
    path = tmp_path / "cartridge.bin"
    path.write_bytes(b"H" * 16 + body)
    assert file_keys(path) == (
        hashlib.sha1(b"H" * 16 + body).hexdigest(),
        hashlib.sha1(body).hexdigest(),
    )


def test_file_keys_of_a_tiny_or_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "tiny.bin"
    path.write_bytes(b"abc")
    assert file_keys(path) == (hashlib.sha1(b"abc").hexdigest(),)
    assert file_keys(tmp_path / "nothing.bin") == ()


def test_a_game_file_finds_its_map_by_the_headerless_key(tmp_path: Path) -> None:
    body = b"our own tiny cartridge" * 40
    path = tmp_path / "ours.bin"
    path.write_bytes(b"\x00" * 16 + body)
    folder = bundle(tmp_path, {hashlib.sha1(body).hexdigest(): entry({"lives": spec(3)})})
    assert find(file_keys(path), "NES", folder) is not None


def test_the_shipped_maps_all_load() -> None:
    maps = shipped("NES")
    assert len(maps) == 301
    assert all(len(key) == 40 and key == key.lower() for key in maps)
    assert all(isinstance(m, ValueMap) and m.values for m in maps.values())
    assert sum(1 for m in maps.values() if m.lives_name) > 250
    assert sum(1 for m in maps.values() if m.score_names) > 270
    assert sum(1 for m in maps.values() if m.health_name) > 100


def test_the_shipped_maps_name_no_game_and_carry_their_licence() -> None:
    folder = Path(value_maps.__file__).parent.parent / "value_maps"
    assert sorted(p.name for p in folder.iterdir() if p.name != "__pycache__") == [
        "LICENSE.md",
        "nes.json",
    ]
    games = json.loads((folder / "nes.json").read_text())["games"]
    assert all(set(game) == {"data", "scenario"} for game in games.values())
    assert "MIT License" in (folder / "LICENSE.md").read_text()


# --- a game kept in a zip (T-770: the user's first try found "no value map") ----------------


def test_a_zipped_game_is_listed_under_the_game_inside(tmp_path: Path) -> None:
    import zipfile  # noqa: PLC0415

    body = b"H" * 16 + b"a made-up game" * 50
    plain = tmp_path / "game.bin"
    plain.write_bytes(body)
    zipped = tmp_path / "game.zip"
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("read me.txt", "notes")
        archive.writestr("folder/game.bin", body)
    keys = file_keys(zipped)
    assert set(file_keys(plain)) <= set(keys)
    assert hashlib.sha1(body[16:]).hexdigest() in keys


def test_a_broken_zip_is_just_a_file(tmp_path: Path) -> None:
    path = tmp_path / "game.zip"
    path.write_bytes(b"PK\x03\x04 not really a zip")
    assert file_keys(path) == (
        hashlib.sha1(path.read_bytes()).hexdigest(),
        hashlib.sha1(path.read_bytes()[16:]).hexdigest(),
    )
