import dataclasses
import re

import pytest

from ai_goblin_gamer.core import (
    HASH_HEX_LENGTHS,
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)

# --- Button -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A", "start", "P1 Up", "Button 12", "x" * 64])
def test_button_accepts_reported_names(name: str) -> None:
    button = Button(name)
    assert button.name == name
    assert str(button) == name


@pytest.mark.parametrize(
    "name", ["", "   ", " A", "A ", "A\n", "A\tB", "A\x00", "x" * 65, 5, None, b"A"]
)
def test_button_rejects_bad_names(name: object) -> None:
    with pytest.raises(InvalidValueError):
        Button(name)  # type: ignore[arg-type]


def test_button_equality_and_hash_by_name() -> None:
    assert Button("A") == Button("A")
    assert Button("A") != Button("a")
    assert len({Button("A"), Button("A"), Button("B")}) == 2


def test_button_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Button("A").name = "B"  # type: ignore[misc]


# --- Frame --------------------------------------------------------------------------------


@pytest.mark.parametrize("number", [0, 1, 2**40])
def test_frame_accepts_non_negative(number: int) -> None:
    assert Frame(number).number == number


@pytest.mark.parametrize("number", [-1, True, False, 1.0, "3", None])
def test_frame_rejects_bad_numbers(number: object) -> None:
    with pytest.raises(InvalidValueError):
        Frame(number)  # type: ignore[arg-type]


def test_frame_ordering() -> None:
    assert Frame(1) < Frame(2)
    assert max(Frame(5), Frame(3)) == Frame(5)
    assert sorted([Frame(3), Frame(0), Frame(2)]) == [Frame(0), Frame(2), Frame(3)]


def test_frame_advance() -> None:
    assert Frame(10).advance(0) == Frame(10)
    assert Frame(10).advance(5) == Frame(15)
    assert Frame(10).advance(-10) == Frame(0)


def test_frame_advance_below_zero_rejected() -> None:
    with pytest.raises(InvalidValueError):
        Frame(3).advance(-4)


@pytest.mark.parametrize("count", [1.5, True, "1"])
def test_frame_advance_rejects_non_int(count: object) -> None:
    with pytest.raises(InvalidValueError):
        Frame(0).advance(count)  # type: ignore[arg-type]


def test_frames_since() -> None:
    assert Frame(15).frames_since(Frame(10)) == 5
    assert Frame(10).frames_since(Frame(15)) == -5
    assert Frame(7).frames_since(Frame(7)) == 0


def test_frames_since_rejects_non_frame() -> None:
    with pytest.raises(InvalidValueError):
        Frame(1).frames_since(1)  # type: ignore[arg-type]


def test_frame_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Frame(1).number = 2  # type: ignore[misc]


# --- MemoryRegion -------------------------------------------------------------------------


def test_region_construction() -> None:
    region = MemoryRegion("RAM", 0x800, writable=True)
    assert (region.name, region.size, region.writable) == ("RAM", 0x800, True)
    assert MemoryRegion("RAM", 1).writable is False


@pytest.mark.parametrize(
    ("name", "size", "writable"),
    [
        ("", 16, False),
        (" RAM", 16, False),
        ("RAM", 0, False),
        ("RAM", -1, False),
        ("RAM", True, False),
        ("RAM", 16.0, False),
        ("RAM", 16, 1),
        ("RAM", 16, "yes"),
    ],
)
def test_region_rejects_bad_values(name: object, size: object, writable: object) -> None:
    with pytest.raises(InvalidValueError):
        MemoryRegion(name, size, writable)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("address", "inside"), [(0, True), (15, True), (16, False), (-1, False), (2**64, False)]
)
def test_region_contains(address: int, inside: bool) -> None:
    assert MemoryRegion("RAM", 16).contains(address) is inside


def test_region_contains_rejects_non_int() -> None:
    with pytest.raises(InvalidValueError):
        MemoryRegion("RAM", 16).contains(1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(("address", "length"), [(0, 1), (0, 16), (15, 1), (8, 8)])
def test_region_check_range_accepts(address: int, length: int) -> None:
    MemoryRegion("RAM", 16).check_range(address, length)


@pytest.mark.parametrize(
    ("address", "length"),
    [(15, 2), (0, 17), (16, 1), (-1, 1), (0, 0), (0, -1), (2**64, 1), (0, True)],
)
def test_region_check_range_rejects(address: int, length: int) -> None:
    with pytest.raises(InvalidValueError):
        MemoryRegion("RAM", 16).check_range(address, length)


def test_region_check_range_message_names_region() -> None:
    with pytest.raises(InvalidValueError, match="'RAM'"):
        MemoryRegion("RAM", 16).check_range(15, 2)


# --- GameId -------------------------------------------------------------------------------

SHA1 = "0123456789abcdef0123456789abcdef01234567"


def test_game_id_construction() -> None:
    game = GameId("NES", "sha1", SHA1)
    assert (game.system, game.algorithm, game.digest) == ("NES", "sha1", SHA1)


def test_game_id_normalises_digest_case() -> None:
    upper = GameId("NES", "sha1", SHA1.upper())
    assert upper.digest == SHA1
    assert upper == GameId("NES", "sha1", SHA1)
    assert hash(upper) == hash(GameId("NES", "sha1", SHA1))


@pytest.mark.parametrize("algorithm", sorted(HASH_HEX_LENGTHS))
def test_game_id_every_algorithm(algorithm: str) -> None:
    digest = "a" * HASH_HEX_LENGTHS[algorithm]
    assert GameId("GB", algorithm, digest).digest == digest


@pytest.mark.parametrize(
    "digest",
    ["", "xyz" + SHA1[3:], SHA1[:-1], SHA1 + "0", SHA1[:-1] + " ", "0x" + SHA1[2:], 123],
)
def test_game_id_rejects_bad_digest(digest: object) -> None:
    with pytest.raises(InvalidValueError):
        GameId("NES", "sha1", digest)  # type: ignore[arg-type]


@pytest.mark.parametrize("algorithm", ["", "SHA1", "sha512", "md4", None])
def test_game_id_rejects_unknown_algorithm(algorithm: object) -> None:
    with pytest.raises(InvalidValueError):
        GameId("NES", algorithm, SHA1)  # type: ignore[arg-type]


def test_game_id_digest_length_must_match_algorithm() -> None:
    with pytest.raises(InvalidValueError, match="md5"):
        GameId("NES", "md5", SHA1)


@pytest.mark.parametrize(
    "system",
    ["", "N E S", "../NES", "NES/x", "NES\\x", "NES:", "NES*", "-NES", "_NES", "N.ES", "x" * 33, 5],
)
def test_game_id_rejects_unsafe_system(system: object) -> None:
    with pytest.raises(InvalidValueError):
        GameId(system, "sha1", SHA1)  # type: ignore[arg-type]


def test_game_id_key_is_file_name_safe_and_unique() -> None:
    a = GameId("SNES", "sha1", SHA1)
    b = GameId("SNES", "sha1", SHA1[:-1] + "8")
    c = GameId("GBA", "sha1", SHA1)
    assert re.fullmatch(r"[A-Za-z0-9_-]+", a.key)
    assert len({a.key, b.key, c.key}) == 3


# --- Capabilities -------------------------------------------------------------------------

RAM = MemoryRegion("RAM", 0x800, writable=True)
ROM = MemoryRegion("ROM", 0x8000)
BUTTONS = (Button("A"), Button("B"), Button("Start"))
ALL = frozenset(Capability)


def full() -> Capabilities:
    return Capabilities(ALL, (RAM, ROM), BUTTONS)


def test_supports_and_require() -> None:
    caps = Capabilities(frozenset({Capability.SCREEN}))
    assert caps.supports(Capability.SCREEN)
    assert not caps.supports(Capability.WRITE_MEMORY)
    caps.require(Capability.SCREEN)
    with pytest.raises(CapabilityError) as exc:
        caps.require(Capability.WRITE_MEMORY)
    assert exc.value.capability is Capability.WRITE_MEMORY
    assert "can't write memory" in str(exc.value)


def test_missing_lists_unsupported_in_stable_order() -> None:
    assert full().missing() == ()
    caps = Capabilities(frozenset({Capability.SCREEN, Capability.SPEED}))
    expected = tuple(c for c in Capability if c not in {Capability.SCREEN, Capability.SPEED})
    assert caps.missing() == expected


def test_region_lookup() -> None:
    caps = full()
    assert caps.region("ROM") is ROM
    with pytest.raises(InvalidValueError, match="'VRAM'"):
        caps.region("VRAM")


def test_duplicate_region_names_rejected() -> None:
    with pytest.raises(InvalidValueError, match="duplicate memory region"):
        Capabilities(ALL, (RAM, MemoryRegion("RAM", 4)), BUTTONS)


def test_duplicate_buttons_rejected() -> None:
    with pytest.raises(InvalidValueError, match="duplicate buttons"):
        Capabilities(ALL, (RAM,), (Button("A"), Button("A")))


def test_writable_region_without_write_capability_rejected() -> None:
    with pytest.raises(InvalidValueError, match="writable"):
        Capabilities(ALL - {Capability.WRITE_MEMORY}, (RAM,), BUTTONS)


def test_read_memory_without_regions_rejected() -> None:
    with pytest.raises(InvalidValueError, match="region"):
        Capabilities(frozenset({Capability.READ_MEMORY}))


def test_input_without_buttons_rejected() -> None:
    with pytest.raises(InvalidValueError, match="button"):
        Capabilities(frozenset({Capability.INPUT}))


@pytest.mark.parametrize(
    ("supported", "regions", "buttons"),
    [
        ({Capability.SCREEN}, (), ()),
        (frozenset({"screen"}), (), ()),
        (frozenset(), [RAM], ()),
        (frozenset(), (RAM, "ROM"), ()),
        (frozenset(), (), ["A"]),
        (frozenset(), (), ("A",)),
    ],
)
def test_wrong_element_types_rejected(supported: object, regions: object, buttons: object) -> None:
    with pytest.raises(InvalidValueError):
        Capabilities(supported, regions, buttons)  # type: ignore[arg-type]


def test_capabilities_immutable_and_hashable() -> None:
    caps = full()
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.buttons = ()  # type: ignore[misc]
    assert caps == full()
    assert hash(caps) == hash(full())
    assert len({caps, full()}) == 1
