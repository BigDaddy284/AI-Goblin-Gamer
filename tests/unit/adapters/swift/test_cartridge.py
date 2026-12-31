"""T-842: what a game file says of its cartridge."""

import hashlib

import pytest
from cartridge import CHR_SIZE, PRG_SIZE, cartridge_bytes

from ai_goblin_gamer.adapters.swift.cartridge import read
from ai_goblin_gamer.core import AdapterError


def _with(**bytes_at: int) -> bytes:
    whole = bytearray(cartridge_bytes())
    for name, value in bytes_at.items():
        whole[int(name[1:])] = value
    return bytes(whole)


def test_a_plain_cartridge() -> None:
    whole = cartridge_bytes()
    got = read(whole)
    assert (got.mapper, got.submapper, got.mirroring, got.region) == (0, 0, "horizontal", "ntsc")
    assert (got.prg, got.chr) == (whole[16 : 16 + PRG_SIZE], bytes(CHR_SIZE))
    assert (got.prg_ram, got.prg_nvram) == (0x2000, 0)
    assert got.sha256 == hashlib.sha256(whole[16:]).hexdigest()


def test_the_board_and_what_goes_with_it() -> None:
    got = read(_with(b6=0x43, b7=0x10))
    assert (got.mapper, got.mirroring, got.prg_ram, got.prg_nvram) == (0x14, "vertical", 0, 0x2000)
    assert read(_with(b6=0x08)).mirroring == "four"
    assert read(_with(b9=1)).region == "other"


def test_text_over_the_end_of_an_old_header_hides_half_of_the_boards_number() -> None:
    assert read(_with(b6=0x40, b7=0x44, b12=0x44, b13=0x21)).mapper == 4


def test_the_second_edition_of_the_header() -> None:
    got = read(_with(b6=0x10, b7=0x08, b8=0x51, b10=0x70))
    assert (got.mapper, got.submapper, got.prg_ram, got.prg_nvram) == (0x101, 5, 0, 0x2000)
    assert read(_with(b7=0x08, b12=1)).region == "other"
    # 2 to the power 14, times 1: the same 16 KiB said the other way
    assert len(read(_with(b4=14 << 2, b7=0x08, b9=0x0F)).prg) == PRG_SIZE


def test_a_trainer_before_the_program_is_passed_over() -> None:
    whole = _with(b6=0x04)
    assert read(whole[:16] + bytes(512) + whole[16:]).prg == whole[16 : 16 + PRG_SIZE]


@pytest.mark.parametrize("contents", [b"", b"NES\x1a", bytes(40), cartridge_bytes()[:-1]])
def test_what_is_no_whole_game_file_is_refused(contents: bytes) -> None:
    with pytest.raises(AdapterError):
        read(contents)
