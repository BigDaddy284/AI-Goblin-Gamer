"""The stable-retro adapter on our own cartridge (T-747b): what it reports, determinism and
exact restore, writes in the write log and a state's history, the lab's own way-in search
(AC 2), the console's RAM laid out as the console's (AC 3), and the package's one emulator in
a process."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from cartridge import (
    A_PRESSES,
    FRAMES,
    HAS_PACKAGE,
    NO_CARTRIDGE_RAM_BOARD,
    POSITION,
    cartridge_bytes,
    let_go_of_retro,
    needs_retro,
    write_cartridge,
)

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    GameId,
    InvalidValueError,
    MemoryRegion,
)

pytestmark = needs_retro


@pytest.fixture(autouse=True)
def _let_go() -> Iterator[None]:
    yield
    let_go_of_retro()


RIGHT, LEFT, A = Button("P1 Right"), Button("P1 Left"), Button("P1 A")
_STRETCHES: list[tuple[tuple[Button, ...], int]] = [
    ((RIGHT,), 12),
    ((LEFT, A), 5),
    ((), 3),
    ((A,), 4),
    ((RIGHT, A), 6),
    ((LEFT,), 9),
]
INPUTS: list[tuple[Button, ...]] = [held for held, frames in _STRETCHES for _ in range(frames)]


def _make(rom: Path) -> EmulatorAdapter:
    from ai_goblin_gamer.adapters.retro import RetroAdapter  # noqa: PLC0415

    return RetroAdapter(rom)


@pytest.fixture
def rom(tmp_path: Path) -> Path:
    return write_cartridge(tmp_path)


@pytest.fixture
def adapter(rom: Path) -> Iterator[EmulatorAdapter]:
    made = _make(rom)
    made.connect()
    yield made
    made.disconnect()


def ram(adapter: EmulatorAdapter) -> bytes:
    return adapter.read_memory("RAM", 0, 2048)


def play(adapter: EmulatorAdapter, inputs: list[tuple[Button, ...]]) -> list[bytes]:
    """Hold each entry's buttons for a frame; the whole RAM after each frame."""
    seen = []
    for held in inputs:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        seen.append(ram(adapter))
    adapter.set_buttons(())
    return seen


# --- what it reports ------------------------------------------------------------------------


def test_capabilities_ram_cartridge_ram_buttons_and_no_speed(adapter: EmulatorAdapter) -> None:
    caps = adapter.capabilities
    # Our cartridge is on mapper 0, where the package's memory map has cartridge RAM.
    assert caps.regions == (
        MemoryRegion("RAM", 2048, writable=True),
        MemoryRegion("Cartridge RAM", 8192, writable=True),
    )
    assert [b.name for b in caps.buttons] == [
        "P1 Up",
        "P1 Down",
        "P1 Left",
        "P1 Right",
        "P1 Start",
        "P1 Select",
        "P1 B",
        "P1 A",
    ]
    # was: only SPEED left out; a moment kept as a file is EmuHawk's alone (T-761)
    assert caps.supported == frozenset(Capability) - {Capability.SPEED, Capability.STATE_FILES}
    with pytest.raises(CapabilityError):
        adapter.set_speed(100)


def test_cartridge_ram_is_not_offered_where_the_package_maps_none(tmp_path: Path) -> None:
    made = _make(write_cartridge(tmp_path, board=NO_CARTRIDGE_RAM_BOARD))
    caps = made.connect()
    assert caps.regions == (MemoryRegion("RAM", 2048, writable=True),)
    with pytest.raises(InvalidValueError):
        made.read_memory("Cartridge RAM", 0, 1)
    made.set_buttons([RIGHT])  # the program runs the same on that board
    made.advance_frames(20)
    assert made.read_memory("RAM", POSITION, 1) != b"\x00"
    made.disconnect()


def test_cartridge_ram_reads_back_what_is_written(adapter: EmulatorAdapter) -> None:
    console = ram(adapter)
    record = adapter.write_memory("Cartridge RAM", 0x1FFF, b"\x5a", source="test")
    adapter.write_memory("Cartridge RAM", 0, b"\x01\x02", source="test")
    assert adapter.read_memory("Cartridge RAM", 0x1FFF, 1) == b"\x5a"
    assert adapter.read_memory("Cartridge RAM", 0, 2) == b"\x01\x02"
    assert adapter.write_log.records[0] == record
    assert ram(adapter) == console  # the console's RAM is another area


def test_the_fingerprint_is_the_sha1_of_the_file(adapter: EmulatorAdapter) -> None:
    digest = hashlib.sha1(cartridge_bytes()).hexdigest()
    assert adapter.game_id() == GameId("NES", "sha1", digest)


def test_a_path_that_is_not_a_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError, match="not a file"):
        _make(tmp_path / "missing.nes")
    with pytest.raises(InvalidValueError, match="not a file"):
        _make(tmp_path)


def test_a_file_the_emulator_cant_load_fails_to_connect(tmp_path: Path) -> None:
    other = tmp_path / "not-a-game.nes"
    other.write_bytes(b"this is no cartridge")
    made = _make(other)
    with pytest.raises(AdapterError, match="emulator operation failed"):
        made.connect()
    assert not made.is_connected


def test_the_screen_is_the_packages_and_restored_with_a_state(adapter: EmulatorAdapter) -> None:
    before = adapter.screen()
    assert (before.width, before.height) == (240, 224)  # the package's picture, edges cut
    assert before.pixels == bytes(240 * 224 * 3)  # nothing drawn yet
    adapter.advance_frames(3)
    handle = adapter.save_state()
    shown = adapter.screen()
    assert (shown.width, shown.height) == (240, 224)
    adapter.advance_frames(5)
    adapter.load_state(handle)
    assert adapter.screen() == shown


def test_the_cartridge_answers_the_pad(adapter: EmulatorAdapter) -> None:
    adapter.power_on()
    adapter.advance_frames(10)  # past the program's start
    start = ram(adapter)
    play(adapter, [(RIGHT,)] * 5)
    after_right = ram(adapter)
    assert after_right[POSITION] == (start[POSITION] + 5) % 256
    assert after_right[FRAMES] == (start[FRAMES] + 5) % 256
    play(adapter, [(LEFT, A)] * 3)
    after_left = ram(adapter)
    assert after_left[POSITION] == (after_right[POSITION] - 3) % 256
    assert after_left[A_PRESSES] == (after_right[A_PRESSES] + 3) % 256


# --- AC 3: the console's RAM, laid out as the console's ---------------------------------------


def test_a_byte_written_at_an_address_is_read_back_at_that_address(
    adapter: EmulatorAdapter,
) -> None:
    adapter.advance_frames(10)
    spots = (0x000, 0x0FF, 0x200, 0x3FF, 0x400, 0x401, 0x5A5, 0x7FF)
    for number, address in enumerate(spots, start=1):
        adapter.write_memory("RAM", address, bytes([0xC0 + number]), source="test")
    whole = ram(adapter)
    for number, address in enumerate(spots, start=1):
        assert whole[address] == 0xC0 + number, hex(address)
        assert adapter.read_memory("RAM", address, 1) == bytes([0xC0 + number])
    # Read as the package's own map has it, at the console's address.
    memory = adapter._memory  # type: ignore[attr-defined]
    for number, address in enumerate(spots, start=1):
        assert memory.extract(address, "|u1") == 0xC0 + number, hex(address)


def test_a_byte_the_package_holds_is_read_at_its_console_address(
    adapter: EmulatorAdapter,
) -> None:
    memory = adapter._memory  # type: ignore[attr-defined]
    for address, value in ((0x123, 0x11), (0x523, 0x22), (0x7FE, 0x33)):
        memory.assign(address, "|u1", value)  # not through the adapter: only to look
        assert adapter.read_memory("RAM", address, 1) == bytes([value]), hex(address)
        assert adapter.read_memory("RAM", address - 1, 3)[1] == value


def _right_counter(adapter: EmulatorAdapter) -> list[int]:
    """The RAM addresses that holding Right raises and holding Left lowers, frame for frame."""
    adapter.power_on()
    adapter.advance_frames(10)
    start = adapter.save_state()
    nothing = play(adapter, [()] * 6)[-1]
    adapter.load_state(start)
    right = play(adapter, [(RIGHT,)] * 6)[-1]
    adapter.load_state(start)
    left = play(adapter, [(LEFT,)] * 6)[-1]
    return [
        a
        for a in range(2048)
        if right[a] == (nothing[a] + 6) % 256 and left[a] == (nothing[a] - 6) % 256
    ]


def test_the_right_counter_is_at_the_same_address_through_both_adapters(rom: Path) -> None:
    retro = _make(rom)
    retro.connect()
    found_retro = _right_counter(retro)
    retro.disconnect()
    assert found_retro == [POSITION]
    if not HAS_PACKAGE:
        pytest.skip("cynes is not installed: compared with the cartridge's own address only")
    from ai_goblin_gamer.adapters.headless import HeadlessAdapter  # noqa: PLC0415

    cynes = HeadlessAdapter(rom)
    cynes.connect()
    found_cynes = _right_counter(cynes)
    cynes.disconnect()
    assert found_cynes == found_retro


# --- AC 2: determinism and exact restore ----------------------------------------------------


def test_the_same_inputs_from_one_state_give_the_same_ram_twice(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    first = play(adapter, INPUTS)
    adapter.load_state(handle)
    second = play(adapter, INPUTS)
    assert first == second
    assert len(set(first)) > 1  # the play changed RAM: the comparison means something


def test_a_load_puts_memory_frame_and_screen_back_exactly(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    memory, frame, screen = ram(adapter), adapter.current_frame(), adapter.screen()
    cartridge = adapter.read_memory("Cartridge RAM", 0, 8192)
    seen = play(adapter, INPUTS)
    assert seen[-1] != memory
    adapter.write_memory("Cartridge RAM", 7, b"\x99", source="test")
    adapter.load_state(handle)
    assert ram(adapter) == memory
    assert adapter.read_memory("Cartridge RAM", 0, 8192) == cartridge
    assert adapter.current_frame() == frame
    assert adapter.screen() == screen


def test_power_on_gives_the_same_first_frames_twice(adapter: EmulatorAdapter) -> None:
    def first_frames() -> list[tuple[bytes, bytes, bytes]]:
        adapter.power_on()
        cart = adapter.read_memory("Cartridge RAM", 0, 8192)
        out = [(ram(adapter), cart, adapter.screen().pixels)]
        for held in INPUTS:
            adapter.set_buttons(held)
            adapter.advance_frames(1)
            cart = adapter.read_memory("Cartridge RAM", 0, 8192)
            out.append((ram(adapter), cart, adapter.screen().pixels))
        adapter.set_buttons(())
        return out

    once = first_frames()
    play(adapter, [(RIGHT,)] * 20)  # somewhere else, then power on again
    adapter.write_memory("Cartridge RAM", 0, b"\x42", source="test")
    assert first_frames() == once
    assert adapter.current_frame().number == len(INPUTS)


def test_power_on_starts_from_frame_0(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(7)
    adapter.power_on()
    assert adapter.current_frame().number == 0
    assert adapter.history.clean_start


def test_buttons_held_stay_held_across_a_load_and_a_power_on(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    adapter.set_buttons([RIGHT])
    adapter.load_state(handle)
    before = ram(adapter)[POSITION]
    adapter.advance_frames(4)
    assert ram(adapter)[POSITION] == (before + 4) % 256
    adapter.power_on()
    adapter.advance_frames(10)
    after = ram(adapter)
    assert after[POSITION] == after[FRAMES]  # Right held on every frame the program counted


# --- writes in the write log, a state's history ----------------------------------------------


def test_every_write_is_logged_and_lands(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    assert adapter.write_log.is_clean
    first = adapter.write_memory("RAM", POSITION, b"\x64", source="test")
    second = adapter.write_memory("RAM", 0x700, b"\x01\x02\x03", source="test")
    assert adapter.write_log.records == (first, second)
    assert ram(adapter)[POSITION] == 0x64
    assert ram(adapter)[0x700:0x703] == b"\x01\x02\x03"
    play(adapter, [(RIGHT,)] * 2)  # the game goes on from the value written
    assert ram(adapter)[POSITION] == 0x66


def test_a_state_saved_after_a_write_has_a_history_that_isnt_clean(
    adapter: EmulatorAdapter,
) -> None:
    adapter.power_on()
    adapter.advance_frames(10)
    clean = adapter.save_state()
    record = adapter.write_memory("RAM", A_PRESSES, b"\x09", source="test")
    dirty = adapter.save_state()
    assert adapter.state_history(clean).clean_start
    assert not adapter.state_history(dirty).clean
    assert adapter.state_history(dirty).writes == (record,)
    adapter.load_state(clean)
    assert adapter.history.clean_start
    assert ram(adapter)[A_PRESSES] != 0x09
    adapter.load_state(dirty)
    assert adapter.history.writes == (record,)
    assert ram(adapter)[A_PRESSES] == 0x09
    assert not adapter.write_log.is_clean


def test_states_go_with_the_connection(rom: Path) -> None:
    made = _make(rom)
    made.connect()
    handle = made.save_state()
    made.disconnect()
    made.connect()
    with pytest.raises(InvalidValueError):
        made.load_state(handle)
    with pytest.raises(InvalidValueError, match="holds no save state"):
        made._do_load_state(handle)
    made.disconnect()


def test_it_makes_no_outside_connection(adapter: EmulatorAdapter) -> None:
    from ai_goblin_gamer.core import offline  # noqa: PLC0415

    assert offline.is_installed()
    before = offline.violations()
    adapter.power_on()
    handle = adapter.save_state()
    play(adapter, INPUTS)
    adapter.load_state(handle)
    adapter.screen()
    assert offline.violations() == before


# --- the package's one emulator in a process ---------------------------------------------------


def test_a_second_adapter_is_refused_while_the_first_is_connected(rom: Path) -> None:
    first, second = _make(rom), _make(rom)
    first.connect()
    with pytest.raises(AdapterError, match="one game at a time"):
        second.connect()
    assert first.is_connected
    first.advance_frames(3)  # the first goes on as it was
    assert first.current_frame().number == 3
    first.disconnect()


def test_a_disconnected_adapters_emulator_is_taken_over(rom: Path) -> None:
    first, second = _make(rom), _make(rom)
    first.connect()
    first.advance_frames(30)
    first.disconnect()
    second.connect()
    assert second.current_frame().number == 0
    second.advance_frames(12)
    seen = ram(second)
    second.disconnect()
    first.connect()  # the first powers on afresh: its emulator went to the second
    assert first.current_frame().number == 0
    first.advance_frames(12)
    assert ram(first) == seen
    first.disconnect()


def test_an_adapter_let_go_keeps_running_its_game(rom: Path) -> None:
    made = _make(rom)
    made.connect()
    made.advance_frames(25)
    made.disconnect()
    made.connect()  # nothing else took the emulator: the game is where it was
    assert made.current_frame().number == 25
    made.disconnect()


# --- a game that stops -------------------------------------------------------------------------


def test_a_jammed_processor_is_said_once_and_frames_go_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    made = _make(write_cartridge(tmp_path, jammed=True))
    made.connect()
    handle = made.save_state()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.adapters.retro"):
        made.advance_frames(3)
        made.advance_frames(2)
    assert made.current_frame().number == 5
    said = [r.getMessage() for r in caplog.records if "processor stopped" in r.getMessage()]
    assert len(said) == 1
    made.load_state(handle)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.adapters.retro"):
        made.advance_frames(1)
    assert any("processor stopped" in r.getMessage() for r in caplog.records)
    made.disconnect()


def test_a_game_that_runs_is_never_said_to_be_jammed(
    adapter: EmulatorAdapter, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.adapters.retro"):
        play(adapter, INPUTS)
    assert not [r for r in caplog.records if "processor stopped" in r.getMessage()]


def test_the_jam_is_read_from_the_packages_state() -> None:
    from ai_goblin_gamer.adapters.retro import jammed  # noqa: PLC0415

    def state(flag: int, *, before: bytes = b"") -> bytes:
        cpu = b"PC\x00\x00" + (2).to_bytes(4, "little") + b"\x00\x80" + before
        jam = b"JAMM" + (1).to_bytes(4, "little") + bytes([flag])
        return (
            bytes(16)
            + b"\x01"
            + len(cpu).to_bytes(4, "little")
            + cpu
            + b"\x02"
            + len(jam).to_bytes(4, "little")
            + jam
        )

    assert jammed(state(1)) is True
    assert jammed(state(0)) is False
    # The name inside another chunk's data is not the flag.
    fake = b"RAM\x00" + (9).to_bytes(4, "little") + b"JAMM\x01\x00\x00\x00\x01"
    assert jammed(state(0, before=fake)) is False
    assert jammed(b"not a state") is None
    assert jammed(bytes(16)) is None


# --- the lab's own way-in search -------------------------------------------------------------


@pytest.mark.slow
def test_reach_play_finds_play_and_the_right_left_sign(adapter: EmulatorAdapter) -> None:
    from ai_goblin_gamer.understanding import reach_play  # noqa: PLC0415

    adapter.power_on()
    found = reach_play(adapter)
    assert found.shows_play
    assert found.opposed == (("RAM", POSITION, "P1 Right", "P1 Left"),)
    assert found.presses == ()  # on our cartridge play answers from power-on
    assert {"P1 Right", "P1 Left"} <= set(found.responsive)
    assert adapter.write_log.is_clean  # it only pressed buttons
