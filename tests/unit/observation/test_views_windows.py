"""T-729 Part B: windows onto read-only memory that can be switched (B1 to B7).

The snapshots are written here by hand from seeded bytes; no fact of any console or game.
Small (2,048 bytes) changes; Rom (32,768 bytes) can't be written and never changes; Bus
(65,536 bytes) shows Small four times and, at offset 0x8000, a 16,384-byte window that shows
Rom's bytes from offset 0 at some moments and from offset 16,384 at others.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence

import pytest

from ai_goblin_gamer.core import InvalidValueError, MemoryRegion
from ai_goblin_gamer.observation import views as views_module
from ai_goblin_gamer.observation.views import (
    MOST_UNWATCHED,
    WINDOW_BLOCK,
    WINDOW_VARIETY,
    View,
    Views,
    judge,
)
from ai_goblin_gamer.understanding import views_finding
from ai_goblin_gamer.understanding.views import kept_claim, view_claim
from practice_adapter import PracticeAdapter

MOMENTS = 8
SMALL, ROM, BUS = 2048, 32768, 65536
SMALL_AT = (0x0000, 0x0800, 0x1000, 0x1800)
WINDOW_AT, WINDOW = 0x8000, 16384
ROM_FROM = (0, 16384, 0, 0, 16384, 16384, 0, 16384)  # which half of Rom the window shows


def seeded(seed: int, size: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(size))


def smalls() -> list[bytes]:
    """Small at each moment: 300 bytes that change from moment to moment, the rest still."""
    base = bytearray(seeded(1, SMALL))
    out = []
    for moment in range(MOMENTS):
        for address in range(300):
            base[address] = (base[address] + address % 7 + 1) % 256
        out.append(bytes(base))
        del moment
    return out


def snapshots(
    *, own: int = 0, rom_from: Sequence[int] = ROM_FROM, blank: bool = False
) -> dict[str, list[bytes]]:
    """Small, Rom and Bus at each moment. ``own``: that many bytes of Bus, outside Small's
    copies and the window, change from moment to moment. ``blank``: the window shows only
    zeros and ones (fewer than ``WINDOW_VARIETY`` values) instead of Rom."""
    rom = seeded(2, ROM)
    rest = seeded(3, BUS)
    small = smalls()
    bus = []
    for moment in range(MOMENTS):
        data = bytearray(rest)
        for at in SMALL_AT:
            data[at : at + SMALL] = small[moment]
        if blank:
            data[WINDOW_AT : WINDOW_AT + WINDOW] = bytes((moment + i) % 2 for i in range(WINDOW))
        else:
            start = rom_from[moment]
            data[WINDOW_AT : WINDOW_AT + WINDOW] = rom[start : start + WINDOW]
        for k in range(own):
            data[0x4000 + k] = (data[0x4000 + k] + moment) % 256
        bus.append(bytes(data))
    return {"Small": small, "Rom": [rom] * MOMENTS, "Bus": bus}


def regions(*, rom_writable: bool = False) -> list[MemoryRegion]:
    return [
        MemoryRegion("Small", SMALL, writable=True),
        MemoryRegion("Rom", ROM, writable=rom_writable),
        MemoryRegion("Bus", BUS, writable=True),
    ]


def plain(value: object) -> object:
    """Details as stored (read-only mappings and tuples) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return value


def changed_in(seen: dict[str, list[bytes]], name: str) -> int:
    rows = seen[name]
    return sum(1 for i in range(len(rows[0])) if len({r[i] for r in rows}) > 1)


def test_b1_bus_is_a_view_of_small_and_of_windows_onto_rom() -> None:
    seen = snapshots()
    changed = changed_in(seen, "Bus")
    # 4 x 300 changing bytes of Small's copies, and the window's bytes that differ between
    # Rom's two halves (16,311 of 16,384 for these seeded bytes).
    rom = seen["Rom"][0]
    halves = sum(1 for i in range(WINDOW) if rom[i] != rom[WINDOW + i])
    assert halves == 16311
    assert changed == 4 * 300 + halves
    found = judge(regions(), seen)
    assert found == Views(
        [View("Bus", (("Small", SMALL_AT),), changed, changed, windows=(("Rom", 64),))]
    )
    assert found.kept == ()
    (view,) = found
    assert view.unwatched == 0


def test_b2_with_rom_writable_bus_is_kept_as_before() -> None:
    seen = snapshots()
    found = judge(regions(rom_writable=True), seen)
    changed = changed_in(seen, "Bus")
    assert tuple(found) == ()
    assert found.kept == (View("Bus", (("Small", SMALL_AT),), changed, 1200),)
    assert kept_claim(found.kept[0]) == (
        "kept Bus: it shows Small but 16311 changing bytes of it are its own"
    )


def test_b3_a_block_not_found_in_rom_at_one_moment_is_not_a_window() -> None:
    seen = snapshots()
    bus = [bytearray(b) for b in seen["Bus"]]
    bus[5][WINDOW_AT + 3 * WINDOW_BLOCK + 17] ^= 0xFF  # block 3, at one moment only
    seen["Bus"] = [bytes(b) for b in bus]
    found = judge(regions(), seen)
    changed = changed_in(seen, "Bus")
    assert tuple(found) == ()  # kept, then
    (view,) = found.kept
    assert view.windows == (("Rom", 63),)
    assert view.unwatched == changed - view.covered
    # Block 3's changing bytes (those differing between Rom's halves, and the one changed by
    # hand) are no longer covered.
    rom = seen["Rom"][0]
    block = range(3 * WINDOW_BLOCK, 4 * WINDOW_BLOCK)
    assert view.unwatched == sum(1 for i in block if rom[i] != rom[WINDOW + i] or i == 3 * 256 + 17)
    assert view.unwatched > MOST_UNWATCHED


def test_b3_a_blank_block_proves_nothing() -> None:
    seen = snapshots(blank=True)
    # Rom holds runs of zeros and ones only where the seeded bytes happen to: none as long.
    found = judge(regions(), seen)
    assert tuple(found) == ()
    (kept,) = found.kept
    assert kept.windows == ()
    assert kept.unwatched == WINDOW
    assert WINDOW_VARIETY == 16


def test_b3_blank_blocks_inside_rom_still_prove_nothing() -> None:
    """A Rom that holds the blank block too: the variety guard alone keeps it out."""
    seen = snapshots(blank=True)
    rom = bytearray(seen["Rom"][0])
    rom[0 : WINDOW_BLOCK + 1] = bytes(i % 2 for i in range(WINDOW_BLOCK + 1))  # both phases
    seen["Rom"] = [bytes(rom)] * MOMENTS
    found = judge(regions(), seen)
    assert tuple(found) == ()
    assert found.kept[0].windows == ()


def test_b3_a_window_is_found_whatever_offset_each_moment_shows() -> None:
    """The window shows Rom from a different place at each moment: still a window."""
    starts = (0, 256, 512, 16384, 1000, 7, 16000, 3)
    found = judge(regions(), snapshots(rom_from=starts))
    (view,) = found
    assert view.windows == (("Rom", 64),)


@pytest.mark.parametrize(("own", "kept"), [(64, False), (65, True)])
def test_b4_bytes_of_its_own_up_to_64_still_a_view(own: int, kept: bool) -> None:
    seen = snapshots(own=own)
    found = judge(regions(), seen)
    changed = changed_in(seen, "Bus")
    expected = View("Bus", (("Small", SMALL_AT),), changed, changed - own, windows=(("Rom", 64),))
    if kept:
        assert tuple(found) == ()
        assert found.kept == (expected,)
    else:
        assert found == Views([expected])


def test_b5_an_area_that_is_nothing_but_a_window_is_a_view_showing_no_area() -> None:
    seen = snapshots()
    window = [b[WINDOW_AT : WINDOW_AT + WINDOW] for b in seen["Bus"]]
    only = {"Rom": seen["Rom"], "Window": window}
    found = judge([MemoryRegion("Rom", ROM), MemoryRegion("Window", WINDOW)], only)
    assert found == Views([View("Window", (), 16311, 16311, windows=(("Rom", 64),))])


def test_b5_a_view_is_checked() -> None:
    with pytest.raises(InvalidValueError, match="at least one other area or window"):
        View("Bus", (), 3, 3)
    for bad in (
        (("Rom", 0),),
        (("Bus", 2),),
        (("", 2),),
        (("Rom", True),),
        (("Rom", 1), ("Rom", 2)),
    ):
        with pytest.raises(InvalidValueError):
            View("Bus", (), 3, 3, windows=bad)
    assert View("Bus", (), 3, 3, windows=(("Rom", 1),)).windows == (("Rom", 1),)


def test_b5_bus_is_never_a_source_of_its_own_windows() -> None:
    """An area that can't be written, whose bytes repeat a block of itself, is not a window
    onto itself."""
    data = seeded(4, 1024)
    one = data + data
    two = data[::-1] * 2
    found = judge([MemoryRegion("Solo", 2048)], {"Solo": [one, two]})
    assert tuple(found) == ()
    assert found.kept == ()


def test_b6_the_same_result_whatever_order_four_areas_are_listed_in() -> None:
    seen = snapshots()
    other = seeded(5, 4096)
    seen["Other"] = [other] * MOMENTS  # writable, never changing
    areas = [*regions(), MemoryRegion("Other", 4096, writable=True)]
    results = {
        (tuple(judge(order, seen)), judge(order, seen).kept)
        for order in itertools.permutations(areas)
    }
    assert len(results) == 1


def test_b6_find_views_reads_the_read_only_areas_too() -> None:
    """``find_views`` reads every area the emulator lists, read-only ones included, and hands
    them to ``judge`` (the T-704 suite drives it on an emulator)."""
    calls: list[list[str]] = []
    real = views_module.judge

    def spy(regions: Sequence[MemoryRegion], seen: object) -> Views:
        calls.append([r.name for r in regions])
        return real(regions, seen)  # type: ignore[arg-type]

    game = PracticeAdapter(3)
    game.connect()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(views_module, "judge", spy)
        views_module.find_views(game)
    assert calls == [[r.name for r in game.capabilities.regions]]


def test_b7_the_findings_claims_name_the_windows() -> None:
    seen = snapshots()
    (view,) = judge(regions(), seen)
    assert view_claim(view) == (
        "Bus shows Small (4 times) and windows onto Rom (64 blocks of 256 bytes): left out, "
        "so each byte is watched once; every byte of it that changed is in an area it shows"
    )
    finding = views_finding(judge(regions(), seen))
    assert finding.claim == view_claim(view)
    details = finding.evidence[0].details
    assert plain(details["windows"]) == [{"region": "Bus", "onto": "Rom", "blocks": 64}]
    assert details["window_block"] == 256
    assert details["window_variety"] == 16

    own = snapshots(own=65)
    held = judge(regions(), own)
    assert kept_claim(held.kept[0]) == (
        "kept Bus: it shows Small and windows onto Rom (64 blocks of 256 bytes) but 65 "
        "changing bytes of it are its own"
    )
    own64 = judge(regions(), snapshots(own=64))
    assert view_claim(own64[0]) == (
        "Bus shows Small (4 times) and windows onto Rom (64 blocks of 256 bytes): left out, "
        "so each byte is watched once; 64 changing bytes of it are in no other area and are "
        "no longer watched"
    )
    window = [b[WINDOW_AT : WINDOW_AT + WINDOW] for b in seen["Bus"]]
    (alone,) = judge(
        [MemoryRegion("Rom", ROM), MemoryRegion("Window", WINDOW)],
        {"Rom": seen["Rom"], "Window": window},
    )
    assert view_claim(alone) == (
        "Window shows windows onto Rom (64 blocks of 256 bytes): left out, so each byte is "
        "watched once; every byte of it that changed is in an area it shows"
    )


def test_b7_a_finding_without_windows_is_exactly_as_before() -> None:
    view = View("System", (("Work", (0, 2048)),), 100, 100)
    finding = views_finding([view])
    details = finding.evidence[0].details
    assert set(details) == {"moments", "frames", "min_changing", "views"}
    assert plain(details["views"]) == [
        {
            "region": "System",
            "shows": [{"region": "Work", "offsets": [0, 2048]}],
            "changed": 100,
            "covered": 100,
        }
    ]
    assert "window" not in finding.evidence[0].summary
    assert finding.claim == (
        "System shows Work (2 times): left out, so each byte is watched once; every byte of it "
        "that changed is in an area it shows"
    )
