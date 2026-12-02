"""AI vision (T-610): the values the lab named, read live, and how fast it plays.

Hand-made findings shaped like the lab's, and the practice game read only through its adapter.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from ai_goblin_gamer.core import AdapterError, Capability, Frame, GameId, InvalidValueError
from ai_goblin_gamer.ui.vision import (
    CANT_READ,
    MOST_READOUTS,
    NOMINAL_FPS,
    Readout,
    SpeedGauge,
    Vision,
    badge_text,
    read_values,
    readouts,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    HIT_KIND,
    SETTING,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "06100000")


def found(
    subject: str,
    claim: str,
    details: dict[str, object],
    *,
    level: Confidence = Confidence.MEDIUM,
    with_cheats: bool = False,
    imported: bool = False,
) -> Finding:
    count = 2 if level in (Confidence.CONFIRMED, Confidence.HIGH) else 1
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            "tried",
            frames=(Frame(n),),
            trials=2,
            with_cheats=with_cheats,
            details=details,
        )
        for n in range(count)
    )
    return Finding(subject, claim, level, evidence, imported=imported)


def at(address: int) -> str:
    return f"RAM 0x{address:04X}"


def place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def role(name: str, address: int, level: Confidence = Confidence.CONFIRMED) -> Finding:
    details = place(address, named=at(address), role=name)
    return found(f"role: {name}", f"{at(address)} is {name}", details, level=level)


def setting(address: int, **kw: object) -> Finding:
    details = place(address, kind="setting")
    return found(SETTING + at(address), "changes the game", details, **kw)  # type: ignore[arg-type]


def countdown(address: int, **kw: object) -> Finding:
    details = place(address, kind="countdown")
    return found(COUNTDOWN + at(address), "counts down", details, **kw)  # type: ignore[arg-type]


def level_end(address: int) -> Finding:
    details = place(0x0300, value_subject=at(address), after=2)
    return found(END_OF_LEVEL, "a level ends", details, level=Confidence.HIGH)


def book(*findings: Finding) -> Notebook:
    notebook = Notebook(GAME)
    for f in findings:
        notebook.record(f)
    return notebook


@pytest.fixture
def game() -> PracticeAdapter:
    adapter = PracticeAdapter(4)
    adapter.connect()
    return adapter


# --- which values are read out ---------------------------------------------------------------


def test_the_values_the_lab_named_in_the_maps_order() -> None:
    notebook = book(
        countdown(0x0040),
        setting(0x0021),
        setting(0x0020),
        level_end(0x0050),
        role("lives", 0x0011),
        role("health", 0x0010),
        found(HIT_KIND + at(0x0060), "tells hits apart", place(0x0060)),
        found(at(0x0070), "it switches between 0 and 1", place(0x0070)),  # not named
    )
    shown = readouts(notebook)
    assert [(r.name, r.place) for r in shown] == [
        ("health", at(0x0010)),
        ("lives", at(0x0011)),
        ("level counter", at(0x0050)),
        ("setting 1", at(0x0020)),
        ("setting 2", at(0x0021)),
        ("timer", at(0x0040)),
    ]
    assert all((r.region, r.size, r.order) == ("RAM", 1, "little") for r in shown)
    assert [r.address for r in shown] == [0x10, 0x11, 0x50, 0x20, 0x21, 0x40]
    more = readouts(notebook, most=7)
    assert more[-1].name == "what tells hits apart"
    assert len(more) == 7


def test_at_most_a_few_are_read_out() -> None:
    notebook = book(*(setting(0x0020 + n) for n in range(MOST_READOUTS + 3)))
    assert len(readouts(notebook)) == MOST_READOUTS
    assert [r.place for r in readouts(notebook, most=2)] == [at(0x0020), at(0x0021)]
    assert readouts(notebook, most=0) == ()


def test_nothing_named_reads_out_nothing() -> None:
    assert readouts(Notebook(GAME)) == ()
    value = found(at(0x0070), "it switches between 0 and 1", place(0x0070))
    assert readouts(book(value)) == ()


@pytest.mark.parametrize(
    "finding",
    [
        role("health", 0x0010, Confidence.GUESS),
        replace(role("health", 0x0010), imported=True),
        found(
            "role: health",
            "RAM 0x0010 is health",
            place(0x0010, named=at(0x0010), role="health"),
            with_cheats=True,
        ),
        setting(0x0020, level=Confidence.GUESS),
        setting(0x0020, with_cheats=True),
        setting(0x0020, imported=True),
        countdown(0x0040, level=Confidence.GUESS),
        countdown(0x0040, with_cheats=True),
        found(SETTING + "the difficulty", "not a place", place(0x0020)),
    ],
    ids=[
        "role-guess",
        "role-imported",
        "role-cheats-only",
        "setting-guess",
        "setting-cheats-only",
        "setting-imported",
        "timer-guess",
        "timer-cheats-only",
        "not-a-place",
    ],
)
def test_a_value_the_lab_isnt_sure_of_is_not_read_out(finding: Finding) -> None:
    assert readouts(book(finding)) == ()


def test_a_value_not_found_is_not_read_out() -> None:
    search = Evidence(EvidenceKind.RECORDING, "looked; none fits health", supports=False)
    missing = Finding("role: health", "not found", Confidence.UNKNOWN, (search,))
    assert readouts(book(missing)) == ()


def test_a_level_counter_seen_only_with_cheats_is_not_read_out() -> None:
    cheated = found(
        END_OF_LEVEL,
        "a level ends",
        place(0x0300, value_subject=at(0x0050), after=2),
        level=Confidence.HIGH,
        with_cheats=True,
    )
    assert readouts(book(cheated)) == ()


def test_a_value_named_twice_is_read_out_once() -> None:
    shown = readouts(book(role("health", 0x0010), setting(0x0010)))
    assert [(r.name, r.place) for r in shown] == [("health", at(0x0010))]


def test_a_two_byte_value_takes_its_order_from_the_evidence() -> None:
    span = "RAM 0x0040-0x0041"
    big = found(COUNTDOWN + span, "counts down", place(0x0040, size=2, order="big"))
    (readout,) = readouts(book(big))
    assert (readout.place, readout.address, readout.size, readout.order) == (span, 0x40, 2, "big")
    little = found(COUNTDOWN + span, "counts down", place(0x0040, size=2))
    elsewhere = found(SETTING + at(0x0041), "changes the game", place(0x0041, order="big"))
    shown = {r.place: r.order for r in readouts(book(little, elsewhere))}
    assert shown == {at(0x0041): "big", span: "little"}  # not another value's order


# --- reading them ----------------------------------------------------------------------------


def test_each_value_is_read_as_the_emulator_holds_it(game: PracticeAdapter) -> None:
    game.write_memory("RAM", 0x0100, b"\x01\x02", source="test")  # known bytes, set by the test
    one = Readout("one", at(0x0100), "RAM", 0x0100, 1, "little")
    little = Readout("little", "RAM 0x0100-0x0101", "RAM", 0x0100, 2, "little")
    big = replace(little, name="big", order="big")
    values = read_values(game, (one, little, big))
    assert values == ((one, 0x01), (little, 0x0201), (big, 0x0102))
    assert Vision(values).texts() == ("one: 1", "little: 513", "big: 258")


def test_reading_writes_nothing_and_changes_no_history(game: PracticeAdapter) -> None:
    other = PracticeAdapter(4)
    other.connect()
    shown = (Readout("a", at(0x0010), "RAM", 0x0010, 2, "big"),)
    for adapter in (game, other):
        adapter.advance_frames(30)
    before = (len(game.write_log), game.history.clean_start, game.current_frame())
    for _ in range(5):
        read_values(game, shown)
    assert (len(game.write_log), game.history.clean_start, game.current_frame()) == before
    assert game.read_memory("RAM", 0, 64) == other.read_memory("RAM", 0, 64)


def test_a_value_that_cant_be_read_says_so(
    game: PracticeAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = game.capabilities.region("RAM").size
    outside = Readout("far", at(size), "RAM", size, 1, "little")
    inside = Readout("near", at(0x0010), "RAM", 0x0010, 1, "little")
    values = read_values(game, (outside, inside))
    assert values[0] == (outside, None)
    assert values[1][1] == game.read_memory("RAM", 0x0010, 1)[0]
    assert Vision(values).texts()[0] == f"far: {CANT_READ}"

    def broken(*_args: object) -> bytes:
        raise AdapterError("the emulator went away")

    monkeypatch.setattr(game, "_do_read_memory", broken)
    assert read_values(game, (inside,)) == ((inside, None),)


def test_an_emulator_that_cant_read_memory_gets_no_readouts() -> None:
    blind = PracticeAdapter(4, frozenset(Capability) - {Capability.READ_MEMORY})
    blind.connect()
    assert read_values(blind, (Readout("a", at(0x0010), "RAM", 0x0010, 1, "little"),)) == ()


# --- the speed badge -------------------------------------------------------------------------


def test_the_gauge_measures_frames_against_real_time() -> None:
    gauge = SpeedGauge()
    assert gauge.note(0, 10.0) is None  # nothing to measure against yet
    assert gauge.note(0, 10.0) is None  # no time has passed
    assert gauge.note(NOMINAL_FPS // 2, 10.5) == pytest.approx(1.0)  # real time
    assert gauge.note(NOMINAL_FPS, 11.0) == pytest.approx(1.0)
    assert gauge.note(NOMINAL_FPS * 3, 12.0) == pytest.approx(2.0)  # twice over the last second
    assert gauge.note(NOMINAL_FPS * 3 + 30_000, 12.5) == pytest.approx((120 + 30_000) / 1.5 / 60)


def test_the_gauge_looks_back_about_a_second() -> None:
    gauge = SpeedGauge()
    frames = 0
    for tick in range(40):  # four seconds at 10 times real time, every 0.1 s
        frames += NOMINAL_FPS
        speed = gauge.note(frames, tick / 10)
    assert speed == pytest.approx(10.0)
    assert gauge.note(frames, 4.0) == pytest.approx(9.0, abs=0.5)  # it stalls: it drops
    assert gauge.note(frames, 6.0) == 0.0
    assert badge_text(gauge.note(frames, 7.0)) is None


def test_the_gauge_takes_another_frame_rate() -> None:
    gauge = SpeedGauge(fps=50)
    gauge.note(0, 0.0)
    assert gauge.note(100, 1.0) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("speed", "text"),
    [
        (None, None),
        (0.0, None),
        (1.0, None),
        (1.05, None),
        (1.5, "1.5x speed"),
        (2.0, "2x speed"),
        (2.04, "2x speed"),
        (9.94, "9.9x speed"),
        (12.4, "12x speed"),
        (12_345.6, "12,346x speed"),
    ],
)
def test_badge_wording(speed: float | None, text: str | None) -> None:
    assert badge_text(speed) == text
    assert Vision((), speed).badge == text


# --- invalid input ---------------------------------------------------------------------------


def test_invalid_input_is_refused(game: PracticeAdapter) -> None:
    good = Readout("a", at(0x0010), "RAM", 0x0010, 1, "little")
    with pytest.raises(InvalidValueError):
        readouts("a notebook")  # type: ignore[arg-type]
    for most in (-1, 1.5, True):
        with pytest.raises(InvalidValueError):
            readouts(Notebook(GAME), most=most)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        read_values("an adapter", (good,))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        read_values(game, ("health",))  # type: ignore[arg-type]
    for bad in (
        {"name": ""},
        {"place": " "},
        {"region": 3},
        {"address": -1},
        {"address": True},
        {"size": 0},
        {"order": "middle"},
    ):
        with pytest.raises(InvalidValueError):
            replace(good, **bad)
    for speed in ("fast", True, math.inf, math.nan):
        with pytest.raises(InvalidValueError):
            badge_text(speed)  # type: ignore[arg-type]
    for fps in (0, 1.5, True):
        with pytest.raises(InvalidValueError):
            SpeedGauge(fps)  # type: ignore[arg-type]
    gauge = SpeedGauge()
    for frames, now in ((-1, 0.0), (True, 0.0), (1, "now"), (1, math.nan)):
        with pytest.raises(InvalidValueError):
            gauge.note(frames, now)  # type: ignore[arg-type]
    gauge.note(10, 5.0)
    for frames, now in ((9, 6.0), (11, 4.0)):  # time and frames only go forward
        with pytest.raises(InvalidValueError):
            gauge.note(frames, now)
