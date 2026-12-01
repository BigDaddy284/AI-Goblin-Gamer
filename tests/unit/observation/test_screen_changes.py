from __future__ import annotations

import time

import numpy as np
import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Capability, Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.observation.screen_changes import ScreenChanges, diff_screens, screen_array
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")


def canvas(
    width: int = 10, height: int = 8, colour: tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    return np.tile(np.array(colour, dtype=np.uint8), (height, width, 1))


def image(array: np.ndarray) -> ScreenImage:
    h, w, _ = array.shape
    return ScreenImage(w, h, array.astype(np.uint8).tobytes())


def square_at(x: int, y: int) -> ScreenImage:
    a = canvas()
    a[y : y + 2, x : x + 2] = (255, 255, 255)
    return image(a)


def test_identical() -> None:
    d = diff_screens(square_at(1, 1), square_at(1, 1))
    assert (d.changed, d.box, d.fraction) == (0, None, 0.0)


def test_one_pixel() -> None:
    a = canvas()
    b = canvas()
    b[3, 4] = (1, 0, 0)
    d = diff_screens(image(a), image(b))
    assert (d.changed, d.total, d.box) == (1, 80, (4, 3, 1, 1))


def test_moving_square_box() -> None:
    d = diff_screens(square_at(1, 1), square_at(5, 4))
    assert d.changed == 8
    assert d.box == (1, 1, 6, 5)


def test_tolerance() -> None:
    a, b = canvas(), canvas()
    b[0, 0] = (10, 0, 0)
    b[1, 1] = (0, 100, 0)
    assert diff_screens(image(a), image(b), tolerance=10).changed == 1
    assert diff_screens(image(a), image(b), tolerance=9).changed == 2
    for bad in (-1, 255, 1.5, True):
        with pytest.raises(InvalidValueError):
            diff_screens(image(a), image(b), tolerance=bad)  # type: ignore[arg-type]


def test_sizes_must_match() -> None:
    with pytest.raises(InvalidValueError):
        diff_screens(image(canvas(10, 8)), image(canvas(8, 10)))


def recording_of(screens: list[ScreenImage | None]) -> Recording:
    recording = Recording(GAME, ())
    for i, screen in enumerate(screens):
        recording._append(FrameRecord(Frame(i), frozenset(), {}, screen))
    return recording


def test_pairs_skip_frames_without_screens() -> None:
    changes = ScreenChanges(
        recording_of([square_at(0, 0), None, square_at(1, 0), None, square_at(1, 0)])
    )
    assert changes.indices == (0, 2, 4)
    assert changes.pairs == 2
    assert changes.fractions()[1] == 0.0


def test_static_mask_and_motion_box() -> None:
    changes = ScreenChanges(recording_of([square_at(0, 0), square_at(2, 0), square_at(2, 3)]))
    static = changes.static_mask()
    touched = np.zeros((8, 10), dtype=bool)
    for x, y in ((0, 0), (2, 0), (2, 3)):
        touched[y : y + 2, x : x + 2] = True
    assert np.array_equal(static, ~touched)
    assert changes.motion_box() == (0, 0, 4, 5)


def test_no_motion() -> None:
    changes = ScreenChanges(recording_of([square_at(0, 0), square_at(0, 0)]))
    assert changes.motion_box() is None


def test_scene_cuts() -> None:
    flip = image(canvas(colour=(200, 50, 50)))
    changes = ScreenChanges(
        recording_of([square_at(0, 0), square_at(1, 0), flip, image(canvas(8, 10))])
    )
    assert changes.scene_cuts() == (2, 3)
    assert changes.fractions()[2] == 1.0
    with pytest.raises(InvalidValueError):
        changes.scene_cuts(0)
    with pytest.raises(InvalidValueError):
        changes.static_mask()  # size changed


def test_too_few_screens() -> None:
    assert ScreenChanges(recording_of([square_at(0, 0)])).fractions() == ()
    assert ScreenChanges(recording_of([None])).pairs == 0
    with pytest.raises(InvalidValueError):
        ScreenChanges(recording_of([None])).static_mask()


def test_practice_brute_force_and_speed() -> None:
    adapter = PracticeAdapter(2, frozenset(Capability))
    adapter.connect()
    recorder = Recorder(adapter, [], screen=True)
    recorder.start()
    buttons = adapter.capabilities.buttons
    for i in range(600):
        recorder.step([buttons[(i // 7) % len(buttons)]] if i % 4 == 0 else [])
    recording = recorder.recording
    started = time.monotonic()
    changes = ScreenChanges(recording)
    fractions = changes.fractions()
    changes.scene_cuts()
    changes.static_mask()
    assert time.monotonic() - started < 5
    records = recording.records
    for k in (0, 10, 100, 599):
        a, b = records[k].screen, records[k + 1].screen
        assert a is not None
        assert b is not None
        brute = sum(
            1
            for p in range(a.width * a.height)
            if a.pixels[p * 3 : p * 3 + 3] != b.pixels[p * 3 : p * 3 + 3]
        )
        assert fractions[k] == brute / (a.width * a.height)
    first = records[0].screen
    assert first is not None
    assert screen_array(first).shape == (first.height, first.width, 3)
