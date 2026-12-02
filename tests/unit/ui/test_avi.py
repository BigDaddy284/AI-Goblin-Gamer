"""Show-mode video files (T-620a): Motion JPEG in AVI, written by the lab itself.

The file is checked here with a plain RIFF walk written for the test, by the AVI layout itself
(chunk ids, sizes and the standard header fields), not with the writer's own constants.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.avi import PART_LIMIT, AviFile, AviWriter, jpeg_size, read_avi


def sof(width: int, height: int) -> bytes:
    """A JPEG frame header (baseline, one component) giving the picture's size."""
    return b"\xff\xc0" + struct.pack(">HBHHB3B", 11, 8, height, width, 1, 1, 0x11, 0)


def jpeg(n: int, size: int = 100, width: int = 8, height: int = 8) -> bytes:
    """A JPEG picture's start mark, frame header and end mark, each frame different."""
    body = bytes((n * 7 + k) % 251 for k in range(size))
    return b"\xff\xd8" + sof(width, height) + b"\xff\xda" + body + b"\xff\xd9"


def chunks(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int]]:
    """(id, where its data starts, its size) for each chunk between start and end."""
    out = []
    at = start
    while at < end:
        kind = data[at : at + 4]
        size = struct.unpack_from("<I", data, at + 4)[0]
        out.append((kind, at + 8, size))
        at += 8 + size + (size & 1)
    assert at == end  # the chunks fill the space exactly
    return out


def walk(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    assert data[:4] == b"RIFF"
    assert struct.unpack_from("<I", data, 4)[0] == len(data) - 8
    assert data[8:12] == b"AVI "
    top = chunks(data, 12, len(data))
    assert [k for k, _, _ in top] == [b"LIST", b"LIST", b"idx1"]
    (_, hdrl, hdrl_size), (_, movi, movi_size), (_, idx, idx_size) = top
    assert data[hdrl : hdrl + 4] == b"hdrl"
    assert data[movi : movi + 4] == b"movi"
    head = chunks(data, hdrl + 4, hdrl + hdrl_size)
    assert [k for k, _, _ in head] == [b"avih", b"LIST"]
    avih = struct.unpack_from("<10I", data, head[0][1])
    strl = head[1][1]
    assert data[strl : strl + 4] == b"strl"
    stream = chunks(data, strl + 4, strl + head[1][2])
    assert [k for k, _, _ in stream] == [b"strh", b"strf"]
    strh = struct.unpack_from("<4s4sI2H8I4h", data, stream[0][1])
    strf = struct.unpack_from("<I2i2H4s5I", data, stream[1][1])
    frames = chunks(data, movi + 4, movi + movi_size)
    assert all(k == b"00dc" for k, _, _ in frames)
    index = [struct.unpack_from("<4s3I", data, idx + 16 * n) for n in range(idx_size // 16)]
    assert idx_size == 16 * len(frames)
    return {
        "data": data,
        "avih": avih,
        "strh": strh,
        "strf": strf,
        "movi": movi,
        "frames": frames,
        "index": index,
    }


def check(path: Path, width: int, height: int, fps: int, frames: list[bytes]) -> None:
    """Everything a player relies on, from the raw bytes."""
    found = walk(path)
    data, avih, strh, strf = found["data"], found["avih"], found["strh"], found["strf"]
    largest = max((len(f) for f in frames), default=0)
    assert avih[0] == 1_000_000 // fps  # microseconds a frame
    assert avih[1] == largest * fps  # the most bytes a second
    assert avih[3] & 0x10  # it has an index
    assert (avih[4], avih[6], avih[7], avih[8], avih[9]) == (
        len(frames),
        1,
        largest,
        width,
        height,
    )
    assert strh[:2] == (b"vids", b"MJPG")
    assert (strh[6], strh[7], strh[9], strh[10]) == (1, fps, len(frames), largest)
    assert strh[13:] == (0, 0, width, height)
    assert strf[6] == width * height * 3  # the size of one picture, unpacked
    assert (strf[0], strf[1], strf[2], strf[3], strf[4], strf[5]) == (
        40,
        width,
        height,
        1,
        24,
        b"MJPG",
    )
    stored = [data[at : at + size] for _, at, size in found["frames"]]
    assert stored == frames  # exactly, in order
    for (kind, flags, offset, size), (_, at, length) in zip(
        found["index"], found["frames"], strict=True
    ):
        assert (kind, flags, size) == (b"00dc", 0x10, length)
        assert found["movi"] + offset == at - 8  # from "movi" to the frame's own header
    assert read_avi(path) == AviFile(width, height, fps, tuple(frames))


def test_frames_are_kept_exactly_in_a_well_formed_file(tmp_path: Path) -> None:
    frames = [jpeg(n, size, 640, 480) for n, size in enumerate([100, 37, 250, 1, 64])]  # odd too
    path = tmp_path / "run.avi"
    with AviWriter(path, 640, 480, 10) as video:
        for frame in frames:
            video.add(frame)
        assert video.frames == len(frames)
    assert video.closed
    assert video.paths == [path]
    check(path, 640, 480, 10, frames)


def test_an_empty_recording_is_still_a_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.avi"
    AviWriter(path, 2, 2, 1).close()
    check(path, 2, 2, 1, [])


def test_a_long_recording_goes_on_in_parts(tmp_path: Path) -> None:
    path = tmp_path / "long.avi"
    (tmp_path / "long-3.avi").write_bytes(b"someone else's")  # never written over
    frames = [jpeg(n, 300, 320, 240) for n in range(20)]
    limit = 2000
    with AviWriter(path, 320, 240, 5, part_limit=limit) as video:
        for frame in frames:
            video.add(frame)
    assert video.paths[:3] == [path, tmp_path / "long-2.avi", tmp_path / "long-4.avi"]
    assert (tmp_path / "long-3.avi").read_bytes() == b"someone else's"
    seen: list[bytes] = []
    for part in video.paths:
        assert part.stat().st_size <= limit
        got = read_avi(part).frames
        assert got  # no empty part
        check(part, 320, 240, 5, list(got))
        seen.extend(got)
    assert seen == frames  # every frame once, in order, none split
    for part in video.paths[:-1]:  # each part was ended only when one more frame wouldn't fit
        assert part.stat().st_size + 8 + len(frames[0]) + (len(frames[0]) & 1) + 16 > limit


def test_a_part_fills_up_to_the_limit(tmp_path: Path) -> None:
    """The first frame that wouldn't fit begins the next part, and not before."""
    path = tmp_path / "exact.avi"
    frame = jpeg(1, 300)
    with AviWriter(path, 8, 8, 1) as video:
        video.add(frame)
    one = path.stat().st_size
    two_frames = one + 8 + len(frame) + (len(frame) & 1) + 16  # its chunk, padded, and index
    for limit, parts in ((two_frames, 1), (two_frames - 1, 2)):
        named = tmp_path / f"limit-{limit}.avi"
        with AviWriter(named, 8, 8, 1, part_limit=limit) as video:
            video.add(frame)
            video.add(frame)
        assert len(video.paths) == parts
        assert all(p.stat().st_size <= limit for p in video.paths)


def test_a_frame_too_big_for_a_part_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "big.avi"
    with AviWriter(path, 8, 8, 1, part_limit=1300) as video:
        video.add(jpeg(1, 10))
        with pytest.raises(InvalidValueError, match="can't fit"):
            video.add(jpeg(2, 2000))
        video.add(jpeg(3, 10))  # and it carries on
    check(path, 8, 8, 1, [jpeg(1, 10), jpeg(3, 10)])


def test_nothing_after_close_and_closing_twice_is_harmless(tmp_path: Path) -> None:
    path = tmp_path / "closed.avi"
    video = AviWriter(path, 8, 8, 1)
    video.add(jpeg(1))
    video.close()
    video.close()
    with pytest.raises(InvalidValueError, match="closed"):
        video.add(jpeg(2))
    check(path, 8, 8, 1, [jpeg(1)])


def test_finished_even_when_recording_stops_with_an_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.avi"

    def record() -> None:
        with AviWriter(path, 8, 8, 1) as video:
            video.add(jpeg(1))
            raise RuntimeError("the window went away")

    with pytest.raises(RuntimeError):
        record()
    check(path, 8, 8, 1, [jpeg(1)])


def test_a_frame_must_be_a_picture_of_the_videos_size(tmp_path: Path) -> None:
    path = tmp_path / "sizes.avi"
    with AviWriter(path, 320, 240, 1) as video:
        video.add(jpeg(1, 10, 320, 240))
        with pytest.raises(InvalidValueError, match="320x240; this one is 320x241"):
            video.add(jpeg(2, 10, 320, 241))
        with pytest.raises(InvalidValueError, match="of no size it says"):
            video.add(b"\xff\xd8" + b"\xff\xda" + b"data" + b"\xff\xd9")
    check(path, 320, 240, 1, [jpeg(1, 10, 320, 240)])


def test_a_pictures_size_is_read_from_its_frame_header() -> None:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + bytes(9)
    with_app = b"\xff\xd8" + app0 + sof(1280, 823) + b"\xff\xd9"
    assert jpeg_size(with_app) == (1280, 823)  # after another segment
    filled = b"\xff\xd8" + b"\xff" + sof(640, 480) + b"\xff\xd9"
    assert jpeg_size(filled) == (640, 480)  # after a fill byte
    progressive = jpeg(1).replace(b"\xff\xc0", b"\xff\xc2")
    assert jpeg_size(progressive) == (8, 8)
    after_data = b"\xff\xd8\xff\xda\x00\x02" + sof(9, 9) + b"\xff\xd9"
    assert jpeg_size(after_data) is None  # picture data before any header
    assert jpeg_size(b"\xff\xd8\x00" + sof(9, 9)[1:] + b"\xff\xd9") is None  # not a marker
    assert jpeg_size(b"\xff\xd8\xff\xc0\x00\x05\xff\xd9") is None  # a header cut short
    too_short = b"\xff\xd8\xff\xc0\x00\x05" + bytes([8, 0, 9, 0, 9]) + b"\xff\xd9"
    assert jpeg_size(too_short) is None  # a header too short to hold a size
    assert jpeg_size(b"\xff\xd8\xff\xd9") is None  # nothing in it
    assert jpeg_size(b"not a picture") is None


@pytest.mark.parametrize(
    "frame",
    [b"", b"\xff\xd8\xff\xd9"[:3], b"\x89PNG\r\n\x1a\n\xff\xd9", b"\xff\xd8 no end", "text"],
)
def test_a_frame_must_be_a_jpeg_picture(tmp_path: Path, frame: Any) -> None:
    path = tmp_path / "x.avi"
    with AviWriter(path, 8, 8, 1) as video, pytest.raises(InvalidValueError):
        video.add(frame)
    check(path, 8, 8, 1, [])


BAD: Any = "nonsense"


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 8, 1, {}),
        (8, 0, 1, {}),
        (16385, 8, 1, {}),
        (8, True, 1, {}),
        (8, 8, 0, {}),
        (8, 8, 121, {}),
        (8, 8, 2.5, {}),
        (8, 8, 1, {"part_limit": 100}),
        (8, 8, 1, {"part_limit": PART_LIMIT + 1}),
    ],
)
def test_impossible_sizes_rates_and_limits_are_refused(
    tmp_path: Path, arguments: tuple[Any, Any, Any, dict[str, Any]]
) -> None:
    width, height, fps, extra = arguments
    path = tmp_path / "x.avi"
    with pytest.raises(InvalidValueError):
        AviWriter(path, width, height, fps, **extra)
    assert not path.exists()  # nothing half-written


def test_a_part_that_cant_be_begun_still_leaves_the_last_one_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "full.avi"
    opened = Path.open

    def no_second_part(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "full-2.avi":
            raise OSError("the disk is full")
        return opened(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_second_part)
    video = AviWriter(path, 8, 8, 1, part_limit=600)
    video.add(jpeg(1, 300))
    with pytest.raises(OSError, match="disk is full"):
        video.add(jpeg(2, 300))
    video.close()  # nothing more to finish, and no error
    assert video.closed
    check(path, 8, 8, 1, [jpeg(1, 300)])


def test_where_it_can_and_cant_write(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError, match="no folder"):
        AviWriter(tmp_path / "missing" / "x.avi", 8, 8, 1)
    there = tmp_path / "there.avi"
    there.write_bytes(b"keep me")
    with pytest.raises(InvalidValueError, match="already there"):
        AviWriter(there, 8, 8, 1)
    assert there.read_bytes() == b"keep me"
    with pytest.raises(InvalidValueError):
        AviWriter(BAD, 8, 8, 1)


def test_reading_back_refuses_what_isnt_right(tmp_path: Path) -> None:
    path = tmp_path / "good.avi"
    with AviWriter(path, 8, 8, 1) as video:
        video.add(jpeg(1))
        video.add(jpeg(2))
    good = path.read_bytes()
    found = walk(path)
    first_frame = found["frames"][0][1]
    index_entry = found["index"]
    assert index_entry
    damaged = {
        "short": good[:100],
        "size": good[:4] + struct.pack("<I", 1) + good[8:],
        "frame id": good[: first_frame - 8] + b"01dc" + good[first_frame - 4 :],
        "picture": good[:first_frame] + b"\x00" + good[first_frame + 1 :],
        "index": good[:-4] + struct.pack("<I", 999),
        "frame size": good.replace(sof(8, 8), sof(8, 9), 1),
    }
    for name, data in damaged.items():
        bad = tmp_path / f"{name.replace(' ', '-')}.avi"
        bad.write_bytes(data)
        with pytest.raises(InvalidValueError):
            read_avi(bad)
    with pytest.raises(InvalidValueError):
        read_avi(BAD)
