"""The real-emulator check (T-119), run here against the real Lua script under the mock."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from pathlib import Path

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters import bizhawk_check
from ai_goblin_gamer.adapters.base import StateHandle
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.adapters.bizhawk_check import (
    LOOK,
    CheckResult,
    differing,
    run_checks,
    wait_for_loss,
)
from ai_goblin_gamer.cli import check_bizhawk, main
from ai_goblin_gamer.core import Button, Frame
from practice_adapter import PracticeAdapter


def test_every_check_passes_against_the_mock() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        lines: list[str] = []
        results = run_checks(adapter, lines.append)
        assert [r.outcome for r in results if r.outcome not in ("PASS", LOOK)] == []
        assert len(lines) == len(results) == 13  # T-623b: replays; T-624b: changed reads
        assert "power-on" in lines[-1]
        assert any("dropping states" in line and "PASS" in line for line in lines)
        assert len(emuhawk.states) < 10  # the 200 short-lived states were all dropped
        assert adapter.history.clean  # the one write was undone by loading back
        assert len(adapter.write_log) == 1
        emuhawk.reconnect = False
        emuhawk.vanish()
        loss = wait_for_loss(adapter, 5, every=0.05)
        assert loss.outcome == "PASS", loss.detail
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


class CountingAdapter(BizHawkAdapter):
    def __init__(self, **kwargs: float) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.reads: dict[str, int] = {}

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads[region] = self.reads.get(region, 0) + 1
        return super()._do_read_memory(region, address, length)


def test_read_only_domains_are_read_once_not_for_every_comparison() -> None:
    # A large cartridge re-read for every comparison would make the check take many minutes.
    adapter = CountingAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        read_only = [r.name for r in adapter.capabilities.regions if not r.writable]
        assert read_only  # the mock has a cartridge domain
        results = run_checks(adapter, lambda _line: None)
        assert [r.outcome for r in results if r.outcome not in ("PASS", LOOK)] == []
        assert all(adapter.reads.get(name) == 1 for name in read_only), adapter.reads
        assert all(adapter.reads[r.name] > 10 for r in adapter.capabilities.regions if r.writable)
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_loss_not_seen_is_a_failure() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        result = wait_for_loss(adapter, 0.2, every=0.05)
        assert result.outcome == "FAIL"
        assert "still answered" in result.detail
    finally:
        adapter.close()
        emuhawk.stop()


def test_command_line_check_writes_a_report(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    emuhawks: list[MockEmuHawk] = []

    def dial_in_then_close() -> None:
        # Find the port the check listens on by trying the default range it was given.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not emuhawks:
            time.sleep(0.05)
        emuhawk = emuhawks[0]
        while time.monotonic() < deadline + 20 and "client.reboot_core" not in emuhawk.calls:
            time.sleep(0.05)
        time.sleep(0.3)
        emuhawk.reconnect = False
        emuhawk.vanish()

    original = BizHawkAdapter.start_listening

    def listening(self: BizHawkAdapter) -> int:
        port = original(self)
        if not emuhawks:
            emuhawks.append(MockEmuHawk(port).start())
        return port

    BizHawkAdapter.start_listening = listening  # type: ignore[method-assign]
    closer = threading.Thread(target=dial_in_then_close)
    closer.start()
    try:
        code = check_bizhawk(0, report, wait=5, close_wait=15)
    finally:
        BizHawkAdapter.start_listening = original  # type: ignore[method-assign]
        closer.join()
        for emuhawk in emuhawks:
            emuhawk.stop()
    text = report.read_text(encoding="utf-8")
    assert code == 0, text
    assert "Done: 14 of 14 checks without a failure." in text
    assert "[FAIL]" not in text


def test_command_line_check_reports_a_missing_emuhawk(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    assert check_bizhawk(0, report, wait=0.2) == 1
    assert "The check stopped: EmuHawk did not connect" in report.read_text(encoding="utf-8")


def test_flag_is_parsed(tmp_path: Path, monkeypatch: object) -> None:
    seen: list[tuple[int, Path]] = []
    from ai_goblin_gamer import cli  # noqa: PLC0415

    def fake(port: int, report: Path) -> int:
        seen.append((port, report))
        return 0

    original = cli.check_bizhawk
    cli.check_bizhawk = fake  # type: ignore[assignment]
    try:
        assert main(["--check-bizhawk", str(tmp_path / "r.txt"), "--port", "45000"]) == 0
    finally:
        cli.check_bizhawk = original
    assert seen == [(45000, tmp_path / "r.txt")]


# --- the demonstration command (T-512e) -------------------------------------------------------


def test_demonstration_command_writes_a_report(tmp_path: Path) -> None:
    from ai_goblin_gamer import cli  # noqa: PLC0415
    from ai_goblin_gamer.player import demonstration  # noqa: PLC0415

    report = tmp_path / "demo.txt"
    emuhawks: list[MockEmuHawk] = []
    seen: list[str] = []
    original_listen = BizHawkAdapter.start_listening
    original_demo = demonstration.demonstrate

    def listening(self: BizHawkAdapter) -> int:
        port = original_listen(self)
        emuhawks.append(MockEmuHawk(port).start())
        return port

    def quick(adapter: BizHawkAdapter, **kwargs: object) -> demonstration.Demonstration:
        # The demonstration itself is tested on the practice game; here, only that the
        # command connects, says each step and writes them down.
        seen.append(adapter.game_id().system)
        say = kwargs["say"]
        steps = tuple(
            demonstration.DemoStep(n, t, demonstration.StepOutcome.DONE, ("fine",))
            for n, t in enumerate(demonstration.TITLES, 1)
        )
        for step in steps:
            say(step.text())  # type: ignore[operator]
        return demonstration.Demonstration(steps)

    BizHawkAdapter.start_listening = listening  # type: ignore[method-assign]
    demonstration.demonstrate = quick  # type: ignore[assignment]
    try:
        code = cli.demonstrate_bizhawk(0, report, wait=5)
    finally:
        BizHawkAdapter.start_listening = original_listen  # type: ignore[method-assign]
        demonstration.demonstrate = original_demo
        for emuhawk in emuhawks:
            emuhawk.stop()
    text = report.read_text(encoding="utf-8")
    assert code == 0, text
    assert seen == ["PRACTICE"]
    assert "7. Replay the passing run" in text
    assert "Done: 7 of 7 steps done." in text


def test_demonstration_command_reports_a_missing_emuhawk(tmp_path: Path) -> None:
    from ai_goblin_gamer import cli  # noqa: PLC0415

    report = tmp_path / "demo.txt"
    assert cli.demonstrate_bizhawk(0, report, wait=0.2) == 1
    assert "The demonstration stopped: EmuHawk did not connect" in report.read_text(
        encoding="utf-8"
    )


def test_demonstration_flag_is_parsed(tmp_path: Path) -> None:
    from ai_goblin_gamer import cli  # noqa: PLC0415

    seen: list[tuple[int, Path]] = []

    def fake(port: int, report: Path) -> int:
        seen.append((port, report))
        return 0

    original = cli.demonstrate_bizhawk
    cli.demonstrate_bizhawk = fake  # type: ignore[assignment]
    try:
        assert main(["--demonstrate", str(tmp_path / "d.txt"), "--port", "45001"]) == 0
    finally:
        cli.demonstrate_bizhawk = original
    assert seen == [(45001, tmp_path / "d.txt")]


def test_a_domain_that_fails_a_full_read_is_named_and_left_out_of_later_checks() -> None:
    adapter = CountingAdapter(port=0, accept_timeout=5, reply_timeout=2)
    broken = {"Bus": (64, range(64)), "Work Bus": (0x2000, range(0x1800, 0x1810))}
    emuhawk = MockEmuHawk(adapter.start_listening(), broken=broken).start()
    try:
        adapter.connect()
        lines: list[str] = []
        results = run_checks(adapter, lines.append)
        assert lines[0].endswith(
            "; EmuHawk lists these but they can't be read, so they're left out: Bus"
        )
        failed = [r for r in results if r.outcome not in ("PASS", LOOK)]
        assert [r.name for r in failed] == ["whole-domain reads [T-113]"]
        assert failed[0].detail.startswith(
            "read 2 domains in full, but these failed (left out of later checks): "
            "Work Bus: reading Work Bus at 0x0 (8192 bytes): "
        )
        assert "the piece at 0x1000 (4096 bytes) failed" in failed[0].detail
        assert adapter.reads["Work Bus"] == 1  # once, in the whole-domain check; never again
        assert adapter.reads["RAM"] > 10
        assert "Bus" not in adapter.reads
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_a_connection_lost_during_the_full_read_is_not_blamed_on_a_domain() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    bridge = FakeBridge(adapter.start_listening(), Behaviour(hang_up={"READ"}), reconnect=False)
    bridge.start()
    try:
        adapter.connect()
        results = run_checks(adapter, lambda _line: None)
        whole = next(r for r in results if r.name == "whole-domain reads [T-113]")
        assert whole.outcome == "FAIL"
        assert "left out" not in whole.detail
        assert "closed the connection" in whole.detail
    finally:
        adapter.close()
        bridge.stop()


def test_left_out_domains_are_forgotten_between_runs() -> None:
    adapter = CountingAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(
        adapter.start_listening(), broken={"Work Bus": (0x2000, range(0x1800, 0x1810))}
    ).start()
    try:
        adapter.connect()
        first = run_checks(adapter, lambda _line: None)
        assert [r.outcome for r in first].count("FAIL") == 1
        emuhawk.broken["Work Bus"] = (0x2000, range(0))  # readable now
        adapter.reads.clear()
        second = run_checks(adapter, lambda _line: None)
        assert [r.outcome for r in second if r.outcome not in ("PASS", LOOK)] == []
        assert adapter.reads["Work Bus"] > 1  # read again in the later checks
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


# --- what doesn't repeat (T-623b) -----------------------------------------------------------


def checked(
    setup: dict[str, object] | None = None, **options: object
) -> tuple[dict[str, CheckResult], list[str], MockEmuHawk]:
    """Every check against a mock EmuHawk with ``options`` (and attributes set from ``setup``)."""
    adapter = CountingAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening(), **options)  # type: ignore[arg-type]
    for name, value in (setup or {}).items():
        setattr(emuhawk, name, value)
    emuhawk.start()
    try:
        adapter.connect()
        lines: list[str] = []
        results = run_checks(adapter, lines.append)
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []
    return {r.name: r for r in results}, lines, emuhawk


REPLAY = "replays repeat [T-623b]"
STATES = "save and load restore [T-115]"


def test_on_a_repeatable_emulator_replays_repeat() -> None:
    results, lines, _ = checked()
    assert results[REPLAY].outcome == "PASS"
    assert results[REPLAY].detail.startswith(
        "3 replays of 30 frames with nothing pressed from one state gave the same memory and "
        "picture, and reading changed nothing; the picture right after loading the state was "
        "the same each time ("
    )
    # Every line but the first says how long its check took.
    assert all(re.search(r" \(\d+\.\d s\)$", line) for line in lines[1:]), lines
    assert not re.search(r" s\)$", lines[0])


def test_bytes_that_change_when_read_are_named() -> None:
    results, _, _ = checked(noisy={"RAM": range(0x10, 0x1A)})
    replay = results[REPLAY]
    assert replay.outcome == "FAIL"
    assert replay.detail.startswith(
        "these bytes changed just from being read: RAM: 10 bytes (0x0010, 0x0011, 0x0012, "
        "0x0013, 0x0014, 0x0015, 0x0016, 0x0017, and 2 more); after 30 frames, replays "
        "differed in RAM: 10 bytes ("
    )
    states = results[STATES]
    assert states.outcome == "FAIL"
    assert states.detail.startswith(
        "loading the state did not bring back the same memory: RAM: 10 bytes (0x0010, "
    )
    failed = sorted(name for name, r in results.items() if r.outcome == "FAIL")
    assert REPLAY in failed
    assert STATES in failed


def test_one_noisy_byte_is_named_alone() -> None:
    results, _, _ = checked(noisy={"RAM": range(0x40, 0x41)})
    assert "RAM: 1 byte (0x0040)" in results[REPLAY].detail


def test_a_picture_not_redrawn_on_loading_is_reported_not_failed() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening(), stale_screen=True).start()
    try:
        adapter.connect()
        adapter.advance_frames(5)
        # What EmuHawk last drew isn't this moment's picture (as after loading a state); only
        # drawing a frame shows the game again.
        emuhawk.shown = bytes(len(emuhawk.shown))
        detail = bizhawk_check._replays(adapter)
    finally:
        adapter.close()
        emuhawk.stop()
    assert "gave the same memory and picture" in detail
    assert detail.endswith(
        "; the picture right after loading the state was not the same each time (EmuHawk "
        "shows the last frame it drew until it draws another)"
    )


@pytest.mark.parametrize(
    ("first", "second", "text"),
    [
        ({"RAM": b"\x00\x01"}, {"RAM": b"\x00\x01"}, ""),
        ({"RAM": b"\x00\x01"}, {"RAM": b"\x00\x02"}, "RAM: 1 byte (0x0001)"),
        (
            {"B": b"\x00", "A": b"\x01\x02"},
            {"B": b"\x01", "A": b"\x00\x00"},
            "A: 2 bytes (0x0000, 0x0001); B: 1 byte (0x0000)",
        ),
        ({"RAM": b"\x00"}, {"RAM": b"\x00\x00"}, "RAM: 1 byte (0x0001)"),
        ({"RAM": b"\x00"}, {}, "RAM: 1 byte (0x0000)"),
        (
            {"RAM": bytes(20)},
            {"RAM": bytes([1] * 20)},
            "RAM: 20 bytes (0x0000, 0x0001, 0x0002, 0x0003, 0x0004, 0x0005, 0x0006, 0x0007, "
            "and 12 more)",
        ),
    ],
)
def test_differing(first: dict[str, bytes], second: dict[str, bytes], text: str) -> None:
    assert differing(first, second) == text


@pytest.mark.parametrize("noisy", [{}, {"RAM": range(0x10, 0x12)}])
def test_the_replay_check_leaves_the_game_where_it_was(noisy: dict[str, range]) -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening(), noisy=noisy).start()
    try:
        adapter.connect()
        adapter.advance_frames(7)
        states = dict(emuhawk.states)
        ram = bytes(emuhawk.game.ram)
        with contextlib.suppress(AssertionError):
            bizhawk_check._replays(adapter)
        assert adapter.current_frame().number == 7
        assert bytes(emuhawk.game.ram) == ram
        assert emuhawk.states == states  # its state was let go, pass or fail
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_a_picture_that_differs_after_the_same_frames_fails() -> None:
    results, _, _ = checked(screen_noise=True)
    replay = results[REPLAY]
    assert replay.outcome == "FAIL"
    assert replay.detail.startswith(
        "the picture after 30 frames differed between replays; the picture right after loading "
        "the state was not the same each time"
    )


def test_replays_are_played_with_nothing_pressed() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        adapter.set_buttons([Button("Right")])  # held before the check
        bizhawk_check._replays(adapter)
        assert not any(emuhawk.pressed.values())
    finally:
        adapter.close()
        emuhawk.stop()


class WrongFrameAfterLoad(BizHawkAdapter):
    """Reports one frame more than the truth once a state has been loaded."""

    loaded = False

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.loaded = True

    def _do_current_frame(self) -> Frame:
        frame = super()._do_current_frame()
        return frame.advance(1) if self.loaded else frame


@pytest.mark.parametrize("wrong", [False, True])
def test_the_save_and_load_check_names_the_frame_and_lets_go(wrong: bool) -> None:
    adapter = (WrongFrameAfterLoad if wrong else BizHawkAdapter)(
        port=0, accept_timeout=5, reply_timeout=2
    )
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        adapter.advance_frames(4)
        states = dict(emuhawk.states)
        if wrong:
            with pytest.raises(
                AssertionError, match=r"^loading the state put the game at frame 5, not 4$"
            ):
                bizhawk_check._states(adapter)
        else:
            bizhawk_check._states(adapter)
        assert emuhawk.states == states  # its state was let go, pass or fail
    finally:
        adapter.close()
        emuhawk.stop()


def test_the_read_check_says_how_large_the_requests_are() -> None:
    # T-623d: one READ carries up to 65536 bytes.
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(
        adapter.start_listening(),
        broken={"Big": (0x18000, range(0)), "Mid": (0x8000, range(0))},
    ).start()
    try:
        adapter.connect()
        lines: list[str] = []
        run_checks(adapter, lines.append)
        (line,) = [x for x in lines if "whole-domain reads" in x]
        assert "PASS" in line
        assert "at most 65536 bytes a request (1 larger than that, read in several)" in line
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


# --- T-624b: fetching only what changed must equal reading in full --------------------------

CHANGED = "changed-memory reads match full reads [T-624b]"


def test_changed_reads_match_full_reads_on_the_mock() -> None:
    results, _, emuhawk = checked()
    assert results[CHANGED].outcome == "PASS"
    assert results[CHANGED].detail.startswith(
        "fetching only what changed gave the same memory as reading in full at 5 moments ("
    )
    assert emuhawk.hashed > 0


def test_the_check_says_which_domains_emuhawk_cant_hash() -> None:
    results, _, _ = checked({"hashing": False})
    assert results[CHANGED].outcome == "PASS"
    assert (
        "at 5 moments; EmuHawk can't hash these, so they are read in full: Cartridge ROM, RAM ("
        in results[CHANGED].detail
    )
    assert [r.outcome for r in results.values() if r.outcome not in ("PASS", LOOK)] == []


def test_a_hash_that_doesnt_follow_the_memory_fails_the_check_naming_the_domain() -> None:
    results, _, _ = checked({"stuck_hash": {"RAM"}})
    assert results[CHANGED].outcome == "FAIL"
    assert results[CHANGED].detail.startswith(
        "fetching only the memory that changed gave different bytes than reading in full; "
        "turn it off until this is fixed: after 5 frames: RAM"
    )


def test_bytes_that_read_differently_each_time_dont_fail_the_changed_reads_check() -> None:
    results, _, _ = checked(noisy={"RAM": range(0x10, 0x14)})
    assert results[CHANGED].outcome == "PASS"


def test_the_changed_reads_check_leaves_the_setting_and_the_game_as_they_were() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        adapter.advance_frames(4)
        for setting in (True, False):
            adapter.use_hashes = setting
            states = len(emuhawk.states)
            bizhawk_check._changed_reads(adapter)
            assert adapter.use_hashes is setting
            assert adapter.current_frame() == Frame(4)
            assert len(emuhawk.states) == states
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_an_adapter_without_hashes_is_said_to_read_in_full() -> None:
    adapter = PracticeAdapter(1)
    adapter.connect()
    assert bizhawk_check._changed_reads(adapter) == (
        "this connection reads memory in full every time"
    )
