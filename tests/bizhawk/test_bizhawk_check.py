"""The real-emulator check (T-119), run here against the real Lua script under the mock."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.adapters.bizhawk_check import LOOK, run_checks, wait_for_loss
from ai_goblin_gamer.cli import check_bizhawk, main


def test_every_check_passes_against_the_mock() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening()).start()
    try:
        adapter.connect()
        lines: list[str] = []
        results = run_checks(adapter, lines.append)
        assert [r.outcome for r in results if r.outcome not in ("PASS", LOOK)] == []
        assert len(lines) == len(results) == 11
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
    assert "Done: 12 of 12 checks without a failure." in text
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
            "Work Bus: reading Work Bus at 0x1000 (4096 bytes): "
        )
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
