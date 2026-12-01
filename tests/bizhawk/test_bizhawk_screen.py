from __future__ import annotations

from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge
from png_encode import encode_png

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script
from ai_goblin_gamer.core import AdapterError, Capability, Frame
from practice_game import SCREEN_HEIGHT, SCREEN_WIDTH

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


@pytest.mark.parametrize("binary_prefixed", [True, False])
@pytest.mark.parametrize("prefixed", [True, False])
def test_capture_matches_game(make_pair: MakePair, prefixed: bool, binary_prefixed: bool) -> None:
    adapter, bridge = make_pair(Behaviour(prefixed=prefixed, binary_prefixed=binary_prefixed))
    assert adapter.capabilities.supports(Capability.SCREEN)
    shot = adapter.screen()
    assert (shot.width, shot.height) == (SCREEN_WIDTH, SCREEN_HEIGHT)
    assert shot.pixels == bridge.game.render()
    assert adapter.current_frame() == Frame(0)  # stream still in step after the image
    assert adapter.screen() == shot


def test_not_a_png(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(screenshot=b"BM this is a bitmap"))
    with pytest.raises(AdapterError):
        adapter.screen()


def test_wrong_kind(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(malformed={"SCREEN"}))
    with pytest.raises(AdapterError):
        adapter.screen()


def test_truncated_screenshot(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(hang_up_mid_screenshot=True))
    with pytest.raises(AdapterError, match="closed"):
        adapter.screen()


def test_corrupt_png(make_pair: MakePair) -> None:
    png = bytearray(encode_png(4, 4, bytes(48)))
    png[-20] ^= 0xFF
    adapter, _ = make_pair(Behaviour(screenshot=bytes(png)))
    with pytest.raises(AdapterError):
        adapter.screen()


def test_lua_sends_screenshot_after_reply() -> None:
    script = bridge_script()
    reply = script.index('reply_ok(id, "PNG")')
    shot = script.index("comm.socketServerScreenShot()")
    assert reply < shot
