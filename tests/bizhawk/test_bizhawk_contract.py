"""The adapter contract, run on the real BizHawk adapter against the fake bridge."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from adapter_contract import AdapterContract
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter


class _BizHawkContract(AdapterContract):
    prefixed = True

    @pytest.fixture(autouse=True)
    def _bridges(self) -> Iterator[None]:
        self._made: list[tuple[BizHawkAdapter, FakeBridge]] = []
        yield
        for adapter, bridge in self._made:
            adapter.disconnect()
            adapter._close_sockets()
            bridge.stop()

    def make_adapter(self) -> EmulatorAdapter:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=1)
        bridge = FakeBridge(adapter.start_listening(), Behaviour(prefixed=self.prefixed)).start()
        self._made.append((adapter, bridge))
        return adapter


class TestBizHawkContractPrefixed(_BizHawkContract):
    prefixed = True


class TestBizHawkContractUnprefixed(_BizHawkContract):
    prefixed = False
