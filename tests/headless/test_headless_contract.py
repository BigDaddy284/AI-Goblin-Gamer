"""The adapter contract, run on the headless adapter with our own cartridge (T-747, AC 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from adapter_contract import AdapterContract
from cartridge import needs_headless, write_cartridge

from ai_goblin_gamer.adapters import EmulatorAdapter


@needs_headless
class TestHeadlessAdapterContract(AdapterContract):
    rom: Path

    @pytest.fixture(autouse=True)
    def _cartridge(self, tmp_path: Path) -> None:
        self.rom = write_cartridge(tmp_path)

    def make_adapter(self) -> EmulatorAdapter:
        from ai_goblin_gamer.adapters.headless import HeadlessAdapter  # noqa: PLC0415

        return HeadlessAdapter(self.rom)
