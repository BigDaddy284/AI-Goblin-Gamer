"""The adapter contract, run on the stable-retro adapter with our own cartridge (T-747b, AC 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from adapter_contract import AdapterContract
from cartridge import needs_retro, write_cartridge

from ai_goblin_gamer.adapters import EmulatorAdapter


@needs_retro
class TestRetroAdapterContract(AdapterContract):
    rom: Path

    @pytest.fixture(autouse=True)
    def _cartridge(self, tmp_path: Path) -> None:
        self.rom = write_cartridge(tmp_path)

    def make_adapter(self) -> EmulatorAdapter:
        from ai_goblin_gamer.adapters.retro import RetroAdapter  # noqa: PLC0415

        return RetroAdapter(self.rom)
