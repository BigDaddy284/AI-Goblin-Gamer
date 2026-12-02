"""Emulator adapters: one common interface, one implementation per emulator."""

from ai_goblin_gamer.adapters.base import (
    MAX_SPEED_PERCENT,
    MIN_SPEED_PERCENT,
    EmulatorAdapter,
    FrameWatcher,
    History,
    ScreenImage,
    StateHandle,
    WriteLog,
    WriteRecord,
)

__all__ = [
    "MAX_SPEED_PERCENT",
    "MIN_SPEED_PERCENT",
    "EmulatorAdapter",
    "FrameWatcher",
    "History",
    "ScreenImage",
    "StateHandle",
    "WriteLog",
    "WriteRecord",
]
