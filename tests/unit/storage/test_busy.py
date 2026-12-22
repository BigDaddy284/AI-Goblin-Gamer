"""T-797: a file another program (or another thread of ours) has open for a moment. Windows then
refuses to read, replace or even look at it; that passes, and must not be taken for "gone"."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ai_goblin_gamer.storage.busy import is_there, patiently


def test_a_file_that_is_busy_is_tried_again_until_it_is_free() -> None:
    slept: list[float] = []
    left = [3]

    def work() -> str:
        if left[0]:
            left[0] -= 1
            raise PermissionError("in use")
        return "done"

    assert patiently(work, sleep=slept.append) == "done"
    assert len(slept) == 3


def test_a_file_that_stays_busy_is_an_error_after_about_two_seconds() -> None:
    slept: list[float] = []

    def work() -> None:
        raise PermissionError("in use")

    with pytest.raises(PermissionError, match="in use"):
        patiently(work, sleep=slept.append)
    assert 1.0 <= sum(slept) <= 3.0


def test_any_other_error_is_not_waited_for() -> None:
    slept: list[float] = []

    def work() -> None:
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        patiently(work, sleep=slept.append)
    assert slept == []


def test_a_busy_file_is_there_and_a_missing_one_or_a_folder_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "learning.pt"
    assert is_there(path) is False
    assert is_there(tmp_path) is False
    path.write_bytes(b"x")
    assert is_there(path) is True
    assert is_there(path / "in a file") is False

    def busy(*_args: object, **_options: object) -> os.stat_result:
        raise PermissionError("in use")

    monkeypatch.setattr(os, "stat", busy)
    assert is_there(path) is True
