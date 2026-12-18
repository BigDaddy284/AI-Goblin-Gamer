"""The lab's job played by hand in GUI tests: a worker that starts nothing (the test sends
the job's signals on the window's thread, as the real worker's arrive), and a fake clock."""

from __future__ import annotations

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Work


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ByHand(LabWorker):
    """Takes the job and starts nothing: the test sends what the job would."""

    def start(
        self, job: LabJob, adapter: EmulatorAdapter, work: Work, *, fast: bool = True
    ) -> bool:
        if self.busy:
            return False
        self.job = job
        self.busy_changed.emit(True)
        return True

    def end(self) -> None:
        self.job = None
        self.busy_changed.emit(False)
