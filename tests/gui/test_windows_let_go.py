"""T-794: the windows a test leaves behind are gone before the next test (``conftest.py``).
The two tests here belong together and run in this order."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QWidget


class Forgotten(QWidget):
    ticks = 0

    def tick(self) -> None:
        Forgotten.ticks += 1


_KEPT: list[Forgotten] = []  # as a test's own names or a signal can keep one


def test_one_a_test_leaves_a_window_and_its_timer(qapp: QApplication) -> None:
    window = Forgotten()
    timer = QTimer(window)
    timer.timeout.connect(window.tick)
    timer.start(1)
    window.show()
    _KEPT.append(window)
    assert window in qapp.topLevelWidgets()


def test_two_the_next_test_finds_neither(qapp: QApplication) -> None:
    assert not [w for w in qapp.topLevelWidgets() if type(w).__name__ == "Forgotten"]
    before = Forgotten.ticks
    QTimer.singleShot(50, qapp.quit)
    qapp.exec()
    assert Forgotten.ticks == before
