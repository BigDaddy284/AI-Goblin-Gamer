"""Show mode's run strip under the step label (T-616b): the route and the counters."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.run_strip import (
    CANT_COUNT,
    MARKS,
    NO_ROUTE,
    REPLAY,
    StageState,
    Strip,
    strip_text,
)

NO_RUN = "Run strip: no counted run yet"
CHIP_STYLE = {
    StageState.DONE: "color: #2e7d32; border: 1px solid #2e7d32;",
    StageState.CURRENT: "color: white; background: #1565c0; font-weight: bold;",
    StageState.TO_COME: "color: #9e9e9e; border: 1px solid #bdbdbd;",
}
CHIP_PADDING = " border-radius: 3px; padding: 1px 5px;"


class RunStripView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("labRunStrip")
        self.head = QLabel(NO_RUN)
        self.head.setObjectName("labRunStripHead")
        self.route = QLabel()
        self.route.setObjectName("labRunStripRoute")
        self.counters = QLabel()
        self.counters.setObjectName("labRunStripCounters")
        self._chips_row = QHBoxLayout()
        self._chips_row.setContentsMargins(0, 0, 0, 0)
        self._chips_row.setSpacing(3)
        self.chips: list[QLabel] = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.head)
        layout.addWidget(self.route)
        layout.addLayout(self._chips_row)
        layout.addStretch(1)
        layout.addWidget(self.counters)
        self.strip: Strip | None = None

    def show_strip(self, strip: object) -> None:
        """Show this strip instead of the last one."""
        if not isinstance(strip, Strip):
            raise InvalidValueError(f"expected a Strip, got {strip!r}")
        self.strip = strip
        self.head.setText(f"{REPLAY} of {strip.challenge}" if strip.replay else strip.challenge)
        known = strip.progress is not None and bool(strip.stages)
        self.route.setText(f"{strip.progress}:" if known else NO_ROUTE)
        self._show_chips(strip)

        def lost(what: str, count: int | None) -> str:
            return f"{what} lost {CANT_COUNT if count is None else count}"

        self.counters.setText(
            "   ".join(
                (
                    *((lost("Health", strip.health_lost),) if strip.shows_health else ()),
                    lost("lives", strip.lives_lost),
                    f"time {strip.seconds:.1f} s",
                )
            )
        )
        self.setToolTip(strip_text(strip))

    def clear(self) -> None:
        self.strip = None
        self.head.setText(NO_RUN)
        self.route.setText("")
        self.counters.setText("")
        self._show_chips(None)
        self.setToolTip("")

    def _show_chips(self, strip: Strip | None) -> None:
        stages = strip.stages if strip is not None else ()
        while len(self.chips) > len(stages):
            chip = self.chips.pop()
            self._chips_row.removeWidget(chip)
            chip.deleteLater()
        while len(self.chips) < len(stages):
            chip = QLabel()
            self._chips_row.addWidget(chip)
            self.chips.append(chip)
        for chip, stage in zip(self.chips, stages, strict=True):
            chip.setText(f"{MARKS[stage.state]} {stage.value}")
            chip.setObjectName(f"labStage{stage.state.name.title().replace('_', '')}")
            chip.setStyleSheet(CHIP_STYLE[stage.state] + CHIP_PADDING)
            chip.setToolTip(stage.state.value)

    def chip_texts(self) -> list[tuple[str, StageState]]:
        """Each stage chip's text and state, in order (for tests and the eye check)."""
        stages = self.strip.stages if self.strip is not None and self.chips else ()
        return [(c.text(), s.state) for c, s in zip(self.chips, stages, strict=True)]
