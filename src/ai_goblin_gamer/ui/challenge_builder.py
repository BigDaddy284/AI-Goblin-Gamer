"""Setting a challenge: a finish and rules, only what the lab can check (DESIGN.md §3.5, §6)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.challenges import Better, Challenge, Finish, Rule, RuleKind, Way
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.challenge_options import (
    DEFAULT_FRAMES,
    RULE_TEXT,
    ChallengeOptions,
    Pick,
)
from ai_goblin_gamer.understanding import Notebook

NO_NOTEBOOK = "Connect a game and let the lab look at it: a challenge is set from what it knows."
SET = "Set challenge"
NOTHING = "(nothing)"
MAX_FRAMES = 10_000_000
# "No cheats" is a fixed rule, not a choice: a label, never a tick box (T-703, CLAUDE.md §6).
# "Locked:" in place of a padlock, which the fonts of CI's Windows machines can't draw.
NO_CHEATS_TEXT = (
    "Locked: No cheats: always part of every challenge. A run with a cheat on, or anything "
    "written to the game's memory, can never pass."
)


def _combo(name: str, picks: tuple[Pick, ...] = ()) -> QComboBox:
    box = QComboBox()
    box.setObjectName(name)
    for pick in picks:
        box.addItem(pick.name, pick.subject)
    return box


def _frames(name: str, kind: RuleKind) -> QSpinBox:
    spin = QSpinBox()
    spin.setObjectName(name)
    spin.setRange(1, MAX_FRAMES)
    spin.setValue(DEFAULT_FRAMES[kind])
    spin.setSuffix(" frames")
    return spin


class ChallengeBuilder(QWidget):
    """The form: a name, a finish, rules with their own choices, and Set challenge."""

    def __init__(self, on_set: Callable[[Challenge], None] | None = None) -> None:
        super().__init__()
        if on_set is not None and not callable(on_set):
            raise InvalidValueError("on_set must be a function that takes the Challenge")
        self.on_set = on_set
        self.options: ChallengeOptions | None = None
        self.challenge: Challenge | None = None
        self.rule_boxes: dict[RuleKind, QCheckBox] = {}
        self.reasons: dict[RuleKind, QLabel] = {}  # why a rule can't be chosen yet
        self.choices: dict[RuleKind, QWidget] = {}  # a rule's own choices

        self.message = QLabel(NO_NOTEBOOK)
        self.message.setObjectName("placeholder")
        self.message.setWordWrap(True)
        self.form = QWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.form)
        self._build_form()
        self.show_notebook(None)

    # --- the form -----------------------------------------------------------------------------

    def _build_choices(self) -> None:
        """Each rule's own choices."""
        self.time_limit = _frames("timeLimit", RuleKind.TIME_LIMIT)
        self.idle_frames = _frames("idleFrames", RuleKind.FOR_REAL)
        self.setting = _combo("setting")
        self.setting_value = _combo("settingValue")
        self.setting.currentIndexChanged.connect(lambda *_: self._fill_setting_values())
        self.hit_kind = _combo("hitKind")
        self.hit_values = QListWidget()
        self.hit_values.setObjectName("hitValues")
        self.hit_values.setMaximumHeight(70)
        self.hit_kind.currentIndexChanged.connect(lambda *_: self._fill_hit_values())
        self.measure = _combo("measure")
        self.moment = _combo("moment")
        self.better = QComboBox()
        self.better.setObjectName("better")
        for better in Better:
            self.better.addItem(better.value, better)
        self.apart_from = _combo("apartFrom")

    def _build_form(self) -> None:
        self.name = QLineEdit("My challenge")
        self.name.setObjectName("challengeName")
        self.finish = QComboBox()
        self.finish.setObjectName("finish")
        self._build_choices()
        self.no_cheats = QLabel(NO_CHEATS_TEXT)
        self.no_cheats.setObjectName("noCheats")
        self.no_cheats.setWordWrap(True)
        self.set_button = QPushButton(SET)
        self.set_button.setObjectName("setChallenge")
        self.set_button.clicked.connect(self.set_challenge)
        self.problem = QLabel("")
        self.problem.setObjectName("challengeProblem")
        self.problem.setWordWrap(True)
        self.summary = QListWidget()
        self.summary.setObjectName("challengeSummary")

        grid = QGridLayout()
        grid.addWidget(QLabel("Name"), 0, 0)
        grid.addWidget(self.name, 0, 1)
        grid.addWidget(QLabel("Finish"), 1, 0)
        grid.addWidget(self.finish, 1, 1)
        extras: dict[RuleKind, list[QWidget]] = {
            RuleKind.TIME_LIMIT: [self.time_limit],
            RuleKind.SETTING: [self.setting, self.setting_value],
            RuleKind.ONLY_HITS: [self.hit_kind, self.hit_values],
            RuleKind.WAY: [self.measure, self.moment, self.better, self.apart_from],
            RuleKind.FOR_REAL: [self.idle_frames],
        }
        row = 2
        for kind in RuleKind:
            if kind is not RuleKind.NO_CHEATS:
                row = self._add_rule(grid, row, kind, extras.get(kind, []))
        grid.addWidget(self.no_cheats, row, 0, 1, 2)
        form = QVBoxLayout(self.form)
        form.setContentsMargins(0, 0, 0, 0)
        form.addLayout(grid)
        form.addWidget(self.set_button, alignment=Qt.AlignmentFlag.AlignLeft)
        form.addWidget(self.problem)
        form.addWidget(self.summary)

    def _add_rule(self, grid: QGridLayout, row: int, kind: RuleKind, extras: list[QWidget]) -> int:
        """A rule's switch, why it can't be chosen yet, and its own choices; the next row."""
        box = QCheckBox(RULE_TEXT[kind])
        box.setObjectName(f"rule:{kind.name}")
        self.rule_boxes[kind] = box
        grid.addWidget(box, row, 0, 1, 2)
        reason = QLabel("")
        reason.setObjectName(f"reason:{kind.name}")
        reason.setStyleSheet("color: #757575; margin-left: 24px;")
        reason.setWordWrap(True)
        self.reasons[kind] = reason
        grid.addWidget(reason, row + 1, 0, 1, 2)
        row += 2
        if extras:
            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(24, 0, 0, 0)
            for widget in extras:
                line.addWidget(widget)
            grid.addWidget(holder, row, 0, 1, 2)
            holder.setEnabled(False)  # until the rule is chosen
            box.toggled.connect(holder.setEnabled)
            self.choices[kind] = holder
            row += 1
        return row

    def show_notebook(self, notebook: Notebook | None) -> None:
        """Offer what the lab can check in this notebook (None: nothing yet)."""
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        self.options = ChallengeOptions(notebook) if notebook is not None else None
        self.challenge = None
        self.problem.setText("")
        self.summary.clear()
        self.message.setVisible(notebook is None)
        self.form.setVisible(notebook is not None)
        if self.options is not None:
            self._fill(self.options)

    def _fill(self, options: ChallengeOptions) -> None:
        self.finish.clear()
        model = self.finish.model()
        assert isinstance(model, QStandardItemModel)
        for finish, option in options.finishes().items():
            self.finish.addItem(option.label, finish)
            item = model.item(self.finish.count() - 1)
            item.setEnabled(option.offered)
            item.setToolTip(option.reason)
        first = next((i for i in range(self.finish.count()) if model.item(i).isEnabled()), -1)
        self.finish.setCurrentIndex(first)
        for kind, option in options.rules().items():
            box = self.rule_boxes[kind]
            box.setChecked(False)
            box.setEnabled(option.offered)
            box.setToolTip(option.reason)
            self.reasons[kind].setText(f"Not yet: {option.reason}" if option.reason else "")
            self.reasons[kind].setVisible(bool(option.reason))
        choosers = ((self.setting, options.settings()), (self.hit_kind, options.hit_kinds()))
        for chooser, picks in choosers:
            chooser.clear()
            for pick in picks:
                chooser.addItem(pick.name, pick)
        measures = options.measures()
        self.measure.clear()
        self.apart_from.clear()
        self.moment.clear()
        self.apart_from.addItem(NOTHING, None)
        for pick in measures:
            self.measure.addItem(pick.name, pick.subject)
            self.apart_from.addItem(f"apart from {pick.name}", pick.subject)
            self.moment.addItem(f"each time {pick.name} goes up", pick.subject)
        for pick in options.buttons():
            self.moment.addItem(f"each time {pick.name}", pick.subject)
        self._fill_setting_values()
        self._fill_hit_values()

    def _fill_setting_values(self) -> None:
        self.setting_value.clear()
        pick = self.setting.currentData()
        if isinstance(pick, Pick):
            for value in pick.values:
                self.setting_value.addItem(str(value), value)

    def _fill_hit_values(self) -> None:
        self.hit_values.clear()
        pick = self.hit_kind.currentData()
        if isinstance(pick, Pick):
            for value in pick.values:
                item = QListWidgetItem(f"allowed while it is {value}")
                item.setData(Qt.ItemDataRole.UserRole, value)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.hit_values.addItem(item)

    # --- setting the challenge ------------------------------------------------------------

    def _rule(self, kind: RuleKind) -> Rule:
        if kind is RuleKind.TIME_LIMIT:
            return Rule(kind, self.time_limit.value())
        if kind is RuleKind.FOR_REAL:
            return Rule(kind, self.idle_frames.value())
        if kind is RuleKind.SETTING:
            pick = self.setting.currentData()
            value = self.setting_value.currentData()
            return Rule(kind, setting=pick.subject if isinstance(pick, Pick) else None, value=value)
        if kind is RuleKind.ONLY_HITS:
            pick = self.hit_kind.currentData()
            allowed = tuple(
                int(item.data(Qt.ItemDataRole.UserRole))
                for i in range(self.hit_values.count())
                if (item := self.hit_values.item(i)) is not None
                and item.checkState() == Qt.CheckState.Checked
            )
            subject = pick.subject if isinstance(pick, Pick) else None
            return Rule(kind, hits=subject, allowed=allowed)
        if kind is RuleKind.WAY:
            way = Way(
                str(self.measure.currentData() or ""),
                str(self.moment.currentData() or ""),
                self.better.currentData(),
                self.apart_from.currentData(),
            )
            return Rule(kind, way=way)
        return Rule(kind)

    def build(self) -> Challenge:
        """The challenge the form describes; InvalidValueError says what is wrong."""
        if self.options is None:
            raise InvalidValueError("there is nothing to set a challenge from yet")
        finish = self.finish.currentData()
        if not isinstance(finish, Finish):
            raise InvalidValueError("the lab can't tell when any finish happens yet")
        rules = tuple(self._rule(k) for k, box in self.rule_boxes.items() if box.isChecked())
        return Challenge(self.name.text().strip(), finish, rules)

    def set_challenge(self) -> Challenge | None:
        """Build the challenge, show it with each part's need, and tell on_set."""
        self.summary.clear()
        try:
            challenge = self.build()
        except InvalidValueError as error:
            self.challenge = None
            self.problem.setText(f"Can't set this challenge: {error}.")
            return None
        assert self.options is not None
        self.challenge = challenge
        self.problem.setText(f"Set: {challenge.name}")
        for part in self.options.describe(challenge):
            mark = "✓" if part.met else "✗ can't be judged yet:"
            self.summary.addItem(f"{part.text}  {mark} {part.reason}")
        if self.on_set is not None:
            self.on_set(challenge)
        return challenge

    def summary_lines(self) -> tuple[str, ...]:
        return tuple(
            item.text()
            for i in range(self.summary.count())
            if (item := self.summary.item(i)) is not None
        )
