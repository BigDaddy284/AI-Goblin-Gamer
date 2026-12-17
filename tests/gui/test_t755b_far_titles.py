"""T-755b plan change 3: the Lab tab shows the steps' titles and the challenge the runner uses
with its settings (``run_plan``): with ``far`` (the default) steps 3 and 5 and the rules line of
"get as far as you can without losing a life, no cheats"; with ``far`` False today's."""

from __future__ import annotations

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    CHALLENGE_FAR,
    FAR_TITLES,
    TITLES,
    DemoSettings,
)
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.session_view import rule_lines, step_label, stopped_label
from practice_adapter import PracticeAdapter


def rules_shown(view: LabView) -> list[str]:
    return [view.rules.item(i).text() for i in range(view.rules.count())]


def started(settings: DemoSettings | None) -> tuple[LabView, ByHand]:
    worker = ByHand()
    view = LabView(worker, clock=Clock(), settings=settings)
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # the test stands in for the user
    assert view.start()
    return view, worker


@pytest.mark.parametrize(
    ("settings", "titles", "challenge"),
    [
        (None, FAR_TITLES, CHALLENGE_FAR),
        (DemoSettings(), FAR_TITLES, CHALLENGE_FAR),
        (DemoSettings(far=False), TITLES, CHALLENGE),
    ],
)
def test_the_lab_tab_shows_the_runners_titles_and_challenge(
    qapp: QApplication,
    settings: DemoSettings | None,
    titles: tuple[str, ...],
    challenge: object,
) -> None:
    view = LabView(ByHand(), clock=Clock(), settings=settings)
    assert view.titles == titles
    assert view.challenge == challenge
    assert view.rules_title.text() == f"The rules: {challenge.name}"
    expected = LabView(ByHand(), clock=Clock(), settings=settings)
    expected._show_rules(rule_lines(challenge, None))
    assert rules_shown(view) == rules_shown(expected)
    assert len(rules_shown(view)) == 3


@pytest.mark.parametrize(
    ("settings", "titles"), [(None, FAR_TITLES), (DemoSettings(far=False), TITLES)]
)
def test_the_step_label_follows_the_runners_titles(
    qapp: QApplication, settings: DemoSettings | None, titles: tuple[str, ...]
) -> None:
    view, worker = started(settings)
    job = view.running
    assert job is not None
    assert view.step_label.text() == step_label(0, titles)
    for done in (1, 2, 3, 4):
        job.line.emit(f"{done}. {titles[done - 1]}: done")
        assert view.step_label.text() == step_label(done, titles)
    assert view.step_label.text() == f"Step 5 of 7: {titles[4]}"
    view.stop()
    worker.end()
    job.stopped.emit()
    assert view.step_label.text() == stopped_label(4, titles=titles)
    assert view.step_label.text() == f"Stopped in step 5 of 7: {titles[4]}."


def test_with_far_the_rules_say_get_as_far_as_you_can(qapp: QApplication) -> None:
    view, worker = started(None)
    shown = rules_shown(view)
    assert shown[0].split(" ", 1)[1].startswith("Get as far as you can")
    assert view.rules_title.text() == (
        "The rules: get as far as you can without losing a life, no cheats"
    )
    job = view.running
    assert job is not None
    worker.end()
    job.failed.emit("GoblinError: the link was lost")
    assert view.step_label.text() == stopped_label(0, error=True, titles=FAR_TITLES)
