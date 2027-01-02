"""T-845: the farm's search has the graphics card's help, on engine copies only; pausing frees the
card, and so does the end of practice. The corridor and the card are made up."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from made_card import EngineSpikes, MadeCard
from spike_farm import Copies, farm_of, stop_every_farm, store_of, wait_for
from spike_game import MAP

from ai_goblin_gamer.player.farm import CARD_COPIES, CARD_TURNS, Farm
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.player.scout import LONGER, SECONDS, Scout, Way


@pytest.fixture(autouse=True)
def _every_farm_is_stopped() -> Iterator[None]:
    yield
    stop_every_farm()


def helped(folder: Path, card: MadeCard, **settings: float) -> tuple[Farm, list[Scout]]:
    scouts: list[Scout] = []

    def scout() -> Scout:
        scouts.append(Scout(card, Path("a game")))
        return scouts[-1]

    store = store_of(folder, EngineSpikes())
    farm = farm_of(store, Copies(EngineSpikes), scout=scout, **settings)  # type: ignore[arg-type]
    return farm, scouts


def test_the_farms_search_asks_the_card_and_lets_go_of_it_at_the_end(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    card = MadeCard()
    farm, scouts = helped(tmp_path, card)
    farm.start()
    wait_for(lambda: farm.status().state == "failed" or card.asked.count("beam") >= 3)
    assert farm.status().state != "failed"
    assert len(scouts) == 1
    wait_for(lambda: "The graphics card looked " in caplog.text)
    farm.stop()
    assert card.closed


def test_pausing_frees_the_card_and_it_is_asked_again_after(tmp_path: Path) -> None:
    card = MadeCard()
    card.go_on.clear()
    farm, _ = helped(tmp_path, card, search_seconds=600.0)
    farm.start()
    wait_for(lambda: card.seconds)
    assert not card.stopped
    farm.pause()
    assert card.stopped
    card.go_on.set()
    time.sleep(0.5)  # the copies end the piece they are at
    before = len(card.seconds)
    assert before == 1  # and nothing new is asked of it meanwhile
    farm.resume()
    wait_for(lambda: len(card.seconds) > before)


def test_how_much_of_the_card_is_left_to_the_user_is_passed_on(tmp_path: Path) -> None:
    card = MadeCard()
    # was: by ``rest`` and ``set_rest``, which the practice itself goes by; the user sets how
    # much of the card is used apart from that (T-853)
    farm, _ = helped(tmp_path, card, card_rest=0.5)
    farm.start()
    wait_for(lambda: card.rests)
    assert card.rests[0] == 0.5
    farm.set_card_rest(0.0)
    assert card.left == [0.0]  # the look under way goes by it too
    wait_for(lambda: card.rests[-1] == 0.0)
    farm.set_rest(0.5)
    assert card.left == [0.0]


def test_a_card_that_falls_over_does_not_stop_practice(tmp_path: Path) -> None:
    card = MadeCard(broken="beam")
    farm, scouts = helped(tmp_path, card)
    farm.start()
    wait_for(lambda: scouts and scouts[0].fits is False)
    frames = farm.status().frames
    wait_for(lambda: farm.status().frames > frames)
    assert farm.status().state != "failed"


def test_copies_of_another_kind_have_no_card(tmp_path: Path) -> None:
    def scout() -> Scout:
        raise AssertionError("nobody can use it here")

    copies = Copies()
    farm = farm_of(store_of(tmp_path, copies.kind()), copies, scout=scout)
    farm.start()
    wait_for(lambda: farm._searches >= 1 and farm.status().frames > 0)
    assert farm._scout is None
    assert farm.status().state != "failed"


def test_places_counted_another_way_are_new_to_the_card_again(tmp_path: Path) -> None:
    # T-848: what it was told of a place goes by the place's number
    farm, _ = helped(tmp_path, MadeCard())
    game = EngineSpikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset(at_start=True, idle=0)
    moment = env.moment()
    scout = farm._scout = Scout(MadeCard(), Path("a game"))
    scout.got_to(Way(Reached(moment, 0.0), (0,), new=True), moment)
    farm._new_search([moment], farm._search_known)
    assert scout._seen == {0}
    farm._new_search([moment], (*farm._search_known, 7))
    assert scout._seen == set()
    scout.close()


# --- T-851: where the card plays the game it is asked most of the time, with fewer copies ------


def test_a_few_copies_are_enough_where_the_card_plays_the_game(tmp_path: Path) -> None:
    farm, scouts = helped(tmp_path, MadeCard())
    farm.set_copies(CARD_COPIES + 2)
    farm.start()
    wait_for(lambda: scouts and scouts[0].fits and farm.status().copies == CARD_COPIES)
    farm.set_copies(2)  # the user is at the PC
    wait_for(lambda: farm.status().copies == 2)


def test_all_the_copies_practise_where_the_card_does_not_play_the_game(tmp_path: Path) -> None:
    farm, scouts = helped(tmp_path, MadeCard(broken="beam"))
    farm.set_copies(CARD_COPIES + 2)
    farm.start()
    wait_for(lambda: scouts and scouts[0].fits is False)
    wait_for(lambda: farm.status().copies == CARD_COPIES + 2)


def test_the_search_has_longer_turns_where_the_card_helps_it(tmp_path: Path) -> None:
    farm, scouts = helped(tmp_path, MadeCard(), search_seconds=0.5, learn_seconds=0.5)
    assert farm._turn(True) == farm._turn(False) == 0.5
    farm.start()
    wait_for(lambda: scouts and scouts[0].fits)
    assert farm._turn(True) == 0.5 * CARD_TURNS
    assert farm._turn(False) == 0.5


def test_the_card_looks_on_while_the_learner_has_its_turn(tmp_path: Path) -> None:
    # T-861: it stood idle in the learner's minute, one in every six
    card = MadeCard()
    farm, _ = helped(tmp_path, card, search_seconds=0.5, learn_seconds=77.0)
    farm.start()
    long = SECONDS * LONGER  # no look of the search's own turn has more time than this
    wait_for(lambda: farm.status().state == "failed" or max(card.seconds, default=0.0) > long)
    assert farm.status().state != "failed"
    assert not farm._searching


def test_the_card_looks_on_again_after_a_pause_in_the_learners_turn(tmp_path: Path) -> None:
    card = MadeCard()
    farm, scouts = helped(tmp_path, card, search_seconds=0.5, learn_seconds=600.0)
    long = SECONDS * LONGER
    farm.start()
    wait_for(lambda: any(seconds > long for seconds in card.seconds))
    before = len(card.seconds)
    farm.pause()
    wait_for(lambda: farm.status().state == "paused")
    assert not scouts[0].looking
    farm.resume()
    wait_for(lambda: len(card.seconds) > before)
    assert card.seconds[-1] > long
    assert not farm._searching


def test_the_long_look_has_the_time_that_the_learner_rests_too(tmp_path: Path) -> None:
    card = MadeCard()
    farm, _ = helped(tmp_path, card, search_seconds=0.5, learn_seconds=100.0, rest=0.5)
    farm.start()
    wait_for(lambda: any(seconds > 150 for seconds in card.seconds))
