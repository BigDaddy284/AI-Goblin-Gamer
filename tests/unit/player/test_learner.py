"""T-764: the learner: what the copies played in, a better policy out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.learner import (
    LR_TRAINED,
    Learner,
    LearnStats,
    Rollout,
    advantages,
    right_sized,
)
from ai_goblin_gamer.player.policy import Policy, PolicyError

COPIES, STEPS = 4, 32


def play(policy: Policy, rng: np.random.Generator, reward_for: int, scale: float = 1.0) -> Rollout:
    """A made-up game: every picture is noise, and one move is the right one every time."""
    shape = (STEPS, COPIES)
    seen = rng.integers(0, 256, (*shape, 12, 84, 84), dtype=np.uint8)
    moves = np.zeros(shape, np.int64)
    log_probs = np.zeros(shape, np.float32)
    values = np.zeros(shape, np.float32)
    for t in range(STEPS):
        moves[t], log_probs[t], values[t] = policy.act(seen[t])
    rewards = (moves == reward_for).astype(np.float32) * scale
    last = rng.integers(0, 256, (COPIES, 12, 84, 84), dtype=np.uint8)
    return Rollout(seen, moves, log_probs, values, rewards, np.zeros(shape, bool), last)


def share(policy: Policy, move: int) -> float:
    rng = np.random.default_rng(99)
    drawn = policy.act(rng.integers(0, 256, (256, 12, 84, 84), dtype=np.uint8))[0]
    return float((drawn == move).mean())


def test_advantages_by_hand() -> None:
    rewards = np.array([[1.0], [0.0], [2.0]], np.float32)
    values = np.array([[0.5], [0.5], [0.5]], np.float32)
    ends = np.array([[False], [True], [False]])
    adv, returns = advantages(
        rewards, values, np.array([1.0], np.float32), ends, gamma=0.5, lam=0.5
    )
    # step 2: 2 + 0.5*1 - 0.5 = 2; step 1 ended there: 0 - 0.5 = -0.5, nothing carried over;
    # step 0: 1 + 0.5*0.5 - 0.5 = 0.75, plus 0.25 * -0.5
    assert adv[:, 0] == pytest.approx([0.625, -0.5, 2.0])
    assert returns[:, 0] == pytest.approx([1.125, 0.0, 2.5])


@pytest.mark.slow
def test_the_policy_learns_which_move_is_rewarded() -> None:
    policy = Policy(2, seed=1)
    learner = Learner(policy, seed=1)
    rng = np.random.default_rng(1)
    stats = [learner.update(play(policy, rng, reward_for=1)) for _ in range(30)]
    assert share(policy, 1) > 0.9
    assert all(isinstance(s, LearnStats) and np.isfinite(s.loss) for s in stats)
    assert learner.updates == 30
    assert stats[-1].entropy < stats[0].entropy


def test_enormous_rewards_do_not_break_the_weights() -> None:
    policy = Policy(3, seed=2)
    learner = Learner(policy, seed=2)
    rng = np.random.default_rng(2)
    for _ in range(2):
        stats = learner.update(play(policy, rng, reward_for=0, scale=1e9))
    assert np.isfinite(stats.loss)
    assert np.isfinite(policy.act(rng.integers(0, 256, (4, 12, 84, 84), dtype=np.uint8))[2]).all()


def test_a_saved_learner_carries_on_exactly_as_it_would_have(tmp_path: Path) -> None:
    # T-786: this holds while the memory of best steps is empty (these rollouts never end a
    # try); the memory is not saved, so after tries end a loaded learner differs from one
    # that went on (see test_the_memory_is_not_kept_in_the_learners_file).
    def trained(stop_and_load: bool) -> np.ndarray:
        policy = Policy(3, seed=5)
        learner = Learner(policy, seed=5)
        rng = np.random.default_rng(5)
        learner.update(play(policy, rng, reward_for=2))
        batch = play(policy, rng, reward_for=2)
        if stop_and_load:
            path = tmp_path / "learning.pt"
            learner.save(path)
            learner = Learner.load(path)
            policy = learner.policy
            assert learner.updates == 1
        learner.update(batch)
        return policy.act(np.full((2, 12, 84, 84), 7, np.uint8), greedy=True)[2]

    assert np.array_equal(trained(False), trained(True))


def test_a_learners_file_also_loads_as_a_policy_to_play_with(tmp_path: Path) -> None:
    policy = Policy(5, seed=6)
    learner = Learner(policy, seed=6)
    path = tmp_path / "learning.pt"
    learner.save(path)
    seen = np.full((3, 12, 84, 84), 9, np.uint8)
    assert np.array_equal(
        Policy.load(path).act(seen, greedy=True)[0], policy.act(seen, greedy=True)[0]
    )


def test_a_policys_own_file_is_not_a_learners(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    Policy(5).save(path)
    with pytest.raises(PolicyError, match="learner"):
        Learner.load(path)


def test_a_rollout_whose_parts_do_not_fit_is_refused() -> None:
    policy = Policy(2)
    good = play(policy, np.random.default_rng(0), reward_for=1)
    with pytest.raises(InvalidValueError, match="rollout"):
        Learner(policy).update(
            Rollout(*(good.observations, good.moves[:-1]), *list(vars(good).values())[2:])
        )
    with pytest.raises(InvalidValueError, match="rollout"):
        Learner(policy).update("rollout")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "settings",
    [
        {"epochs": 0},
        {"minibatches": 0},
        {"lr": 0.0},
        {"gamma": 1.5},
        {"lam": -0.1},
        {"clip": 0.0},
        {"entropy": -1.0},
    ],
)
def test_settings_that_make_no_sense_are_refused(settings: dict[str, float]) -> None:
    with pytest.raises(InvalidValueError):
        Learner(Policy(2), **settings)  # type: ignore[arg-type]


def test_copies_coming_and_going_between_updates_is_fine() -> None:
    policy = Policy(2, seed=3)
    learner = Learner(policy, seed=3)
    rng = np.random.default_rng(3)
    whole = play(policy, rng, reward_for=1)
    fewer = Rollout(
        *(
            part[:, :2] if part.shape[:2] == (STEPS, COPIES) else part[:2]
            for part in vars(whole).values()
        )
    )
    assert np.isfinite(learner.update(whole).loss)
    assert np.isfinite(learner.update(fewer).loss)


def test_a_learner_that_learnt_in_grey_carries_on_in_colour(tmp_path: Path) -> None:
    # T-784: a learner's file from before colour (format 1) loads, keeps its count of
    # updates, and goes on learning from colour pictures.
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(4)
    learner = Learner(Policy(5))
    learner.update(play(learner.policy, rng, 2))
    learner.save(tmp_path / "l.pt")
    content = torch.load(tmp_path / "l.pt", weights_only=True)
    content["format"] = 1
    content["net"]["seeing.0.weight"] = content["net"]["seeing.0.weight"][:, :4].clone()
    first = content["learner"]["optimiser"]["state"][0]
    for name in ("exp_avg", "exp_avg_sq"):
        first[name] = first[name][:, :4].clone()
    torch.save(content, tmp_path / "l.pt")
    again = Learner.load(tmp_path / "l.pt")
    assert again.updates == 1
    assert again.policy.net.seeing[0].in_channels == 12
    later = play(again.policy, rng, 2)
    again.update(later)
    assert again.updates == 2
    assert np.isfinite(again.policy.act(later.last_observations)[2]).all()


def rare_success(policy: Policy, rng: np.random.Generator, move: int) -> tuple[Rollout, int]:
    """Every step is a try of its own; only the first try that took ``move`` was rewarded:
    the rollout, and which step that was (copy 0's)."""
    rollout = play(policy, rng, reward_for=-1)
    hits = np.flatnonzero(rollout.moves[:, 0] == move)
    assert len(hits), "the policy never took the move"
    rewards = np.zeros_like(rollout.rewards)
    rewards[hits[0], 0] = 10.0
    ends = np.ones_like(rollout.ends)
    lucky = Rollout(
        rollout.observations,
        rollout.moves,
        rollout.log_probs,
        rollout.values,
        rewards,
        ends,
        rollout.last_observations,
    )
    return lucky, int(hits[0])


def chance_of(policy: Policy, picture: np.ndarray, move: int) -> float:
    import torch  # noqa: PLC0415

    with torch.no_grad():
        scores, _ = policy.net(torch.from_numpy(picture[None]))
    return float(torch.softmax(scores, -1)[0, move])


def test_a_rare_success_is_taken_up_more_when_it_is_remembered() -> None:
    # T-786: one rewarded try among many; afterwards the copies' tries give nothing. With the
    # memory the policy goes on moving towards that move; without it, it does not.
    found = {}
    for steps in (0, 8):
        policy = Policy(5, seed=11)
        learner = Learner(policy, seed=11, imitation_steps=steps)
        rng = np.random.default_rng(11)
        lucky, at = rare_success(policy, rng, move=3)
        picture = lucky.observations[at, 0]
        learner.update(lucky)
        for _ in range(6):
            learner.update(play(policy, rng, reward_for=-1))
        found[steps] = chance_of(policy, picture, 3)
        if steps:
            assert len(learner.memory) >= 1
    assert found[8] > found[0] + 0.1, found


def test_the_memory_is_not_kept_in_the_learners_file(tmp_path: Path) -> None:
    import torch  # noqa: PLC0415

    policy = Policy(5, seed=2)
    learner = Learner(policy, seed=2)
    learner.update(rare_success(policy, np.random.default_rng(2), move=1)[0])
    assert len(learner.memory) >= 1
    learner.save(tmp_path / "l.pt")
    assert "memory" not in str(torch.load(tmp_path / "l.pt", weights_only=True)["learner"].keys())
    assert len(Learner.load(tmp_path / "l.pt").memory) == 0


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_a_number_of_imitation_steps_that_makes_no_sense_is_refused(steps: object) -> None:
    with pytest.raises(InvalidValueError, match="imitation"):
        Learner(Policy(2), imitation_steps=steps)  # type: ignore[arg-type]


# --- T-798: learning steps of the right size ----------------------------------------------------


@pytest.mark.parametrize(
    ("lr", "moved", "then"),
    [
        (6e-5, 0.03, 4e-5),  # too far: smaller
        (6e-5, 0.02, 6e-5),  # twice the aim, and half of it, are near enough
        (6e-5, 0.01, 6e-5),
        (6e-5, 0.005, 6e-5),
        (6e-5, 0.004, 9e-5),  # hardly at all: larger
        (1e-6, 5.0, 1e-6),  # never below the least
        # nor above the size steps had before: after a long while with no reward at all the
        # first one would move the policy 10 to 20 times further than it did then
        (2e-4, 0.0, 2.5e-4),
        (2.5e-4, 0.0, 2.5e-4),
        (6e-5, float("inf"), 4e-5),
        (6e-5, float("nan"), 4e-5),  # can't be told: the careful way
    ],
)
def test_a_learning_step_is_made_smaller_or_larger_by_how_far_the_last_one_went(
    lr: float, moved: float, then: float
) -> None:
    assert right_sized(lr, moved) == pytest.approx(then)


def test_an_update_says_how_far_it_moved_the_policy_and_sizes_the_next_step() -> None:
    policy = Policy(3, seed=4)
    learner = Learner(policy, seed=4, lr=1e-3)
    rollout = play(policy, np.random.default_rng(4), reward_for=1)
    stats = learner.update(rollout)
    seen = rollout.observations.reshape(-1, 12, 84, 84)
    now = policy.log_chance(seen, rollout.moves.reshape(-1))
    change = now - rollout.log_probs.reshape(-1)
    assert stats.moved == pytest.approx(float(np.mean(np.exp(change) - 1 - change)), rel=1e-3)
    assert stats.moved > 0
    assert learner.lr == pytest.approx(right_sized(1e-3, stats.moved))


def test_a_large_rollout_is_measured_on_some_of_its_moves_and_carries_on_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As with a dozen copies: more moves than are measured. Which ones is part of what is kept.
    monkeypatch.setattr("ai_goblin_gamer.player.learner.SIZED_ON", 50)
    policy = Policy(3, seed=8)
    learner = Learner(policy, seed=8)
    asked: list[int] = []
    real = Policy.log_chance

    def log_chance(self: Policy, pictures: np.ndarray, moves: np.ndarray) -> np.ndarray:
        asked.append(len(moves))
        return real(self, pictures, moves)

    monkeypatch.setattr(Policy, "log_chance", log_chance)
    rng = np.random.default_rng(8)
    learner.update(play(policy, rng, reward_for=1))
    assert asked == [50]
    batch = play(policy, rng, reward_for=1)
    learner.save(tmp_path / "learning.pt")
    again = Learner.load(tmp_path / "learning.pt")
    assert again.update(batch) == learner.update(batch)
    assert again.lr == learner.lr


def test_the_size_of_the_steps_is_kept_with_the_learner(tmp_path: Path) -> None:
    learner = Learner(Policy(2, seed=1), seed=1, lr=7e-5)
    learner.save(tmp_path / "learning.pt")
    assert Learner.load(tmp_path / "learning.pt").lr == pytest.approx(7e-5)


def test_a_new_learner_starts_with_the_largest_steps() -> None:
    # It knows nothing that a large step could undo; from small ones it learnt slower.
    learner = Learner(Policy(2, seed=1), seed=1)
    assert learner.lr == pytest.approx(2.5e-4)
    assert learner.lr > LR_TRAINED


def test_a_learner_kept_before_steps_were_sized_starts_with_small_ones(tmp_path: Path) -> None:
    path = tmp_path / "learning.pt"
    Learner(Policy(2, seed=1), seed=1, lr=2.5e-4).save(path)
    content = torch.load(path, weights_only=True)
    del content["learner"]["sized"]  # as 0.2.0rc13 and before left it
    torch.save(content, path)
    assert Learner.load(path).lr == pytest.approx(LR_TRAINED)
