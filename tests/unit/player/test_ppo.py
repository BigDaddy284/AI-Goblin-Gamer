"""T-734 Part B: proximal policy optimisation (AC B1 and B2)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.network import Network, log_softmax
from ai_goblin_gamer.player.ppo import PPO, Update, clipped_surrogate, gae

CELLS = 10
START = 4
MOST_STEPS = 50


class Corridor:
    """A corridor of 10 cells, defined here: Left and Right move one cell; the right end
    pays +1 and the left end -1, each ending the episode; at most 50 steps an episode."""

    def __init__(self) -> None:
        self.cell = START
        self.steps = 0
        self.ends: list[str] = []
        self.resets = 0

    def observation(self) -> np.ndarray:
        seen = np.zeros(CELLS)
        seen[self.cell] = 1.0
        return seen

    def reset(self) -> np.ndarray:
        self.cell, self.steps = START, 0
        self.resets += 1
        return self.observation()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.cell += 1 if action == 1 else -1
        self.steps += 1
        if self.cell == CELLS - 1:
            self.ends.append("right")
            return self.observation(), 1.0, True
        if self.cell == 0:
            self.ends.append("left")
            return self.observation(), -1.0, True
        if self.steps >= MOST_STEPS:
            self.ends.append("out of steps")
            return self.observation(), 0.0, True
        return self.observation(), 0.0, False


def corridor_ppo(seed: int, **settings: object) -> tuple[PPO, Corridor]:
    net = Network(CELLS, ("Left", "Right"), seed=seed)
    return PPO(net, seed=seed, **settings), Corridor()  # type: ignore[arg-type]


# --- B1 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_b1_ppo_learns_the_corridor_within_20000_steps(seed: int) -> None:
    ppo, env = corridor_ppo(seed)
    updates = ppo.train(env, 20_000)
    assert ppo.steps == 20_000
    assert env.ends[-10:].count("right") >= 9, env.ends[-10:]
    # an update for each rollout of 1024 steps, the last one shorter
    assert len(updates) == 20
    assert [u.steps for u in updates] == [1024] * 19 + [20_000 - 19 * 1024]
    assert sum(u.episodes for u in updates) == len(env.ends)
    assert updates[-1].mean_return is not None
    assert updates[-1].mean_return > updates[0].mean_return  # type: ignore[operator]


def test_b1_untrained_it_does_not_reach_the_right_end_so_often() -> None:
    """The measure of B1 is not met by chance: an even policy reaches the right end in about
    half of its episodes."""
    ppo, env = corridor_ppo(0)
    ppo.collect(env, 2000)
    rights = env.ends.count("right") / len(env.ends)
    assert rights < 0.7


def test_the_same_seed_gives_the_same_weights() -> None:
    a, env_a = corridor_ppo(3)
    b, env_b = corridor_ppo(3)
    c, env_c = corridor_ppo(4)
    for ppo, env in ((a, env_a), (b, env_b), (c, env_c)):
        ppo.train(env, 1500)
    assert all(np.array_equal(a.network.params[k], b.network.params[k]) for k in a.network.params)
    assert env_a.ends == env_b.ends
    assert not np.array_equal(a.network.params["w0"], c.network.params["w0"])


def test_each_update_says_its_numbers() -> None:
    ppo, env = corridor_ppo(0, rollout=256, minibatch=64, epochs=2)
    told: list[Update] = []
    updates = ppo.train(env, 600, after=told.append)
    assert told == updates
    assert [u.steps for u in updates] == [256, 256, 88]
    for u in updates:
        assert u.entropy > 0
        assert u.value_loss >= 0
        assert np.isfinite(u.policy_loss)
        assert np.isfinite(u.approx_kl)
        assert u.approx_kl >= -1e-12  # (r - 1) - log r is never below 0


def test_training_carries_on_from_where_the_last_rollout_left_the_environment() -> None:
    ppo, env = corridor_ppo(0, rollout=7)
    ppo.collect(env)
    assert env.resets == 1 + len(env.ends)
    cell = env.cell
    ppo.collect(env, 1)
    assert env.cell in (cell - 1, cell + 1, START)  # one more step, or a new episode


def test_stop_ends_training_at_once() -> None:
    ppo, env = corridor_ppo(0, rollout=100)
    updates = ppo.train(env, 1000, stop=lambda: ppo.steps >= 150)
    assert ppo.steps == 150
    assert [u.steps for u in updates] == [100, 50]


# --- B2: by hand ------------------------------------------------------------------------------


def test_b2_gae_on_a_4_step_rollout_by_hand() -> None:
    # gamma 0.5, lambda 0.5; the episode ends with step 1
    advantages, returns = gae(
        [1.0, 0.0, 2.0, -1.0],
        [0.5, 1.0, 0.0, 2.0],
        [False, True, False, False],
        4.0,
        gamma=0.5,
        lam=0.5,
    )
    # t=3: delta = -1 + 0.5*4 - 2 = -1;                      A3 = -1
    # t=2: delta = 2 + 0.5*2 - 0 = 3;                         A2 = 3 + 0.25*(-1) = 2.75
    # t=1: the episode ended: delta = 0 + 0 - 1 = -1;         A1 = -1
    # t=0: delta = 1 + 0.5*1 - 0.5 = 1;                       A0 = 1 + 0.25*(-1) = 0.75
    assert advantages.tolist() == [0.75, -1.0, 2.75, -1.0]
    assert returns.tolist() == [1.25, 0.0, 2.75, 1.0]


def test_b2_gae_with_lambda_one_and_zero() -> None:
    args = ([1.0, 0.0, 2.0, -1.0], [0.5, 1.0, 0.0, 2.0], [False, True, False, False], 4.0)
    one, _ = gae(*args, gamma=0.5, lam=1.0)
    zero, _ = gae(*args, gamma=0.5, lam=0.0)
    assert one.tolist() == [0.5, -1.0, 2.5, -1.0]  # A2 = 3 + 0.5*(-1); A0 = 1 + 0.5*(-1)
    assert zero.tolist() == [1.0, -1.0, 3.0, -1.0]  # each step's own delta
    with pytest.raises(InvalidValueError, match="same length"):
        gae([1.0], [1.0, 2.0], [False], 0.0, gamma=0.5, lam=0.5)


def test_b2_the_clipped_objective_and_its_gradient_by_hand() -> None:
    ratios = [0.5, 1.0, 1.5, 1.1, 0.5, 1.5]
    advantages = [1.0, -1.0, 1.0, -1.0, -1.0, -1.0]
    objective, gradient = clipped_surrogate(ratios, advantages, 0.2)
    # min(r A, clip(r, 0.8, 1.2) A):
    #   0.5,  1: min(0.5, 0.8) = 0.5, unclipped: gradient A = 1
    #   1.0, -1: min(-1, -1) = -1, inside the range: gradient -1
    #   1.5,  1: min(1.5, 1.2) = 1.2, clipped: gradient 0
    #   1.1, -1: min(-1.1, -1.1) = -1.1, inside: gradient -1
    #   0.5, -1: min(-0.5, -0.8) = -0.8, clipped: gradient 0
    #   1.5, -1: min(-1.5, -1.2) = -1.5, unclipped: gradient -1
    assert objective.tolist() == pytest.approx([0.5, -1.0, 1.2, -1.1, -0.8, -1.5])
    assert gradient.tolist() == [1.0, -1.0, 0.0, -1.0, 0.0, -1.0]


def reference_loss(
    ppo: PPO,
    obs: np.ndarray,
    actions: np.ndarray,
    old: np.ndarray,
    adv: np.ndarray,
    ret: np.ndarray,
) -> float:
    """PPO's loss, written out again here from its definition."""
    logits, values = ppo.network.forward(obs)
    log_all = log_softmax(logits)
    r = np.exp(log_all[np.arange(len(actions)), actions] - old)
    surrogate = np.minimum(r * adv, np.clip(r, 1 - ppo.clip, 1 + ppo.clip) * adv)
    entropy = -(np.exp(log_all) * log_all).sum(axis=1)
    return float(
        -surrogate.mean()
        + ppo.value_coef * np.mean((values - ret) ** 2)
        - ppo.entropy_coef * entropy.mean()
    )


def test_b2_the_loss_gradient_matches_central_differences_with_clipping_in_play() -> None:
    rng = np.random.default_rng(5)
    net = Network(6, 4, hidden=(5,), seed=2)
    for name in net.params:
        net.params[name] = rng.normal(0.0, 0.7, net.params[name].shape)
    ppo = PPO(net, seed=0, clip=0.2, entropy_coef=0.05)
    obs = rng.normal(0.0, 1.0, (8, 6))
    actions = rng.integers(0, 4, 8)
    logits, _ = net.forward(obs)
    now = log_softmax(logits)[np.arange(8), actions]
    # old policies that make some ratios fall well outside 0.8 to 1.2, both ways
    old = now - np.array([0.6, -0.6, 0.05, -0.05, 0.9, -0.9, 0.0, 0.1])
    adv = np.array([1.0, -1.0, 0.5, -0.5, -1.0, 1.0, 2.0, -2.0])
    ret = rng.normal(0.0, 1.0, 8)
    numbers, grads = ppo.gradients(obs, actions, old, adv, ret)
    assert numbers[0] == pytest.approx(
        -np.minimum(np.exp(now - old) * adv, np.clip(np.exp(now - old), 0.8, 1.2) * adv).mean()
    )
    clipped = np.abs(np.exp(now - old) - 1) > 0.2
    assert clipped.sum() >= 4  # the clip matters to this check
    eps = 1e-6
    for name, weights in net.params.items():
        for index in np.ndindex(weights.shape):
            keep = weights[index]
            weights[index] = keep + eps
            up = reference_loss(ppo, obs, actions, old, adv, ret)
            weights[index] = keep - eps
            down = reference_loss(ppo, obs, actions, old, adv, ret)
            weights[index] = keep
            numeric = (up - down) / (2 * eps)
            assert grads[name][index] == pytest.approx(numeric, rel=1e-5, abs=1e-8), name


@pytest.mark.parametrize(
    "settings",
    [
        {"gamma": 1.5},
        {"lam": -0.1},
        {"clip": "0.2"},
        {"epochs": 0},
        {"minibatch": 2.5},
        {"rollout": True},
        {"value_coef": -1.0},
        {"seed": "0"},
    ],
)
def test_bad_settings_are_refused(settings: dict[str, object]) -> None:
    kwargs: dict[str, object] = {"seed": 0, **settings}
    with pytest.raises(InvalidValueError):
        PPO(Network(2, 2, seed=0), **kwargs)  # type: ignore[arg-type]


def test_a_network_is_needed() -> None:
    with pytest.raises(InvalidValueError, match="Network"):
        PPO("net", seed=0)  # type: ignore[arg-type]
