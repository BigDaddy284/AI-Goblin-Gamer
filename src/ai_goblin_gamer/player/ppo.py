"""Proximal policy optimisation for the player's network (T-734 Part B, A-031).

PPO plays ``rollout`` action steps in an environment with the network's current policy
(actions drawn from it), works out how much better than expected each step turned out with
GAE(λ), normalises those advantages, and then moves the network ``epochs`` times over the
steps, in shuffled minibatches, with the clipped surrogate objective: a step's new policy may
not move the chance of the action taken by more than ``clip`` from the old one before the
objective stops rewarding it. The value head learns the returns at the same time, and a little
entropy keeps the policy from settling too soon.

Everything drawn (actions, the shuffles) comes from ``numpy.random.default_rng(seed)``, so the
same seed on the same machine gives the same weights. Nothing here knows anything about a
game: an environment is anything with ``reset() -> observation`` and
``step(action) -> (observation, reward, done)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.network import Array, Network, log_softmax, softmax


class Environment(Protocol):
    def reset(self) -> npt.ArrayLike: ...

    def step(self, action: int) -> tuple[npt.ArrayLike, float, bool]: ...


@dataclass(frozen=True, slots=True)
class Update:
    """What one PPO update did, in numbers."""

    steps: int  # action steps collected for it
    episodes: int  # episodes that ended during its collection
    mean_return: float | None  # of the episodes that ended (None if none did)
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float


@dataclass(frozen=True, slots=True)
class Rollout:
    observations: Array  # steps x inputs
    actions: npt.NDArray[np.int64]
    log_probs: Array  # of each action taken, under the policy that took it
    values: Array
    rewards: Array
    dones: npt.NDArray[np.bool_]  # the episode ended with this step
    last_value: float  # the value of the observation after the last step
    returns: tuple[float, ...]  # of the episodes that ended during it


def gae(
    rewards: npt.ArrayLike,
    values: npt.ArrayLike,
    dones: npt.ArrayLike,
    last_value: float,
    *,
    gamma: float,
    lam: float,
) -> tuple[Array, Array]:
    """Advantages by GAE(λ), and the returns the value head learns (advantage + value).

    ``dones[t]`` is True when the episode ended with step ``t``: nothing after it is counted
    for it. ``last_value`` is the value of the moment after the last step."""
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(dones, dtype=bool)
    if not (r.shape == v.shape == d.shape) or r.ndim != 1:
        raise InvalidValueError("rewards, values and dones must be lists of the same length")
    advantages = np.zeros_like(r)
    running = 0.0
    for t in range(len(r) - 1, -1, -1):
        going_on = 0.0 if d[t] else 1.0
        following = last_value if t == len(r) - 1 else v[t + 1]
        delta = r[t] + gamma * following * going_on - v[t]
        running = delta + gamma * lam * going_on * running
        advantages[t] = running
    return advantages, advantages + v


def clipped_surrogate(
    ratios: npt.ArrayLike, advantages: npt.ArrayLike, clip: float
) -> tuple[Array, Array]:
    """PPO's clipped objective for each step, min(r A, clip(r, 1-ε, 1+ε) A), and its gradient
    with respect to r (A where the unclipped term is the smaller, else 0)."""
    r = np.asarray(ratios, dtype=np.float64)
    a = np.asarray(advantages, dtype=np.float64)
    plain = r * a
    clipped = np.clip(r, 1.0 - clip, 1.0 + clip) * a
    objective = np.minimum(plain, clipped)
    gradient = np.where(plain <= clipped, a, 0.0)
    return objective, gradient


def _number(value: object, what: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise InvalidValueError(f"{what} must be a number from {low} to {high}, got {value!r}")
    return float(value)


def _whole(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{what} must be a whole number of at least 1, got {value!r}")
    return value


class PPO:
    """Trains ``network`` by PPO on an environment, one rollout at a time."""

    def __init__(  # noqa: PLR0913 - PPO's usual settings, each a keyword
        self,
        network: Network,
        *,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip: float = 0.2,
        epochs: int = 4,
        minibatch: int = 128,
        rollout: int = 1024,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        seed: int,
    ) -> None:
        if not isinstance(network, Network):
            raise InvalidValueError(f"expected a Network, got {network!r}")
        self.network = network
        self.gamma = _number(gamma, "gamma", 0.0, 1.0)
        self.lam = _number(lam, "lam", 0.0, 1.0)
        self.clip = _number(clip, "clip", 0.0, 1.0)
        self.epochs = _whole(epochs, "epochs")
        self.minibatch = _whole(minibatch, "minibatch")
        self.rollout = _whole(rollout, "rollout")
        self.value_coef = _number(value_coef, "value_coef", 0.0, 1e6)
        self.entropy_coef = _number(entropy_coef, "entropy_coef", 0.0, 1e6)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InvalidValueError(f"seed must be a whole number, got {seed!r}")
        self.rng = np.random.default_rng(seed)
        self._obs: Array | None = None  # where the environment is now, between rollouts
        self._episode = 0.0  # the reward of the episode under way so far
        self.steps = 0  # action steps played in all

    def act(self, observation: npt.ArrayLike) -> tuple[int, float, float]:
        """An action drawn from the policy, its log-probability and the moment's value."""
        logits, values = self.network.forward(observation)
        probs = softmax(logits)[0]
        action = int(np.searchsorted(np.cumsum(probs), self.rng.random() * probs.sum()))
        action = min(action, len(probs) - 1)
        return action, float(log_softmax(logits)[0, action]), float(values[0])

    def collect(
        self,
        env: Environment,
        steps: int | None = None,
        *,
        stop: Callable[[], bool] | None = None,
    ) -> Rollout:
        """Play ``steps`` action steps (``rollout`` when None) and keep what happened. The
        environment carries on from where the last rollout left it. ``stop``, when given, is
        asked after each step whether to stop the rollout there."""
        count = self.rollout if steps is None else _whole(steps, "steps")
        if self._obs is None:
            self._obs = _vector(env.reset())
        observations, actions, log_probs, values, rewards, dones = [], [], [], [], [], []
        returns: list[float] = []
        for _ in range(count):
            obs = self._obs
            action, log_prob, value = self.act(obs)
            after, reward, done = env.step(action)
            observations.append(obs)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(float(reward))
            dones.append(bool(done))
            self._episode += float(reward)
            self.steps += 1
            if done:
                returns.append(self._episode)
                self._episode = 0.0
                self._obs = _vector(env.reset())
            else:
                self._obs = _vector(after)
            if stop is not None and stop():
                break
        _, last = self.network.forward(self._obs)
        return Rollout(
            np.stack(observations),
            np.asarray(actions, dtype=np.int64),
            np.asarray(log_probs),
            np.asarray(values),
            np.asarray(rewards),
            np.asarray(dones, dtype=bool),
            float(last[0]),
            tuple(returns),
        )

    def update(self, rollout: Rollout) -> Update:
        """Advantages by GAE(λ), normalised, then ``epochs`` passes of clipped-objective
        steps over shuffled minibatches."""
        advantages, returns = gae(
            rollout.rewards,
            rollout.values,
            rollout.dones,
            rollout.last_value,
            gamma=self.gamma,
            lam=self.lam,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        size = len(rollout.actions)
        sums = np.zeros(4)  # policy loss, value loss, entropy, approximate KL
        batches = 0
        for _ in range(self.epochs):
            order = self.rng.permutation(size)
            for start in range(0, size, self.minibatch):
                chosen = order[start : start + self.minibatch]
                sums += self._learn(rollout, chosen, advantages[chosen], returns[chosen])
                batches += 1
        policy_loss, value_loss, entropy, kl = sums / max(batches, 1)
        return Update(
            size,
            len(rollout.returns),
            float(np.mean(rollout.returns)) if rollout.returns else None,
            float(policy_loss),
            float(value_loss),
            float(entropy),
            float(kl),
        )

    def _learn(
        self,
        rollout: Rollout,
        chosen: npt.NDArray[np.int64],
        advantages: Array,
        returns: Array,
    ) -> Array:
        """One minibatch's step: the loss's gradient, then Adam."""
        numbers, grads = self.gradients(
            rollout.observations[chosen],
            rollout.actions[chosen],
            rollout.log_probs[chosen],
            advantages,
            returns,
        )
        self.network.step(grads)
        return numbers

    def gradients(
        self,
        observations: Array,
        actions: npt.NDArray[np.int64],
        old_log_probs: Array,
        advantages: Array,
        returns: Array,
    ) -> tuple[Array, dict[str, Array]]:
        """PPO's loss on a minibatch and every weight's gradient of it, worked out by hand:
        loss = -mean(clipped objective) + value_coef mean((V - R)^2) - entropy_coef mean(H).
        The numbers are (policy loss, value loss, entropy, approximate KL)."""
        n = len(actions)
        logits, values = self.network.forward(observations)
        log_all = log_softmax(logits)
        probs = np.exp(log_all)
        rows = np.arange(n)
        log_new = log_all[rows, actions]
        ratios = np.exp(log_new - old_log_probs)
        objective, d_ratio = clipped_surrogate(ratios, advantages, self.clip)
        entropy = -(probs * log_all).sum(axis=1)
        d_log_new = -d_ratio * ratios / n  # d loss / d log pi(a)
        one_hot = np.zeros_like(logits)
        one_hot[rows, actions] = 1.0
        d_logits = d_log_new[:, None] * (one_hot - probs)
        # dH/dz_j = -p_j (log p_j + H), and the loss has -entropy_coef mean(H)
        d_logits += (self.entropy_coef / n) * probs * (log_all + entropy[:, None])
        d_values = self.value_coef * 2.0 * (values - returns) / n
        grads = self.network.backward(d_logits, d_values)
        kl = (ratios - 1.0) - (log_new - old_log_probs)
        numbers = np.array(
            [
                -float(objective.mean()),
                float(np.mean((values - returns) ** 2)),
                float(entropy.mean()),
                float(kl.mean()),
            ]
        )
        return numbers, grads

    def train(
        self,
        env: Environment,
        steps: int,
        *,
        stop: Callable[[], bool] | None = None,
        after: Callable[[Update], object] | None = None,
    ) -> list[Update]:
        """Collect and update until ``steps`` action steps are played (the last rollout as
        long as what is left). ``after`` is told each update; ``stop`` is asked after each
        step and ends training at once (the steps played so far are still learned from)."""
        left = _whole(steps, "steps")
        updates = []
        while left > 0:
            rollout = self.collect(env, min(self.rollout, left), stop=stop)
            left -= len(rollout.actions)
            update = self.update(rollout)
            updates.append(update)
            if after is not None:
                after(update)
            if stop is not None and stop():
                break
        return updates


def _vector(observation: npt.ArrayLike) -> Array:
    vector = np.asarray(observation, dtype=np.float64)
    if vector.ndim != 1:
        raise InvalidValueError("an observation must be a flat list of numbers")
    return vector
