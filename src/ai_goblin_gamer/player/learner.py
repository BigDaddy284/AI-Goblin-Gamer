"""The learner (T-764): what the copies of the game played goes in, a better policy comes out.

Proximal policy optimisation, as in the trial of 19 December 2026: the rewards of a rollout
are scaled by the running spread of the returns, each step's advantage is worked out with
GAE, and the policy is moved ``epochs`` times over the steps in shuffled minibatches, with
the chance of the move taken held within ``clip`` of what it was. After that the policy is
also moved towards the remembered steps that turned out better than it expected (T-786,
``player.self_imitation``). Nothing here knows anything about a game.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# Before torch is loaded, as in player.policy (T-790).
os.environ.setdefault("KMP_BLOCKTIME", "0")

import torch
from torch import nn

from ai_goblin_gamer.core import GoblinError, InvalidValueError
from ai_goblin_gamer.player.policy import LAYERS, SIDE, Policy, PolicyError, read_file
from ai_goblin_gamer.player.self_imitation import Memory
from ai_goblin_gamer.player.ways import Ways

__all__ = [
    "LR_TRAINED",
    "STEP_AIM",
    "LearnStats",
    "Learner",
    "Rollout",
    "advantages",
    "right_sized",
]

Floats = npt.NDArray[np.float32]
REWARD_MOST = 10.0  # a scaled reward is held within this
GRADIENT_MOST = 0.5
VALUE_WEIGHT = 0.5
# T-786: the memory of steps that beat what was expected, and how it is learnt from after each
# update: IMITATION_STEPS draws of IMITATION_BATCH steps (as in the trial of 21 December 2026).
MEMORY_KEEP = 5000  # about 420 MB of pictures, and up to 25 MB a copy for tries under way
IMITATION_STEPS = 8
IMITATION_BATCH = 128
# T-798: how large the learner's steps are. After each update it is measured how far the policy
# moved (the divergence of the new chances from the old, over SIZED_ON of the rollout's moves):
# more than twice STEP_AIM makes the next step smaller, less than half of it larger. With steps
# of one size (2.5e-4) the user's learner moved 4 to 10 times too far at every update, undoing
# part of what it knew. In the trial of 23 December 2026, 3 million frames each on from the
# same learner, 63 of 80 tries then cleared four levels, against 43 with steps of one size.
STEP_AIM = 0.01
STEP_CHANGE = 1.5
SIZED_ON = 768
# A new learner starts with the largest step: it has nothing to undo yet, and from 5e-5 it learnt
# slower. One trained with steps of one size goes on from 5e-5, as in the trial.
LR_TRAINED, LR_LEAST, LR_MOST = 5e-5, 1e-6, 2.5e-4
IMITATION_VALUE = 0.01  # how much the value is moved towards a remembered return

# T-828: how the ways the search found are followed after each update: FOLLOW_STEPS draws of
# FOLLOW_BATCH of their moves, in steps of a size of their own, which ``right_sized`` leaves be.
FOLLOW_STEPS = 8
FOLLOW_BATCH = 128
FOLLOW_LR = 5e-5


@dataclass(frozen=True)
class Rollout:
    """``steps`` steps of ``copies`` copies: (steps, copies, ...) each, and the pictures the
    copies were at afterwards."""

    observations: npt.NDArray[np.uint8]
    moves: npt.NDArray[np.int64]
    log_probs: Floats
    values: Floats
    rewards: Floats
    ends: npt.NDArray[np.bool_]
    last_observations: npt.NDArray[np.uint8]


@dataclass(frozen=True)
class LearnStats:
    loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    moved: float  # how far the update moved the policy (T-798)


def right_sized(lr: float, moved: float) -> float:
    """The next learning step's size, from how far the last one of ``lr`` moved the policy."""
    if not moved <= 2 * STEP_AIM:  # not a number is too far as well
        return max(LR_LEAST, lr / STEP_CHANGE)
    if moved < STEP_AIM / 2:
        return min(LR_MOST, lr * STEP_CHANGE)
    return lr


def advantages(
    rewards: Floats,
    values: Floats,
    last_values: Floats,
    ends: npt.NDArray[np.bool_],
    *,
    gamma: float,
    lam: float,
) -> tuple[Floats, Floats]:
    """How much better than expected each step turned out (GAE), and the returns. Nothing is
    carried back over a step that ended an attempt."""
    steps = len(rewards)
    found = np.zeros_like(rewards, dtype=np.float32)
    after = last_values.astype(np.float32)
    carried = np.zeros_like(after)
    for t in reversed(range(steps)):
        going = 1.0 - ends[t].astype(np.float32)
        delta = rewards[t] + gamma * after * going - values[t]
        carried = delta + gamma * lam * going * carried
        found[t] = carried
        after = values[t]
    return found, found + values


def _check(rollout: object) -> Rollout:
    if not isinstance(rollout, Rollout) or not all(
        isinstance(getattr(rollout, f.name), np.ndarray) for f in fields(Rollout)
    ):
        raise InvalidValueError("a rollout is a Rollout of arrays")
    shape = rollout.moves.shape
    fits = (
        len(shape) == 2
        and shape[0] >= 1
        and shape[1] >= 1
        and rollout.observations.shape == (*shape, LAYERS, SIDE, SIDE)
        and rollout.last_observations.shape == (shape[1], LAYERS, SIDE, SIDE)
        and all(
            getattr(rollout, name).shape == shape
            for name in ("log_probs", "values", "rewards", "ends")
        )
    )
    if not fits:
        raise InvalidValueError("the parts of the rollout do not fit one another")
    return rollout


class Learner:
    def __init__(  # noqa: PLR0913
        self,
        policy: Policy,
        *,
        epochs: int = 3,
        minibatches: int = 4,
        lr: float = LR_MOST,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip: float = 0.1,
        entropy: float = 0.01,
        seed: int = 0,
        imitation_steps: int = IMITATION_STEPS,
    ) -> None:
        if (
            isinstance(imitation_steps, bool)
            or not isinstance(imitation_steps, int)
            or imitation_steps < 0
        ):
            raise InvalidValueError("imitation_steps must be a whole number, 0 or more")
        for name, value in (("epochs", epochs), ("minibatches", minibatches)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidValueError(f"{name} must be a whole number of at least 1")
        if not lr > 0 or not clip > 0 or entropy < 0:
            raise InvalidValueError("lr and clip must be above 0, and entropy not below it")
        if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
            raise InvalidValueError("gamma and lam must be from 0 to 1")
        self.policy = policy
        self.epochs, self.minibatches = epochs, minibatches
        self.gamma, self.lam, self.clip, self.entropy = gamma, lam, clip, entropy
        self.updates = 0
        self.imitation_steps = imitation_steps
        self.memory = Memory(MEMORY_KEEP, gamma=gamma)  # kept in memory only, never saved
        self._optimiser = torch.optim.Adam(policy.net.parameters(), lr=lr, eps=1e-5)
        self.ways = Ways()  # the ways the search found (T-828): in memory only, as well
        self._follows = torch.optim.Adam(policy.net.parameters(), lr=FOLLOW_LR, eps=1e-5)
        self._draws = np.random.default_rng(seed)
        self._shuffles = np.random.default_rng(seed)
        self._running = np.zeros(0)  # each copy's discounted return so far
        self._spread = [0.0, 1.0, 1e-4]  # the returns' mean, variance and count

    @property
    def lr(self) -> float:
        """The size of the next learning step."""
        return float(self._optimiser.param_groups[0]["lr"])

    def _size_steps(self, rollout: Rollout) -> float:
        """Make the next steps larger or smaller by how far these moved the policy; how far.
        Moves drawn adventurously (T-789) make it read somewhat high, as it did in the trial."""
        seen = rollout.observations.reshape(-1, LAYERS, SIDE, SIDE)
        moves, before = rollout.moves.reshape(-1), rollout.log_probs.reshape(-1)
        if len(moves) > SIZED_ON:
            some = self._shuffles.choice(len(moves), SIZED_ON, replace=False)
            seen, moves, before = seen[some], moves[some], before[some]
        change = self.policy.log_chance(seen, moves).astype(np.float64) - before
        with np.errstate(over="ignore", invalid="ignore"):
            moved = float(np.mean(np.exp(change) - 1 - change))
        self._set_lr(right_sized(self.lr, moved))
        return moved

    def _set_lr(self, lr: float) -> None:
        for group in self._optimiser.param_groups:
            group["lr"] = lr

    def _scaled(self, rewards: Floats, ends: npt.NDArray[np.bool_]) -> Floats:
        if len(self._running) != rewards.shape[1]:
            self._running = np.zeros(rewards.shape[1])
        scaled = np.zeros_like(rewards, dtype=np.float32)
        for t in range(len(rewards)):
            self._running = self._running * self.gamma + rewards[t]
            mean, variance, count = self._spread
            new = len(self._running)
            total = count + new
            off = float(self._running.mean()) - mean
            self._spread = [
                mean + off * new / total,
                (
                    variance * count
                    + float(self._running.var()) * new
                    + off * off * count * new / total
                )
                / total,
                total,
            ]
            self._running[ends[t]] = 0.0
            scaled[t] = np.clip(
                rewards[t] / np.sqrt(self._spread[1] + 1e-8), -REWARD_MOST, REWARD_MOST
            )
        return scaled

    def update(self, rollout: Rollout) -> LearnStats:
        """Move the policy towards what turned out well in ``rollout``."""
        rollout = _check(rollout)
        device = self.policy.device
        net = self.policy.net
        rewards = self._scaled(rollout.rewards.astype(np.float64).astype(np.float32), rollout.ends)
        last = self.policy.values(rollout.last_observations)
        better, returns = advantages(
            rewards, rollout.values, last, rollout.ends, gamma=self.gamma, lam=self.lam
        )
        seen = torch.from_numpy(rollout.observations.reshape(-1, LAYERS, SIDE, SIDE))
        moves = torch.from_numpy(rollout.moves.reshape(-1))
        before = torch.from_numpy(rollout.log_probs.reshape(-1))
        better_flat = torch.from_numpy(better.reshape(-1))
        returns_flat = torch.from_numpy(returns.reshape(-1))
        sums = np.zeros(4)
        count = 0
        for _ in range(self.epochs):
            order = self._shuffles.permutation(len(moves))
            for part in np.array_split(order, min(self.minibatches, len(order))):
                chosen = torch.from_numpy(part)
                scores, values = net(seen[chosen].to(device))
                log_chances = torch.log_softmax(scores, dim=-1)
                index = moves[chosen].to(device).unsqueeze(-1)
                taken = log_chances.gather(1, index).squeeze(-1)
                gain = better_flat[chosen].to(device)
                if len(part) > 1:
                    gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                ratio = (taken - before[chosen].to(device)).exp()
                held = ratio.clamp(1 - self.clip, 1 + self.clip)
                policy_loss = -torch.min(ratio * gain, held * gain).mean()
                value_loss = (values - returns_flat[chosen].to(device)).pow(2).mean()
                entropy = -(log_chances.exp() * log_chances).sum(dim=-1).mean()
                loss = policy_loss + VALUE_WEIGHT * value_loss - self.entropy * entropy
                self._optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), GRADIENT_MOST)
                self._optimiser.step()
                sums += [loss.item(), policy_loss.item(), value_loss.item(), entropy.item()]
                count += 1
        self.memory.add(rollout.observations, rollout.moves, rewards, rollout.values, rollout.ends)
        self._imitate()
        self.updates += 1
        moved = self._size_steps(rollout)
        self.follow()
        whole, chosen_well, foreseen, open_minded = (float(total) / count for total in sums)
        return LearnStats(whole, chosen_well, foreseen, open_minded, moved)

    def _imitate(self) -> None:
        """Move the policy towards remembered moves whose return still beats the value, by as
        much as it beats it; and the value up towards those returns."""
        if not len(self.memory):
            return
        device = self.policy.device
        net = self.policy.net
        for _ in range(self.imitation_steps):
            pictures, moves, returns, kept = self.memory.sample(self._shuffles, IMITATION_BATCH)
            scores, values = net(torch.from_numpy(pictures).to(device))
            taken = (
                torch.log_softmax(scores, dim=-1)
                .gather(1, torch.from_numpy(moves).to(device).unsqueeze(-1))
                .squeeze(-1)
            )
            gap = (torch.from_numpy(returns).to(device) - values).clamp(min=0.0)
            loss = -(taken * gap.detach()).mean() + 0.5 * IMITATION_VALUE * gap.pow(2).mean()
            self._optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRADIENT_MOST)
            self._optimiser.step()
            self.memory.reprioritise(kept, gap.detach().cpu().numpy().astype(np.float32))

    def follow(self) -> None:
        """Move the policy towards the moves of the ways the search found, if there are any."""
        if not len(self.ways):
            return
        device, net = self.policy.device, self.policy.net
        for _ in range(FOLLOW_STEPS):
            pictures, moves = self.ways.sample(self._draws, FOLLOW_BATCH)
            scores, _ = net(torch.from_numpy(pictures).to(device))
            made = torch.from_numpy(moves).to(device).unsqueeze(-1)
            loss: Any = -torch.log_softmax(scores, dim=-1).gather(1, made).mean()
            self._follows.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRADIENT_MOST)
            self._follows.step()

    def save(self, path: Path, extra: dict[str, object] | None = None) -> None:
        """Keep the policy and everything the learner needs to carry on, in one file (which
        ``Policy.load`` reads too). The memory of best steps is not kept (T-786): it is large,
        and a learner loaded again starts with an empty one."""
        learner = {
            "optimiser": self._optimiser.state_dict(),
            "updates": self.updates,
            "sized": True,  # its steps are of the right size (T-798): their size is kept
            "shuffles": self._shuffles.bit_generator.state,
            "running": self._running.tolist(),
            "spread": list(self._spread),
            "settings": [
                self.epochs,
                self.minibatches,
                self.gamma,
                self.lam,
                self.clip,
                self.entropy,
            ],
        }
        self.policy.save(path, {"learner": learner, **(extra or {})})

    @classmethod
    def load(cls, path: Path, device: str = "cpu", *, moves: int | None = None) -> Learner:
        content = read_file(path)
        kept = content.get("learner")
        if not isinstance(kept, dict):
            raise PolicyError(f"{path.name} holds a policy but not its learner")
        policy = Policy._from(content, path, device, moves)
        try:
            epochs, minibatches, gamma, lam, clip, entropy = kept["settings"]
            learner = cls(
                policy,
                epochs=epochs,
                minibatches=minibatches,
                gamma=gamma,
                lam=lam,
                clip=clip,
                entropy=entropy,
            )
            learner._optimiser.load_state_dict(kept["optimiser"])
            if not kept.get("sized", False):  # from 0.2.0rc13 or before: far too large
                learner._set_lr(LR_TRAINED)
            learner._shuffles.bit_generator.state = kept["shuffles"]
            learner._running = np.array(kept["running"], dtype=np.float64)
            learner._spread = [float(v) for v in kept["spread"]]
            learner.updates = int(kept["updates"])
        except (KeyError, ValueError, TypeError, RuntimeError, GoblinError) as exc:
            raise PolicyError(f"the learner in {path.name} can't be read: {exc}") from None
        return learner
