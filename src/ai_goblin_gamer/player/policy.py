"""The network that plays (T-764): the last four small colour pictures in (T-784; grey
before); for each, a move, how likely it was, and how good the moment looks.

This and ``player.learner`` are the only modules that import torch, which is installed with
the ``learn`` extra; the rest of the app starts without it. A policy is kept in one file,
written under another name first and then renamed, so a file is whole or not there. Nothing
here knows anything about a game.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# Before torch is loaded (T-790): on Windows its processor threads spin for a fifth of a
# second after every sum they share, which, asked many times a second, never ends and takes
# the processor from the games. Told 0 they sleep at once. The user's own setting is kept.
os.environ.setdefault("KMP_BLOCKTIME", "0")

import torch
from torch import nn

from ai_goblin_gamer.core import GoblinError, InvalidValueError
from ai_goblin_gamer.storage.busy import patiently

__all__ = ["LAYERS", "SIDE", "STACK", "Policy", "PolicyBusyError", "PolicyError", "best_device"]

SIDE = 84
STACK = 4
COLOURS = 3  # red, green, blue
LAYERS = STACK * COLOURS  # what the network sees: each frame's red, green and blue in turn
FORMAT = 2  # was 1 before T-784: four grey frames in
GREY = (0.299, 0.587, 0.114)  # how format 1 made grey of red, green and blue


class PolicyBusyError(GoblinError):
    """The policy's file can't be read now: another program holds it, or the disk refused.
    That says nothing about what is in it. Not a ``PolicyError``: what is done with a file
    that holds no policy (it is put aside) must never be done with this one (T-797)."""


class PolicyError(GoblinError):
    """A policy's file can't be read or saved, or is for another set of moves."""


def _card_fault() -> str | None:
    """Why the graphics card can't be used ("" when there is none), or None when it works:
    a small sum is done on it, since a card can be found and still refuse the work."""
    if not torch.cuda.is_available():
        return ""
    try:
        torch.zeros(1, device="cuda") + 1
    except Exception as exc:  # whatever the card's driver says, the processor is used
        said = str(exc).strip()
        return said.splitlines()[0] if said else type(exc).__name__
    return None


def best_device() -> str:
    """The graphics card if torch can use one, else the processor."""
    return "cuda" if _card_fault() is None else "cpu"


def describe_engine() -> str:
    """One line for the user: which PyTorch this is and what it learns on."""
    fault = _card_fault()
    if fault is None:
        return f"PyTorch {torch.__version__} on the graphics card ({torch.cuda.get_device_name(0)})"
    why = (
        f"the graphics card was found but can't be used: {fault}; learning will be slow"
        if fault
        else "no graphics card it can use was found, so learning will be slow"
    )
    return f"PyTorch {torch.__version__} on the processor ({why})"


class _Net(nn.Module):
    def __init__(self, moves: int) -> None:
        super().__init__()
        self.seeing = nn.Sequential(
            nn.Conv2d(LAYERS, 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
        )
        self.choosing = nn.Linear(512, moves)
        self.judging = nn.Linear(512, 1)

    def forward(self, pictures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen = self.seeing(pictures.float() / 255.0)
        return self.choosing(seen), self.judging(seen).squeeze(-1)


def _pictures(pictures: object) -> npt.NDArray[np.uint8]:
    if (
        not isinstance(pictures, np.ndarray)
        or pictures.dtype != np.uint8
        or pictures.ndim != 4
        or pictures.shape[0] < 1
        or pictures.shape[1:] != (LAYERS, SIDE, SIDE)
    ):
        raise InvalidValueError(
            f"pictures must be (n, {LAYERS}, {SIDE}, {SIDE}) bytes, n at least 1"
        )
    return pictures


class Policy:
    def __init__(self, moves: int, device: str = "cpu", *, seed: int = 0) -> None:
        if isinstance(moves, bool) or not isinstance(moves, int) or moves < 1:
            raise InvalidValueError("moves must be a whole number of at least 1")
        self.moves = moves
        self.device = torch.device(device)
        kept = torch.random.get_rng_state()
        torch.manual_seed(seed)  # the first weights are the seed's; the app's own draws go on
        self.net = _Net(moves)
        torch.random.set_rng_state(kept)
        self.net.to(self.device)
        self._draws = torch.Generator().manual_seed(seed)

    def act(
        self,
        pictures: npt.NDArray[np.uint8],
        *,
        greedy: bool = False,
        heat: npt.NDArray[np.float32] | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """For each picture: a move (drawn by its chance, or the likeliest if ``greedy``), the
        log of that move's chance, and the value. ``heat``, one number above 0 for each
        picture, draws more adventurously (T-789): the move comes from the chances with their
        logs divided by it, and the log chance told is still the policy's own."""
        seen = torch.from_numpy(_pictures(pictures)).to(self.device)
        if heat is not None and (
            not isinstance(heat, np.ndarray)
            or heat.shape != (len(pictures),)
            or not (np.isfinite(heat) & (heat > 0)).all()
        ):
            raise InvalidValueError("heat must be one number above 0 for each picture")
        with torch.no_grad():
            scores, values = self.net(seen)
            log_chances = torch.log_softmax(scores, dim=-1).cpu()
        if greedy:
            moves = log_chances.argmax(dim=-1)
        else:
            chances = log_chances.exp()
            if heat is not None and (heat != 1).any():
                # In numpy, not torch (T-790): torch shares even this small sum out among
                # its processor threads.
                cooled = log_chances.numpy() / heat.astype(np.float32)[:, None]
                spread = np.exp(cooled - cooled.max(axis=1, keepdims=True))
                chances = torch.from_numpy(spread / spread.sum(axis=1, keepdims=True))
            moves = torch.multinomial(chances, 1, generator=self._draws).squeeze(-1)
        chosen = log_chances.gather(1, moves.unsqueeze(-1)).squeeze(-1)
        return (
            moves.numpy().astype(np.int64),
            chosen.numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def values(self, pictures: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        seen = torch.from_numpy(_pictures(pictures)).to(self.device)
        with torch.no_grad():
            found: npt.NDArray[np.float32] = self.net(seen)[1].cpu().numpy().astype(np.float32)
        return found

    def log_chance(
        self, pictures: npt.NDArray[np.uint8], moves: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        """The log of the chance the policy now gives to each picture's move."""
        found = []
        with torch.no_grad():
            for at in range(0, len(moves), 256):
                seen = torch.from_numpy(_pictures(pictures[at : at + 256])).to(self.device)
                chosen = torch.from_numpy(moves[at : at + 256]).to(self.device).unsqueeze(-1)
                log_chances = torch.log_softmax(self.net(seen)[0], dim=-1)
                found.append(log_chances.gather(1, chosen).squeeze(-1).cpu().numpy())
        return np.concatenate(found).astype(np.float32)

    def save(self, path: Path, extra: Mapping[str, object] | None = None) -> None:
        """Keep the policy in ``path``: written beside it first, then renamed over it."""
        content = {
            "format": FORMAT,
            "moves": self.moves,
            "net": self.net.state_dict(),
            **(extra or {}),
        }
        temp = path.with_name(path.name + ".tmp")
        try:
            torch.save(content, temp)
            patiently(lambda: os.replace(temp, path))
        except (OSError, RuntimeError) as exc:
            temp.unlink(missing_ok=True)
            raise PolicyError(f"the policy can't be saved to {path.name}: {exc}") from None

    @classmethod
    def load(
        cls, path: Path, device: str = "cpu", *, moves: int | None = None, seed: int = 0
    ) -> Policy:
        """The policy kept in ``path``; ``moves`` is the number of moves it must be for, and
        ``seed`` is for the moves it draws."""
        return cls._from(read_file(path), path, device, moves, seed)

    @classmethod
    def _from(
        cls, content: dict[str, Any], path: Path, device: str, moves: int | None, seed: int = 0
    ) -> Policy:
        kept = content["moves"]
        if moves is not None and kept != moves:
            raise PolicyError(
                f"{path.name} is a policy for {kept} moves, and this game has {moves}"
            )
        policy = cls(kept, device, seed=seed)
        try:
            policy.net.load_state_dict(content["net"])
        except (RuntimeError, TypeError, AttributeError) as exc:
            raise PolicyError(f"the policy in {path.name} can't be read: {exc}") from None
        return policy


def read_file(path: Path) -> dict[str, Any]:
    """What a policy's file holds, checked to be one. Only numbers and plain values are
    loaded from it (never code)."""
    try:
        content = patiently(lambda: torch.load(path, map_location="cpu", weights_only=True))
    except FileNotFoundError as exc:
        raise PolicyError(f"the policy in {path.name} can't be read: {exc}") from None
    except OSError as exc:
        raise PolicyBusyError(f"{path.name} can't be read just now: {exc}") from None
    except (RuntimeError, ValueError, EOFError, KeyError, pickle.UnpicklingError) as exc:
        raise PolicyError(f"the policy in {path.name} can't be read: {exc}") from None
    if (
        not isinstance(content, dict)
        or content.get("format") not in (1, FORMAT)
        or isinstance(content.get("moves"), bool)
        or not isinstance(content.get("moves"), int)
        or content["moves"] < 1
        or not isinstance(content.get("net"), dict)
    ):
        raise PolicyError(f"the policy in {path.name} can't be read: it is not a policy's file")
    if content["format"] == 1:
        _to_colour(content, path)
    return content


def _widen(grey: torch.Tensor, power: int = 1) -> torch.Tensor:
    """A first layer's weights for four grey frames, made into the same for four colour ones:
    each grey weight shared out to red, green and blue as grey was made of them."""
    share = torch.tensor(GREY, dtype=grey.dtype) ** power
    return (grey.unsqueeze(2) * share.reshape(1, 1, COLOURS, 1, 1)).flatten(1, 2)


def _to_colour(content: dict[str, Any], path: Path) -> None:
    """A file kept before T-784 (grey) made into one that sees colour, so that what was learnt
    is kept: at first the network judges a colour picture just as it judged it in grey. The
    learner's running averages for that layer are shared out the same way."""
    try:
        net = content["net"]
        net["seeing.0.weight"] = _widen(net["seeing.0.weight"])
        kept = content.get("learner")
        if isinstance(kept, dict):
            first = kept["optimiser"]["state"].get(0, {})
            if "exp_avg" in first:
                first["exp_avg"] = _widen(first["exp_avg"])
                first["exp_avg_sq"] = _widen(first["exp_avg_sq"], 2)
    except (KeyError, TypeError, AttributeError, RuntimeError, IndexError) as exc:
        raise PolicyError(f"the policy in {path.name} can't be read: {exc}") from None
    content["format"] = FORMAT
