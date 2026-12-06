"""A small neural network for the player, written with NumPy only (T-734 Part A, A-031).

A multilayer perceptron: the inputs go through tanh hidden layers, then a policy head (one
logit per action) and a value head (one number: how good the moment looks). Everything is
float64 and runs on the CPU; the emulator, not the network, is the slow part.

Weights are drawn from ``numpy.random.default_rng(seed)`` as scaled orthogonal matrices (the
usual choice for PPO): gain sqrt(2) for the hidden layers, 0.01 for the policy head (so the
first policy is close to even over the actions) and 1 for the value head; every bias starts
at 0. The same seed on the same machine gives the same weights.

Training uses Adam (``lr`` 3e-4, betas 0.9 and 0.999, eps 1e-5) after the gradient's global
norm is clipped at 0.5. ``to_bytes`` and ``from_bytes`` keep the weights, Adam's state and the
layout (the input names and the action names), and a layout that doesn't match the one asked
for is refused, naming the difference. The network learns only from the game it plays: there
is no trained model from anywhere else (CLAUDE.md §3).
"""

from __future__ import annotations

import io
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.core import InvalidValueError

Array = npt.NDArray[np.float64]

LEARNING_RATE = 3e-4
BETAS = (0.9, 0.999)
EPSILON = 1e-5
MAX_GRAD_NORM = 0.5
HIDDEN_GAIN = math.sqrt(2.0)
POLICY_GAIN = 0.01
VALUE_GAIN = 1.0
FORMAT = 1


def _whole(value: object, what: str, least: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < least:
        raise InvalidValueError(f"{what} must be a whole number of at least {least}, got {value!r}")
    return int(value)


def _names(given: int | Sequence[str], what: str) -> tuple[str, ...]:
    """Names for each input or action: given, or numbered when only a count is given."""
    if isinstance(given, bool):
        raise InvalidValueError(f"{what} must be a count or a list of names, got {given!r}")
    if isinstance(given, int | np.integer):
        count = _whole(given, f"the number of {what}")
        return tuple(f"{what[:-1]} {i}" for i in range(count))
    if isinstance(given, str) or not isinstance(given, Sequence):
        raise InvalidValueError(f"{what} must be a count or a list of names, got {given!r}")
    names = tuple(given)
    if not names:
        raise InvalidValueError(f"the number of {what} must be a whole number of at least 1")
    if not all(isinstance(n, str) and n for n in names):
        raise InvalidValueError(f"{what} must be named with non-empty text")
    if len(set(names)) != len(names):
        raise InvalidValueError(f"two {what} have the same name")
    return names


def _orthogonal(rng: np.random.Generator, rows: int, columns: int, gain: float) -> Array:
    """A (rows x columns) matrix with orthonormal rows or columns, times ``gain``."""
    flat = rng.standard_normal((max(rows, columns), min(rows, columns)))
    q, r = np.linalg.qr(flat)
    q = q * np.sign(np.diag(r))  # a unique choice of signs
    if rows < columns:
        q = q.T
    return np.asarray(gain * q[:rows, :columns], dtype=np.float64)


def global_norm(grads: Mapping[str, Array]) -> float:
    return math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))


def clip_by_global_norm(grads: Mapping[str, Array], most: float) -> dict[str, Array]:
    """The gradients scaled down together so their global norm is at most ``most``."""
    norm = global_norm(grads)
    scale = most / norm if norm > most else 1.0
    return {k: g * scale for k, g in grads.items()}


class Adam:
    """Adam's moving averages for each weight, and its step count."""

    def __init__(
        self,
        shapes: Mapping[str, tuple[int, ...]],
        *,
        lr: float = LEARNING_RATE,
        betas: tuple[float, float] = BETAS,
        eps: float = EPSILON,
    ) -> None:
        if not isinstance(lr, float | int) or isinstance(lr, bool) or not lr > 0:
            raise InvalidValueError(f"lr must be a number above 0, got {lr!r}")
        self.lr, self.betas, self.eps = float(lr), betas, eps
        self.m = {k: np.zeros(s) for k, s in shapes.items()}
        self.v = {k: np.zeros(s) for k, s in shapes.items()}
        self.t = 0

    def step(self, params: dict[str, Array], grads: Mapping[str, Array]) -> None:
        """Move each weight against its gradient (in place)."""
        b1, b2 = self.betas
        self.t += 1
        fix1, fix2 = 1 - b1**self.t, 1 - b2**self.t
        for name, grad in grads.items():
            m = self.m[name] = b1 * self.m[name] + (1 - b1) * grad
            v = self.v[name] = b2 * self.v[name] + (1 - b2) * grad * grad
            params[name] -= self.lr * (m / fix1) / (np.sqrt(v / fix2) + self.eps)


class Network:
    """Tanh hidden layers, a policy head and a value head.

    ``inputs`` and ``actions`` are counts or lists of names (the layout); ``spec`` is plain
    data kept with the weights for whoever made the inputs (how to read them from the game),
    never checked.
    """

    def __init__(
        self,
        inputs: int | Sequence[str],
        actions: int | Sequence[str],
        *,
        hidden: Sequence[int] = (64, 64),
        seed: int,
        spec: Mapping[str, Any] | None = None,
        lr: float = LEARNING_RATE,
    ) -> None:
        self.inputs = _names(inputs, "inputs")
        self.actions = _names(actions, "actions")
        if isinstance(hidden, int | str) or not isinstance(hidden, Sequence) or not hidden:
            raise InvalidValueError(f"hidden must be one or more layer sizes, got {hidden!r}")
        self.hidden = tuple(_whole(h, "a hidden layer's size") for h in hidden)
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
            raise InvalidValueError(f"seed must be a whole number, got {seed!r}")
        self.seed = int(seed)
        self.spec: dict[str, Any] = dict(spec) if spec is not None else {}
        _check_spec(self.spec)
        rng = np.random.default_rng(self.seed)
        sizes = (len(self.inputs), *self.hidden)
        self.params: dict[str, Array] = {}
        for k, (a, b) in enumerate(itertools.pairwise(sizes)):
            self.params[f"w{k}"] = _orthogonal(rng, a, b, HIDDEN_GAIN)
            self.params[f"b{k}"] = np.zeros(b)
        last = sizes[-1]
        self.params["wp"] = _orthogonal(rng, last, len(self.actions), POLICY_GAIN)
        self.params["bp"] = np.zeros(len(self.actions))
        self.params["wv"] = _orthogonal(rng, last, 1, VALUE_GAIN)
        self.params["bv"] = np.zeros(1)
        self.adam = Adam({k: p.shape for k, p in self.params.items()}, lr=lr)
        self._cache: tuple[Array, list[Array]] | None = None

    # --- using it ---------------------------------------------------------------------------

    @property
    def layers(self) -> int:
        return len(self.hidden)

    def _batch(self, x: npt.ArrayLike) -> Array:
        batch = np.asarray(x, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None, :]
        if batch.ndim != 2 or batch.shape[1] != len(self.inputs):
            raise InvalidValueError(
                f"expected a batch of {len(self.inputs)} inputs each, got shape {batch.shape}"
            )
        if not np.all(np.isfinite(batch)):
            raise InvalidValueError("the inputs must be finite numbers")
        return batch

    def forward(self, x: npt.ArrayLike) -> tuple[Array, Array]:
        """Logits (batch x actions) and values (batch) for a batch of inputs (or one input).
        Keeps what ``backward`` needs."""
        batch = self._batch(x)
        hidden: list[Array] = []
        h = batch
        for k in range(self.layers):
            h = np.tanh(h @ self.params[f"w{k}"] + self.params[f"b{k}"])
            hidden.append(h)
        logits = h @ self.params["wp"] + self.params["bp"]
        values = (h @ self.params["wv"] + self.params["bv"])[:, 0]
        self._cache = (batch, hidden)
        return logits, values

    def backward(self, dlogits: npt.ArrayLike, dvalues: npt.ArrayLike) -> dict[str, Array]:
        """Every weight's gradient of a loss, given the loss's gradient with respect to the
        last ``forward``'s logits and values."""
        if self._cache is None:
            raise InvalidValueError("call forward before backward")
        batch, hidden = self._cache
        dl = np.asarray(dlogits, dtype=np.float64)
        dv = np.asarray(dvalues, dtype=np.float64)
        if dl.shape != (len(batch), len(self.actions)) or dv.shape != (len(batch),):
            raise InvalidValueError("the gradients must match the last forward's outputs")
        top = hidden[-1]
        grads: dict[str, Array] = {
            "wp": top.T @ dl,
            "bp": dl.sum(axis=0),
            "wv": top.T @ dv[:, None],
            "bv": np.array([dv.sum()]),
        }
        dh = dl @ self.params["wp"].T + dv[:, None] @ self.params["wv"].T
        for k in range(self.layers - 1, -1, -1):
            dz = dh * (1.0 - hidden[k] ** 2)
            below = hidden[k - 1] if k > 0 else batch
            grads[f"w{k}"] = below.T @ dz
            grads[f"b{k}"] = dz.sum(axis=0)
            if k > 0:
                dh = dz @ self.params[f"w{k}"].T
        return grads

    def step(self, grads: Mapping[str, Array]) -> float:
        """One Adam step on the gradients, their global norm clipped at 0.5 first. Returns the
        norm before clipping."""
        if set(grads) != set(self.params):
            raise InvalidValueError("a gradient is needed for every weight")
        norm = global_norm(grads)
        self.adam.step(self.params, clip_by_global_norm(grads, MAX_GRAD_NORM))
        return norm

    def probabilities(self, x: npt.ArrayLike) -> Array:
        logits, _ = self.forward(x)
        return softmax(logits)

    def best(self, x: npt.ArrayLike) -> int:
        """The most likely action for one input (ties: the first)."""
        logits, _ = self.forward(x)
        return int(np.argmax(logits[0]))

    # --- keeping it -------------------------------------------------------------------------

    def layout(self) -> dict[str, Any]:
        return {
            "inputs": list(self.inputs),
            "actions": list(self.actions),
            "hidden": list(self.hidden),
        }

    def to_bytes(self) -> bytes:
        """The weights, Adam's state and the layout, as a NumPy ``.npz`` file in memory."""
        arrays: dict[str, Any] = {}
        for name, value in self.params.items():
            arrays[f"param_{name}"] = value
            arrays[f"adam_m_{name}"] = self.adam.m[name]
            arrays[f"adam_v_{name}"] = self.adam.v[name]
        head = {
            "format": FORMAT,
            "layout": self.layout(),
            "seed": self.seed,
            "adam_t": self.adam.t,
            "lr": self.adam.lr,
            "spec": self.spec,
        }
        arrays["head"] = np.array(json.dumps(head, sort_keys=True))
        out = io.BytesIO()
        np.savez(out, **arrays)
        return out.getvalue()

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        inputs: Sequence[str] | None = None,
        actions: Sequence[str] | None = None,
    ) -> Network:
        """A network kept by ``to_bytes``. With ``inputs`` or ``actions``, the kept layout
        must be exactly that, or it is refused, naming the difference."""
        if not isinstance(data, bytes | bytearray):
            raise InvalidValueError("a kept network is bytes")
        try:
            with np.load(io.BytesIO(bytes(data)), allow_pickle=False) as kept:
                arrays = {name: np.array(kept[name]) for name in kept.files}
            head = json.loads(str(arrays.pop("head")))
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            raise InvalidValueError(f"the kept network can't be read: {exc}") from exc
        if not isinstance(head, dict) or head.get("format") != FORMAT:
            raise InvalidValueError("the kept network is of a format this version doesn't read")
        try:
            layout = head["layout"]
            net = cls(
                layout["inputs"],
                layout["actions"],
                hidden=layout["hidden"],
                seed=head["seed"],
                spec=head["spec"],
                lr=head["lr"],
            )
            for name, value in net.params.items():
                for prefix, into in (
                    ("param_", net.params),
                    ("adam_m_", net.adam.m),
                    ("adam_v_", net.adam.v),
                ):
                    stored = arrays[prefix + name]
                    if stored.shape != value.shape or stored.dtype != np.float64:
                        raise InvalidValueError(f"the kept weight {name} is damaged")
                    if not np.all(np.isfinite(stored)):
                        raise InvalidValueError(f"the kept weight {name} is damaged")
                    into[name] = stored.copy()
            net.adam.t = _whole(head["adam_t"], "Adam's step count", 0)
        except (KeyError, TypeError) as exc:
            raise InvalidValueError(f"the kept network is damaged: {exc}") from exc
        if inputs is not None:
            _same(net.inputs, tuple(inputs), "inputs")
        if actions is not None:
            _same(net.actions, tuple(actions), "actions")
        return net


def _check_spec(spec: Mapping[str, Any]) -> None:
    try:
        json.dumps(spec, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InvalidValueError(f"a network's spec must be plain JSON data: {exc}") from exc


def _same(kept: tuple[str, ...], wanted: tuple[str, ...], what: str) -> None:
    """Refuse a kept layout that isn't the one wanted, naming the first difference."""
    if kept == wanted:
        return
    missing = [n for n in wanted if n not in set(kept)]
    extra = [n for n in kept if n not in set(wanted)]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"{len(missing)} not in the kept network (first: {missing[0]!r})")
        if extra:
            parts.append(f"{len(extra)} kept that aren't here now (first: {extra[0]!r})")
        detail = "; ".join(parts)
    else:
        at = next(i for i, (a, b) in enumerate(zip(kept, wanted, strict=True)) if a != b)
        detail = f"the same names in another order (at {at}: kept {kept[at]!r}, now {wanted[at]!r})"
    raise InvalidValueError(
        f"the kept network's {what} don't match: {len(kept)} kept, {len(wanted)} now; {detail}"
    )


def softmax(logits: npt.ArrayLike) -> Array:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True), dtype=np.float64)


def log_softmax(logits: npt.ArrayLike) -> Array:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return np.asarray(z - np.log(np.exp(z).sum(axis=-1, keepdims=True)), dtype=np.float64)
