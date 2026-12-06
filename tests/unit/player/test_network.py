"""T-734 Part A: the player's network, written with NumPy only (AC A1 to A3)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.network import (
    MAX_GRAD_NORM,
    Adam,
    Network,
    clip_by_global_norm,
    global_norm,
    log_softmax,
    softmax,
)

INPUTS = ("RAM 0x0000", "RAM 0x0001", "RAM 0x0002", "value lives (RAM 0x0003)", "x")
ACTIONS = ("nothing", "hold Left", "hold Right")


def small(seed: int = 1, hidden: tuple[int, ...] = (6, 5)) -> Network:
    return Network(INPUTS, ACTIONS, hidden=hidden, seed=seed)


def loss_of(net: Network, x: np.ndarray, gl: np.ndarray, gv: np.ndarray) -> float:
    """A loss whose gradient with respect to the outputs is (gl, gv), plus a nonlinear part."""
    logits, values = net.forward(x)
    return float(np.sum(logits * gl) + np.sum(values * gv) + 0.5 * np.sum(values**2))


# --- A1: gradients match central differences ---------------------------------------------------


@pytest.mark.parametrize("hidden", [(6, 5), (4,), (3, 4, 5)])
def test_a1_every_gradient_matches_central_differences(hidden: tuple[int, ...]) -> None:
    rng = np.random.default_rng(7)
    net = small(3, hidden)
    # bigger weights than the starting ones, so every part (the policy head too) matters
    for name in net.params:
        net.params[name] = rng.normal(0.0, 0.5, net.params[name].shape)
    x = rng.normal(0.0, 1.0, (4, len(INPUTS)))
    gl = rng.normal(0.0, 1.0, (4, len(ACTIONS)))
    gv = rng.normal(0.0, 1.0, 4)
    _, values = net.forward(x)
    grads = net.backward(gl, gv + values)  # d/dV of 0.5 V^2 is V
    assert set(grads) == set(net.params)
    eps = 1e-6
    for name, weights in net.params.items():
        numeric = np.zeros_like(weights)
        for index in np.ndindex(weights.shape):
            keep = weights[index]
            weights[index] = keep + eps
            up = loss_of(net, x, gl, gv)
            weights[index] = keep - eps
            down = loss_of(net, x, gl, gv)
            weights[index] = keep
            numeric[index] = (up - down) / (2 * eps)
        scale = np.maximum(np.abs(numeric), np.abs(grads[name]))
        relative = np.abs(numeric - grads[name]) / np.maximum(scale, 1e-3)
        worst = float(np.max(relative))
        assert worst < 1e-6, (name, worst)


def test_a1_backward_needs_a_forward_and_matching_shapes() -> None:
    net = small()
    with pytest.raises(InvalidValueError, match="forward before backward"):
        net.backward(np.zeros((1, 3)), np.zeros(1))
    net.forward(np.zeros((2, len(INPUTS))))
    with pytest.raises(InvalidValueError, match="match the last forward"):
        net.backward(np.zeros((1, 3)), np.zeros(1))


def test_forward_gives_logits_and_values_for_a_batch_or_one_input() -> None:
    net = small()
    logits, values = net.forward(np.zeros((3, len(INPUTS))))
    assert logits.shape == (3, 3)
    assert values.shape == (3,)
    assert logits.dtype == np.float64
    one_logits, one_values = net.forward(np.zeros(len(INPUTS)))
    assert one_logits.shape == (1, 3)
    assert one_values.shape == (1,)
    with pytest.raises(InvalidValueError, match="batch of 5 inputs"):
        net.forward(np.zeros((2, 4)))
    with pytest.raises(InvalidValueError, match="finite"):
        net.forward(np.full(len(INPUTS), np.nan))


def test_the_first_policy_is_close_to_even_and_layers_are_orthogonal() -> None:
    net = Network(40, 5, seed=0)
    w0 = net.params["w0"]  # 40 x 64: orthonormal rows, times sqrt(2)
    assert np.allclose(w0 @ w0.T, 2.0 * np.eye(40))
    w1 = net.params["w1"]  # 64 x 64
    assert np.allclose(w1.T @ w1, 2.0 * np.eye(64))
    probs = net.probabilities(np.random.default_rng(0).random(40))[0]
    assert np.all(np.abs(probs - 0.2) < 0.02)
    assert all(np.all(net.params[b] == 0) for b in ("b0", "b1", "bp", "bv"))


def test_the_gradient_is_clipped_at_a_global_norm_of_half() -> None:
    grads = {"a": np.array([3.0, 4.0]), "b": np.array([0.0])}
    assert global_norm(grads) == 5.0
    clipped = clip_by_global_norm(grads, MAX_GRAD_NORM)
    assert MAX_GRAD_NORM == 0.5
    assert np.allclose(clipped["a"], [0.3, 0.4])
    assert global_norm(clipped) == pytest.approx(0.5)
    small_ones = {"a": np.array([0.1, 0.2])}
    assert np.array_equal(clip_by_global_norm(small_ones, 0.5)["a"], small_ones["a"])


def test_adam_steps_by_hand() -> None:
    params = {"w": np.array([1.0, -2.0])}
    adam = Adam({"w": (2,)}, lr=0.1)
    adam.step(params, {"w": np.array([0.5, -0.25])})
    # first step: m/(1-b1) = g, v/(1-b2) = g^2, so each moves by lr * g / (|g| + eps)
    assert np.allclose(
        params["w"], [1.0 - 0.1 * 0.5 / (0.5 + 1e-5), -2.0 + 0.1 * 0.25 / (0.25 + 1e-5)]
    )
    assert adam.t == 1


def test_step_clips_then_moves_against_the_gradient() -> None:
    net = small()
    x = np.ones((2, len(INPUTS)))
    logits, _ = net.forward(x)
    before = net.params["bp"].copy()
    # push the first action's logit up: loss = -sum(logit_0)
    dl = np.zeros_like(logits)
    dl[:, 0] = -1.0
    grads = net.backward(dl, np.zeros(2))
    net.step(grads)
    assert net.params["bp"][0] > before[0]
    assert net.adam.t == 1
    with pytest.raises(InvalidValueError, match="every weight"):
        net.step({"bp": grads["bp"]})


def test_softmax_and_log_softmax() -> None:
    z = np.array([[1000.0, 1000.0, 999.0]])
    p = softmax(z)
    assert p.sum() == pytest.approx(1.0)
    assert np.allclose(np.exp(log_softmax(z)), p)
    assert p[0, 0] == pytest.approx(1 / (2 + np.exp(-1)))


# --- A2: kept and given back ------------------------------------------------------------------


def test_a2_save_and_load_give_the_same_outputs_and_the_same_training() -> None:
    net = small(5)
    x = np.random.default_rng(1).random((3, len(INPUTS)))
    logits, _ = net.forward(x)
    net.step(net.backward(np.ones_like(logits), np.ones(3)))  # Adam has a state now
    kept = Network.from_bytes(net.to_bytes(), inputs=INPUTS, actions=ACTIONS)
    a_logits, a_values = net.forward(x)
    b_logits, b_values = kept.forward(x)
    assert np.array_equal(a_logits, b_logits)
    assert np.array_equal(a_values, b_values)
    assert kept.adam.t == net.adam.t == 1
    assert kept.inputs == INPUTS
    assert kept.actions == ACTIONS
    assert kept.hidden == (6, 5)
    # one more identical step on each: still the same (the Adam state was kept)
    for each in (net, kept):
        out, _ = each.forward(x)
        each.step(each.backward(np.ones_like(out), np.ones(3)))
    assert all(np.array_equal(net.params[k], kept.params[k]) for k in net.params)
    assert all(np.array_equal(net.adam.m[k], kept.adam.m[k]) for k in net.params)


def test_a2_the_spec_is_kept_beside_the_weights() -> None:
    net = Network(INPUTS, ACTIONS, seed=0, spec={"observation": {"areas": [["RAM", 3]]}})
    assert Network.from_bytes(net.to_bytes()).spec == {"observation": {"areas": [["RAM", 3]]}}
    with pytest.raises(InvalidValueError, match="plain JSON"):
        Network(INPUTS, ACTIONS, seed=0, spec={"x": object()})


def test_a2_a_different_layout_is_refused_naming_the_difference() -> None:
    data = small().to_bytes()
    with pytest.raises(InvalidValueError) as more:
        Network.from_bytes(data, inputs=(*INPUTS, "RAM 0x0004"))
    assert str(more.value) == (
        "the kept network's inputs don't match: 5 kept, 6 now; 1 not in the kept network "
        "(first: 'RAM 0x0004')"
    )
    with pytest.raises(InvalidValueError) as other:
        Network.from_bytes(data, actions=("nothing", "hold Left", "hold A"))
    assert str(other.value) == (
        "the kept network's actions don't match: 3 kept, 3 now; 1 not in the kept network "
        "(first: 'hold A'); 1 kept that aren't here now (first: 'hold Right')"
    )
    with pytest.raises(InvalidValueError) as order:
        Network.from_bytes(data, actions=("nothing", "hold Right", "hold Left"))
    assert str(order.value) == (
        "the kept network's actions don't match: 3 kept, 3 now; the same names in another "
        "order (at 1: kept 'hold Left', now 'hold Right')"
    )


def test_a2_damaged_data_is_refused() -> None:
    with pytest.raises(InvalidValueError, match="can't be read"):
        Network.from_bytes(b"not a network")
    with pytest.raises(InvalidValueError, match="bytes"):
        Network.from_bytes("text")  # type: ignore[arg-type]
    net = small()
    net.params["w0"][0, 0] = np.inf
    with pytest.raises(InvalidValueError, match="w0 is damaged"):
        Network.from_bytes(net.to_bytes())


# --- A3: seeds and sizes ----------------------------------------------------------------------


def test_a3_the_same_seed_gives_the_same_weights_and_another_seed_others() -> None:
    a, b, c = small(11), small(11), small(12)
    assert all(np.array_equal(a.params[k], b.params[k]) for k in a.params)
    assert not np.array_equal(a.params["w0"], c.params["w0"])


@pytest.mark.parametrize(
    ("inputs", "actions", "hidden"),
    [
        (0, 3, (4,)),
        (3, 0, (4,)),
        (3, 3, ()),
        (3, 3, (0,)),
        (3, 3, (4, -1)),
        (3, 3, 4),
        (True, 3, (4,)),
        (3, 3.5, (4,)),
        (("a", "a"), 3, (4,)),
        (("a", ""), 3, (4,)),
        ((), 3, (4,)),
        ("abc", 3, (4,)),
        (3, 3, (4.0,)),
    ],
)
def test_a3_bad_sizes_are_refused(inputs: object, actions: object, hidden: object) -> None:
    with pytest.raises(InvalidValueError):
        Network(inputs, actions, hidden=hidden, seed=0)  # type: ignore[arg-type]


def test_a3_a_bad_seed_is_refused_and_counts_are_named() -> None:
    with pytest.raises(InvalidValueError, match="seed"):
        Network(3, 2, seed="1")  # type: ignore[arg-type]
    net = Network(2, 2, seed=0)
    assert net.inputs == ("input 0", "input 1")
    assert net.actions == ("action 0", "action 1")
    assert net.best(np.zeros(2)) in (0, 1)
