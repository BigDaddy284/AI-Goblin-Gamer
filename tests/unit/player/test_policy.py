"""T-764: the network that plays: pictures in, a move for each out; kept in a file."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.policy import Policy, PolicyError, best_device, describe_engine

SRC = Path(__file__).parents[3] / "src" / "ai_goblin_gamer"


def pictures(count: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (count, 12, 84, 84), dtype=np.uint8)


def test_act_gives_a_move_its_log_chance_and_a_value_for_each_picture() -> None:
    policy = Policy(17)
    moves, log_probs, values = policy.act(pictures(5))
    assert moves.shape == log_probs.shape == values.shape == (5,)
    assert moves.dtype == np.int64
    assert log_probs.dtype == values.dtype == np.float32
    assert ((moves >= 0) & (moves < 17)).all()
    assert (log_probs <= 0).all()


def test_greedy_takes_the_likeliest_move_every_time() -> None:
    policy = Policy(6)
    first = policy.act(pictures(8), greedy=True)[0]
    assert (policy.act(pictures(8), greedy=True)[0] == first).all()


def test_the_same_seed_draws_the_same_moves_and_another_seed_others() -> None:
    drawn = [Policy(17, seed=seed).act(pictures(64))[0] for seed in (3, 3)]
    assert (drawn[0] == drawn[1]).all()
    one = Policy(17, seed=3)
    assert not (one.act(pictures(64))[0] == one.act(pictures(64))[0]).all()


def test_a_saved_policy_loads_and_plays_the_same(tmp_path: Path) -> None:
    policy = Policy(9, seed=4)
    path = tmp_path / "policy.pt"
    policy.save(path)
    again = Policy.load(path)
    assert again.moves == 9
    first, second = policy.act(pictures(6), greedy=True), again.act(pictures(6), greedy=True)
    for part in range(3):
        assert np.array_equal(first[part], second[part])
    assert [p.name for p in tmp_path.iterdir()] == ["policy.pt"]  # no half-written file left


def test_a_cut_off_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    Policy(9).save(path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(PolicyError, match="can't be read"):
        Policy.load(path)


@pytest.mark.parametrize("content", [b"", b"not a policy at all", b"PK\x03\x04" + bytes(40)])
def test_a_file_that_is_not_a_policy_is_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "policy.pt"
    path.write_bytes(content)
    with pytest.raises(PolicyError):
        Policy.load(path)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="can't be read"):
        Policy.load(tmp_path / "nothing.pt")


def test_a_policy_for_another_number_of_moves_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    Policy(9).save(path)
    with pytest.raises(PolicyError, match=r"9 moves.*17"):
        Policy.load(path, moves=17)
    assert Policy.load(path, moves=9).moves == 9


def test_a_save_that_fails_leaves_the_old_file_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    Policy(9).save(path)
    before = path.read_bytes()
    with pytest.raises(PolicyError, match="can't be saved"):
        Policy(9).save(tmp_path / "no such folder" / "policy.pt")
    assert path.read_bytes() == before


@pytest.mark.parametrize("moves", [0, -1, True, 2.0, "3"])
def test_a_number_of_moves_that_makes_no_sense_is_refused(moves: object) -> None:
    with pytest.raises(InvalidValueError, match="moves"):
        Policy(moves)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((12, 84, 84), np.uint8),
        np.zeros((2, 3, 84, 84), np.uint8),
        np.zeros((2, 4, 84, 84), np.uint8),  # four grey frames, as before T-784
        np.zeros((2, 12, 84, 80), np.uint8),
        np.zeros((2, 12, 84, 84), np.float32),
        np.zeros((0, 12, 84, 84), np.uint8),
        [[1]],
    ],
)
def test_pictures_of_the_wrong_shape_or_kind_are_refused(bad: object) -> None:
    with pytest.raises(InvalidValueError, match="pictures"):
        Policy(4).act(bad)  # type: ignore[arg-type]


def test_the_best_device_is_the_graphics_card_or_the_processor() -> None:
    assert best_device() in ("cuda", "cpu")


def test_nothing_but_the_policy_and_the_learner_imports_torch() -> None:
    allowed = {"policy.py", "learner.py"}
    found = [
        path.name
        for path in SRC.rglob("*.py")
        if path.name not in allowed
        and any(
            line.lstrip().startswith(("import torch", "from torch"))
            for line in path.read_text().splitlines()
        )
    ]
    assert found == []


def test_the_app_starts_without_loading_torch() -> None:
    code = "import sys, ai_goblin_gamer.player, ai_goblin_gamer.ui; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --- saying which engine learns (T-768) -----------------------------------------------------


def test_the_engine_says_its_version_and_where_it_runs() -> None:
    import torch  # noqa: PLC0415

    said = describe_engine()
    assert said.startswith(f"PyTorch {torch.__version__} on the ")
    if best_device() == "cpu":
        assert said == (
            f"PyTorch {torch.__version__} on the processor "
            "(no graphics card it can use was found, so learning will be slow)"
        )
    else:
        assert said == (
            f"PyTorch {torch.__version__} on the graphics card ({torch.cuda.get_device_name(0)})"
        )


def test_a_graphics_card_that_fails_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch  # noqa: PLC0415

    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("CUDA error: no kernel image is available")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "zeros", broken)
    assert best_device() == "cpu"
    assert describe_engine() == (
        f"PyTorch {torch.__version__} on the processor "
        "(the graphics card was found but can't be used: CUDA error: no kernel image is "
        "available; learning will be slow)"
    )


def grey_file(path: Path, moves: int = 9, seed: int = 5) -> torch.nn.Conv2d:
    """A policy's file as the app kept them before T-784 (format 1: four grey frames in), and
    the first layer it had."""
    net = dict(Policy(moves).net.state_dict())
    torch.manual_seed(seed)
    first = torch.nn.Conv2d(4, 32, 8, 4)
    net["seeing.0.weight"] = first.weight.detach().clone()
    net["seeing.0.bias"] = first.state_dict()["bias"].clone()
    torch.save({"format": 1, "moves": moves, "net": net}, path)
    return first


def test_a_policy_that_learnt_in_grey_sees_colour_as_it_saw_grey(tmp_path: Path) -> None:
    # T-784: what the lab learnt in grey is kept. Loaded, it judges a colour picture as it
    # judged the same picture in grey (grey = 0.299 red + 0.587 green + 0.114 blue).
    first = grey_file(tmp_path / "grey.pt")
    policy = Policy.load(tmp_path / "grey.pt")
    colour = pictures(6, seed=2)
    grey = (
        colour.reshape(6, 4, 3, 84, 84).astype(np.float64)
        * np.array([0.299, 0.587, 0.114]).reshape(1, 1, 3, 1, 1)
    ).sum(axis=2)
    old = copy.deepcopy(policy.net)
    old.seeing[0] = first
    with torch.no_grad():
        scores, values = old(torch.from_numpy(grey).float())
    new_values = policy.values(colour)
    assert np.allclose(new_values, values.numpy(), atol=1e-3)
    _, log_probs, _ = policy.act(colour, greedy=True)
    assert np.allclose(log_probs, torch.log_softmax(scores, -1).max(-1).values.numpy(), atol=1e-3)


def test_a_policy_kept_now_is_kept_in_colour(tmp_path: Path) -> None:
    Policy(5).save(tmp_path / "p.pt")
    assert torch.load(tmp_path / "p.pt", weights_only=True)["format"] == 2
    assert Policy.load(tmp_path / "p.pt").net.seeing[0].in_channels == 12


def sure_policy(moves: int = 6) -> Policy:
    """A policy that is nearly certain of its first move, whatever it sees."""
    policy = Policy(moves, seed=3)
    with torch.no_grad():
        policy.net.choosing.weight.zero_()
        policy.net.choosing.bias.copy_(torch.tensor([6.0] + [0.0] * (moves - 1)))
    return policy


def test_a_heated_draw_tries_other_moves_and_says_the_chance_the_policy_gives_them() -> None:
    # T-789: at a practice spot some tries choose more adventurously (heat 2: the chances'
    # logs halved). The log chance told is the policy's own, which is what learning needs.
    policy = sure_policy()
    seen = pictures(400)
    cool = policy.act(seen)[0]
    hot, log_probs, _values = policy.act(seen, heat=np.full(400, 2.0, dtype=np.float32))
    assert (cool != 0).mean() < 0.05
    assert 0.15 < (hot != 0).mean() < 0.4  # 5 e^0 against e^3: 20%
    own = torch.log_softmax(torch.tensor([6.0, 0, 0, 0, 0, 0]), dim=-1).numpy()
    assert np.allclose(log_probs, own[hot], atol=1e-5)


def test_heat_is_each_pictures_own_and_one_changes_nothing() -> None:
    policy = sure_policy()
    heat = np.array([1.0] * 200 + [50.0] * 200, dtype=np.float32)
    moves = policy.act(pictures(400), heat=heat)[0]
    assert (moves[:200] != 0).mean() < 0.05
    assert (moves[200:] != 0).mean() > 0.6
    plain = Policy(17, seed=3).act(pictures(64))[0]
    ones = Policy(17, seed=3).act(pictures(64), heat=np.ones(64, dtype=np.float32))[0]
    assert (plain == ones).all()


@pytest.mark.parametrize("heat", [np.ones(3), np.array([1.0, 0.0]), np.array([1.0, -2.0]), 2.0])
def test_heat_that_makes_no_sense_is_refused(heat: object) -> None:
    with pytest.raises(InvalidValueError):
        Policy(6).act(pictures(2), heat=heat)  # type: ignore[arg-type]


def test_a_heated_draw_asks_torch_for_no_second_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    # T-790, the user's PC with 0.2.0rc9: the app took 54% of a 20-thread processor and the
    # twelve games 1 to 2% each, at half the speed of 0.2.0rc8. The heated chances were
    # worked out with a second torch softmax, on the processor, which torch shares out among
    # its threads however small the sum, and on Windows those threads then spin for a fifth
    # of a second. The policy is asked many times a second, so they never stopped.
    policy = sure_policy()
    real, calls = torch.log_softmax, []

    def counted(*args: object, **options: object) -> torch.Tensor:
        calls.append(1)
        return real(*args, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "log_softmax", counted)
    policy.act(pictures(8), heat=np.full(8, 2.0, dtype=np.float32))
    assert len(calls) == 1
    monkeypatch.setattr(torch, "softmax", lambda *a, **k: pytest.fail("a second softmax"))
    policy.act(pictures(8), heat=np.full(8, 2.0, dtype=np.float32))


def test_torchs_threads_are_told_not_to_spin_between_sums() -> None:
    # T-790: set before torch is loaded, and only if the user has not set it themselves.
    for module, mine, want in (
        ("policy", None, "0"),
        ("policy", "7", "7"),
        ("learner", None, "0"),
    ):
        code = (
            f"import os, sys; import ai_goblin_gamer.player.{module}; "
            "print(os.environ['KMP_BLOCKTIME'])"
        )
        env = {k: v for k, v in __import__("os").environ.items() if k != "KMP_BLOCKTIME"}
        if mine is not None:
            env["KMP_BLOCKTIME"] = mine
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
        )
        assert done.stdout.strip() == want


def test_a_policy_is_read_and_saved_though_its_file_is_busy_for_a_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-797: Play reads the file practice saves every little while; on Windows neither can
    # touch it while the other has it open. "Try a new run" then sometimes did nothing.
    path = tmp_path / "learning.pt"
    left = {"load": 2, "replace": 2}
    load, replace = torch.load, os.replace

    def busy_load(*args: Any, **options: Any) -> Any:
        if left["load"]:
            left["load"] -= 1
            raise PermissionError("in use")
        return load(*args, **options)

    def busy_replace(*args: Any, **options: Any) -> None:
        if left["replace"]:
            left["replace"] -= 1
            raise PermissionError("in use")
        replace(*args, **options)

    monkeypatch.setattr(torch, "load", busy_load)
    monkeypatch.setattr(os, "replace", busy_replace)
    Policy(17).save(path)
    assert Policy.load(path).moves == 17
    assert left == {"load": 0, "replace": 0}
