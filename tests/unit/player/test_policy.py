"""T-764: the network that plays: pictures in, a move for each out; kept in a file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.policy import Policy, PolicyError, best_device, describe_engine

SRC = Path(__file__).parents[3] / "src" / "ai_goblin_gamer"


def pictures(count: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (count, 4, 84, 84), dtype=np.uint8)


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
        np.zeros((4, 84, 84), np.uint8),
        np.zeros((2, 3, 84, 84), np.uint8),
        np.zeros((2, 4, 84, 80), np.uint8),
        np.zeros((2, 4, 84, 84), np.float32),
        np.zeros((0, 4, 84, 84), np.uint8),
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
