"""T-713: the lab's work is the same whatever the hash seed.

Python gives each run a hash seed (``PYTHONHASHSEED``), and the order a set of strings is gone
through follows it. Before T-713, on Python 3.11, the whole practice-game demonstration (seed 13,
``WHOLE``) played 121,929, 122,569 or 123,209 frames depending on it: a set of situations was
summed in its own order, and a sum of fractions in another order can differ in its last bit.
Here the same demonstration runs in a fresh Python for each of four hash seeds, on whatever
Python runs the suite, and every run must play the same frames, make the same requests and
record the same findings.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# The demonstration's own tests: the counting practice game (Counted), WHOLE, and the digests.
DEMONSTRATION_TESTS = ROOT / "tests" / "unit" / "player" / "test_demonstration.py"
PATHS = ("practice", "tests/contract", "tests/bizhawk", "tests/helpers", "packaging")  # as pytest
HASH_SEEDS = ("0", "1", "2", "3")
TIMEOUT_S = 600

# Run in a fresh Python: the seed-13 WHOLE demonstration, counted as test_demonstration's T8
# counts it, said as one line of JSON.
WHOLE_DEMONSTRATION = """
import importlib.util, json, sys

spec = importlib.util.spec_from_file_location("t713_demonstration", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)
game = tests.Counted(13)
game.connect()
frames = []
game.watch_frames(lambda _frame, count: frames.append(count))
tests.bring_to_play(game)  # T-751b: the test stands in for the user
demo = tests.demonstrate(game, settings=tests.WHOLE)
findings = [f"{f.subject}\\t{f.claim}" for f in demo.notebook]
print(json.dumps({
    "complete": demo.complete,
    "frames": sum(frames),
    "played": game.played,
    "requests": dict(sorted(game.requests.items())),
    "steps": tests.digest([tests.same_ids(s.text()) for s in demo.steps]),
    "findings": len(findings),
    "findings digest": tests.digest(findings),
}))
"""


def run_with_hash_seed(seed: str, code: str, *args: str) -> dict[str, Any]:
    """Run ``code`` in a fresh Python with this hash seed; what it printed last, as JSON."""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(ROOT / p) for p in PATHS), *filter(None, [env.get("PYTHONPATH")])]
    )
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
        env=env,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr
    said: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return said


def test_t1_the_whole_demonstration_is_the_same_under_every_hash_seed() -> None:
    """T1 (AC 1): seed 13, WHOLE, under PYTHONHASHSEED 0, 1, 2 and 3: the same frames, the same
    request counts, the same steps and the same findings each time."""
    with ThreadPoolExecutor(len(HASH_SEEDS)) as pool:
        runs = list(
            pool.map(
                lambda seed: run_with_hash_seed(
                    seed, WHOLE_DEMONSTRATION, str(DEMONSTRATION_TESTS)
                ),
                HASH_SEEDS,
            )
        )
    first = runs[0]
    assert first["complete"]
    assert first["frames"] == first["played"] > 0
    assert first["findings"] > 0
    for seed, run in zip(HASH_SEEDS[1:], runs[1:], strict=True):
        assert run["frames"] == first["frames"], f"PYTHONHASHSEED={seed}"
        assert run["requests"] == first["requests"], f"PYTHONHASHSEED={seed}"
        assert run["steps"] == first["steps"], f"PYTHONHASHSEED={seed}"
        assert run["findings digest"] == first["findings digest"], f"PYTHONHASHSEED={seed}"
        assert run == first, f"PYTHONHASHSEED={seed}"
