import re
from importlib.metadata import version

import ai_goblin_gamer

# PEP 440 public version (simplified: release, optional pre/post/dev segments).
PEP440 = re.compile(
    r"^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$",
)


def test_package_imports() -> None:
    assert isinstance(ai_goblin_gamer.__version__, str)


def test_version_is_pep440() -> None:
    assert PEP440.match(ai_goblin_gamer.__version__), ai_goblin_gamer.__version__


def test_version_matches_metadata() -> None:
    assert version("ai-goblin-gamer") == ai_goblin_gamer.__version__
