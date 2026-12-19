"""Build the shipped value maps from an installed stable-retro (T-762). Run by hand:

    python packaging/make_value_maps.py

in an environment with stable-retro installed; the output is committed. It copies each
game's ``data.json`` and ``scenario.json`` under the fingerprint in its ``rom.sha`` and
nothing else: no saved states, no scripts, no notes, and no game's name (a folder's name is
used only to tell which system it is for)."""

import importlib
import importlib.metadata
import json
import sys
from pathlib import Path

SYSTEMS = {"Nes": "nes"}  # the ending of a library folder's name -> our file's name
OUT = Path(__file__).parent.parent / "src" / "ai_goblin_gamer" / "value_maps"


def main() -> int:
    library = importlib.import_module("stable_retro")  # not a dependency of the app

    version = importlib.metadata.version("stable-retro")
    dist = importlib.metadata.distribution("stable-retro")
    data = Path(str(library.__file__)).parent / "data" / "stable"
    OUT.mkdir(exist_ok=True)
    for ending, name in SYSTEMS.items():
        games: dict[str, object] = {}
        for folder in sorted(data.iterdir()):
            if folder.name.removesuffix("-v0").rsplit("-", 1)[-1] != ending:
                continue
            maps = {
                part: json.loads((folder / f"{part}.json").read_text())
                for part in ("data", "scenario")
            }
            for key in (folder / "rom.sha").read_text().split():
                games[key.lower()] = maps
        text = json.dumps(
            {"source": f"stable-retro {version}", "games": dict(sorted(games.items()))}
        )
        (OUT / f"{name}.json").write_text(text + "\n", encoding="utf-8")
        print(f"{name}: {len(games)} maps")
    licence = next(f for f in dist.files or [] if f.name == "LICENSES.md")
    (OUT / "LICENSE.md").write_text(licence.read_text(encoding="utf-8"), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
