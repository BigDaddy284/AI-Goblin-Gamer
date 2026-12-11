"""Cheats: made from the lab's own findings, tested before they are trusted."""

from ai_goblin_gamer.cheats.engine import CheatEngine, CheatsOff, CheatsOnError
from ai_goblin_gamer.cheats.exploring import Recheck, explore_with_cheats, recheck_without_cheats
from ai_goblin_gamer.cheats.lives import (
    INFINITE_LIVES,
    LIVES_TRIES,
    LivesSearch,
    LivesTest,
    infinite_lives,
    search_lives,
)
from ai_goblin_gamer.cheats.model import (
    MAX_CHEAT_BYTES,
    Cheat,
    CheatKind,
    CheatStatus,
    cheat_from_record,
    cheat_id,
    cheat_to_record,
    load_cheats,
    make_cheat,
    save_cheats,
)
from ai_goblin_gamer.cheats.proposals import propose_cheats
from ai_goblin_gamer.cheats.relationship_checks import (
    CheckOutcome,
    RelationshipCheck,
    check_limits,
    check_relationship,
)
from ai_goblin_gamer.cheats.running_out import RunOut, RunOutOutcome, find_running_out_costs
from ai_goblin_gamer.cheats.scouting import (
    ScoutingRun,
    ScoutSettings,
    load_scouting_runs,
    save_scouting_run,
    scout,
)
from ai_goblin_gamer.cheats.setback import (
    NO_SETBACK,
    SETBACK_TEST,
    SETBACK_TEST_MORE,
    SetbackTest,
    setback_hold,
    setback_holds,
    test_setback_hold,
)
from ai_goblin_gamer.cheats.testing import CheatTest, try_cheat
from ai_goblin_gamer.understanding.places import value_places

__all__ = [
    "INFINITE_LIVES",
    "LIVES_TRIES",
    "MAX_CHEAT_BYTES",
    "NO_SETBACK",
    "SETBACK_TEST",
    "SETBACK_TEST_MORE",
    "Cheat",
    "CheatEngine",
    "CheatKind",
    "CheatStatus",
    "CheatTest",
    "CheatsOff",
    "CheatsOnError",
    "CheckOutcome",
    "LivesSearch",
    "LivesTest",
    "Recheck",
    "RelationshipCheck",
    "RunOut",
    "RunOutOutcome",
    "ScoutSettings",
    "ScoutingRun",
    "SetbackTest",
    "cheat_from_record",
    "cheat_id",
    "cheat_to_record",
    "check_limits",
    "check_relationship",
    "explore_with_cheats",
    "find_running_out_costs",
    "infinite_lives",
    "load_cheats",
    "load_scouting_runs",
    "make_cheat",
    "propose_cheats",
    "recheck_without_cheats",
    "save_cheats",
    "save_scouting_run",
    "scout",
    "search_lives",
    "setback_hold",
    "setback_holds",
    "test_setback_hold",
    "try_cheat",
    "value_places",
]
