"""Challenges: what the lab is asked to do, and the rules it must keep (DESIGN.md §3.5)."""

from ai_goblin_gamer.challenges.model import (
    NO_CHEATS,
    Challenge,
    Finish,
    Need,
    Rule,
    RuleKind,
    challenge_from_record,
    challenge_to_record,
    needs,
    offer_finishes,
    offer_rules,
)
from ai_goblin_gamer.challenges.referee import Outcome, RunRecord, Verdict, judge
from ai_goblin_gamer.challenges.runs import (
    POWER_ON,
    CountedRun,
    Player,
    ReplayProof,
    load_counted_runs,
    play_counted_run,
    prove_counted_run,
    save_counted_run,
)

__all__ = [
    "NO_CHEATS",
    "POWER_ON",
    "Challenge",
    "CountedRun",
    "Finish",
    "Need",
    "Outcome",
    "Player",
    "ReplayProof",
    "Rule",
    "RuleKind",
    "RunRecord",
    "Verdict",
    "challenge_from_record",
    "challenge_to_record",
    "judge",
    "load_counted_runs",
    "needs",
    "offer_finishes",
    "offer_rules",
    "play_counted_run",
    "prove_counted_run",
    "save_counted_run",
]
