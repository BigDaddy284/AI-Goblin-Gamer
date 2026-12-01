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

__all__ = [
    "NO_CHEATS",
    "Challenge",
    "Finish",
    "Need",
    "Outcome",
    "Rule",
    "RuleKind",
    "RunRecord",
    "Verdict",
    "challenge_from_record",
    "challenge_to_record",
    "judge",
    "needs",
    "offer_finishes",
    "offer_rules",
]
