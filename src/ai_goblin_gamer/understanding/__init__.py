"""Understanding: findings about the game, their confidence and their evidence."""

from ai_goblin_gamer.understanding.candidates import Candidate, CandidateKind, find_candidates
from ai_goblin_gamer.understanding.controls import ControlEffect, Press, learn_controls
from ai_goblin_gamer.understanding.ending import EndingLook, EndingOutcome, look_for_ending
from ai_goblin_gamer.understanding.events import (
    Change,
    EventKind,
    Occurrence,
    candidate_series,
    find_events,
    value_series,
)
from ai_goblin_gamer.understanding.findings import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Verdict,
    allowed_confidence,
)
from ai_goblin_gamer.understanding.finish import (
    END_OF_GAME,
    END_OF_LEVEL,
    Progress,
    Rejudged,
    Rise,
    end_of_game_not_seen,
    end_of_level,
    end_of_level_not_found,
    find_progress,
    rejudge_end_of_level,
)
from ai_goblin_gamer.understanding.hits import HIT_KIND, HITS, find_hit_kinds
from ai_goblin_gamer.understanding.mapping import (
    MappingReport,
    MappingSettings,
    lab_inputs,
    map_game,
)
from ai_goblin_gamer.understanding.measuring import (
    ActionResult,
    LabTest,
    MomentResult,
    Watched,
    run_lab_test,
    watch_role,
    watched_at,
)
from ai_goblin_gamer.understanding.notebook import (
    Notebook,
    evidence_from_record,
    evidence_to_record,
    finding_from_record,
    finding_to_record,
)
from ai_goblin_gamer.understanding.places import value_places
from ai_goblin_gamer.understanding.play_rules import (
    CheckOutcome as RuleCheckOutcome,
)
from ai_goblin_gamer.understanding.play_rules import (
    Condition,
    Goal,
    PlayRule,
    RuleBook,
    RuleChange,
    RuleCheck,
    check_rule,
    make_rule,
)
from ai_goblin_gamer.understanding.relationships import (
    RelationKind,
    Relationship,
    find_relationships,
)
from ai_goblin_gamer.understanding.roles import Role, name_values, record_roles, role_place
from ai_goblin_gamer.understanding.settings import (
    SETTING,
    SETTINGS,
    Choice,
    find_settings,
    tap_steps,
)
from ai_goblin_gamer.understanding.stages import STAGE, STAGES, find_stages
from ai_goblin_gamer.understanding.starting import PLAY_START, PlayStart, StartPress, reach_play

__all__ = [
    "END_OF_GAME",
    "END_OF_LEVEL",
    "HITS",
    "HIT_KIND",
    "PLAY_START",
    "SETTING",
    "SETTINGS",
    "STAGE",
    "STAGES",
    "ActionResult",
    "Candidate",
    "CandidateKind",
    "Change",
    "Choice",
    "Condition",
    "Confidence",
    "ControlEffect",
    "EndingLook",
    "EndingOutcome",
    "EventKind",
    "Evidence",
    "EvidenceKind",
    "Finding",
    "Goal",
    "Judgement",
    "LabTest",
    "MappingReport",
    "MappingSettings",
    "MomentResult",
    "Notebook",
    "Occurrence",
    "PlayRule",
    "PlayStart",
    "Press",
    "Progress",
    "Rejudged",
    "RelationKind",
    "Relationship",
    "Rise",
    "Role",
    "RuleBook",
    "RuleChange",
    "RuleCheck",
    "RuleCheckOutcome",
    "StartPress",
    "Verdict",
    "Watched",
    "allowed_confidence",
    "candidate_series",
    "check_rule",
    "end_of_game_not_seen",
    "end_of_level",
    "end_of_level_not_found",
    "evidence_from_record",
    "evidence_to_record",
    "find_candidates",
    "find_events",
    "find_hit_kinds",
    "find_progress",
    "find_relationships",
    "find_settings",
    "find_stages",
    "finding_from_record",
    "finding_to_record",
    "lab_inputs",
    "learn_controls",
    "look_for_ending",
    "make_rule",
    "map_game",
    "name_values",
    "reach_play",
    "record_roles",
    "rejudge_end_of_level",
    "role_place",
    "run_lab_test",
    "tap_steps",
    "value_places",
    "value_series",
    "watch_role",
    "watched_at",
]
