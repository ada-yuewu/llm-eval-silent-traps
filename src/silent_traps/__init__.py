"""Small, typed checks for paired language model evaluations."""

from .cache import KVSlot, check_splice, check_suffix
from .calibration import (
    CalibrationAudit,
    CalibrationMetrics,
    CalibrationPair,
    FlipRates,
    Scores,
    audit_calibration,
)
from .cascade import Trace, audit_cascade
from .controls import (
    DirectionAudit,
    RuleCase,
    ShortcutAudit,
    audit_directions,
    audit_shortcuts,
)
from .gqa_interference import GQAAudit, Intervention, audit_gqa
from .history import HistoryAudit, Observation, audit_histories
from .interactions import InteractionAudit, Margins, audit_interaction
from .phantom_fix import PhantomFixAudit, Transition, audit_phantom_fix
from .readout import ReadoutAudit, compare_readouts, round_bfloat16

__all__ = [
    "CalibrationAudit",
    "CalibrationMetrics",
    "CalibrationPair",
    "DirectionAudit",
    "FlipRates",
    "GQAAudit",
    "HistoryAudit",
    "InteractionAudit",
    "Intervention",
    "KVSlot",
    "Margins",
    "Observation",
    "PhantomFixAudit",
    "ReadoutAudit",
    "RuleCase",
    "Scores",
    "ShortcutAudit",
    "Trace",
    "Transition",
    "audit_calibration",
    "audit_cascade",
    "audit_directions",
    "audit_gqa",
    "audit_histories",
    "audit_interaction",
    "audit_phantom_fix",
    "audit_shortcuts",
    "check_splice",
    "check_suffix",
    "compare_readouts",
    "round_bfloat16",
]
