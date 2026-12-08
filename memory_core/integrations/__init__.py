"""Optional agent/transport integrations. Core imports never load vendor SDKs."""

from .conversation import (
    CapturedSegment,
    CaptureOutcome,
    CapturePolicy,
    CaptureReport,
    ConversationMemory,
    Exchange,
    ExchangeReport,
    JudgedSegment,
    RelevanceGate,
    RelevanceInput,
    RelevanceVerdict,
    Segment,
    SegmentOutcome,
    SelectionPolicy,
    Speaker,
    TurnRequest,
)
from .decisions import DecisionsRelevanceGate
from .session import (
    ContextUpdate,
    SessionContext,
    SessionContextRequest,
    SessionContextResponse,
)

__all__ = [
    "CaptureOutcome",
    "CapturePolicy",
    "CaptureReport",
    "CapturedSegment",
    "ContextUpdate",
    "ConversationMemory",
    "DecisionsRelevanceGate",
    "Exchange",
    "ExchangeReport",
    "JudgedSegment",
    "RelevanceGate",
    "RelevanceInput",
    "RelevanceVerdict",
    "Segment",
    "SegmentOutcome",
    "SelectionPolicy",
    "SessionContext",
    "SessionContextRequest",
    "SessionContextResponse",
    "Speaker",
    "TurnRequest",
]
