"""Optional agent/transport integrations. Core imports never load vendor SDKs."""

from .conversation import (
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
