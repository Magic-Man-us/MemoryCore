"""Optional agent/transport integrations. Core imports never load vendor SDKs."""

from .conversation import (
    CapturedSegment,
    CaptureOutcome,
    CapturePolicy,
    CaptureReport,
    ConversationMemory,
    Exchange,
    RelevanceGate,
    RelevanceInput,
    RelevanceVerdict,
    Segment,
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
    "RelevanceGate",
    "RelevanceInput",
    "RelevanceVerdict",
    "Segment",
    "SessionContext",
    "SessionContextRequest",
    "SessionContextResponse",
    "Speaker",
    "TurnRequest",
]
