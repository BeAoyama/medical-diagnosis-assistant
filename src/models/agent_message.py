"""Agent communication message models."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class MessageType(str, Enum):
    """Types of messages between agents."""

    PATIENT_INFO = "patient_info"
    DIAGNOSIS_REQUEST = "diagnosis_request"
    DIAGNOSIS_RESULT = "diagnosis_result"
    RETRIEVAL_REQUEST = "retrieval_request"
    RETRIEVAL_RESULT = "retrieval_result"
    REFLECTION_REQUEST = "reflection_request"
    REFLECTION_RESULT = "reflection_result"
    DECISION_REQUEST = "decision_request"
    DECISION_RESULT = "decision_result"
    ERROR = "error"


class AgentMessage(BaseModel):
    """Standard message format for agent communication."""

    message_type: MessageType = Field(..., description="Type of this message")
    sender: str = Field(..., description="Agent sending this message")
    recipient: str = Field(..., description="Intended recipient agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="When message was sent")

    payload: dict = Field(
        default_factory=dict, description="Message payload (varies by type)"
    )
    correlation_id: str | None = Field(
        default=None, description="ID to correlate related messages"
    )
    metadata: dict = Field(
        default_factory=dict, description="Additional metadata"
    )

    class Config:
        use_enum_values = True
