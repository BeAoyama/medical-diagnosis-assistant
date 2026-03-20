"""Data models for the medical diagnosis system."""

from .agent_message import AgentMessage, MessageType
from .diagnosis_result import (
    DiagnosisReport,
    DiagnosisResult,
    DiseaseHypothesis,
    ReflectionResult,
    RetrievalResult,
)
from .patient_info import PatientInfo, SeverityLevel

__all__ = [
    "PatientInfo",
    "SeverityLevel",
    "DiagnosisResult",
    "DiseaseHypothesis",
    "RetrievalResult",
    "ReflectionResult",
    "DiagnosisReport",
    "AgentMessage",
    "MessageType",
]
