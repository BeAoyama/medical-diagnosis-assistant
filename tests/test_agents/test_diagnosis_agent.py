"""Tests for DiagnosisAgent."""

import pytest

from src.agents.diagnosis_agent import DiagnosisAgent
from src.models.agent_message import AgentMessage, MessageType
from src.models.patient_info import PatientInfo, SeverityLevel


@pytest.mark.asyncio
async def test_diagnosis_agent_initialization():
    """Test that DiagnosisAgent initializes correctly."""
    agent = DiagnosisAgent()
    assert agent.name == "DiagnosisAgent"
    assert MessageType.PATIENT_INFO in agent.required_input_types
    assert agent.output_type == MessageType.DIAGNOSIS_RESULT


@pytest.mark.asyncio
async def test_diagnosis_agent_can_process(mock_patient_info):
    """Test that DiagnosisAgent can process patient info messages."""
    agent = DiagnosisAgent()

    message = AgentMessage(
        message_type=MessageType.PATIENT_INFO,
        sender="Test",
        recipient="DiagnosisAgent",
        payload=mock_patient_info.model_dump(),
    )

    assert agent.can_process(message)


@pytest.mark.asyncio
async def test_diagnosis_agent_emergency_handling(mock_patient_info):
    """Test that DiagnosisAgent handles emergency symptoms correctly."""
    agent = DiagnosisAgent()
    mock_patient_info.symptoms = ["chest pain", "shortness of breath"]
    mock_patient_info.severity = SeverityLevel.EMERGENCY

    message = AgentMessage(
        message_type=MessageType.PATIENT_INFO,
        sender="Test",
        recipient="DiagnosisAgent",
        payload=mock_patient_info.model_dump(),
    )

    result = await agent.process(message)

    assert result.message_type == MessageType.DIAGNOSIS_RESULT
    assert result.payload["urgency_level"] == "immediate"


@pytest.mark.asyncio
async def test_diagnosis_agent_system_prompt(mock_patient_info):
    """Test that system prompt is built correctly."""
    agent = DiagnosisAgent()
    context = {"patient_info": mock_patient_info.model_dump()}

    prompt = agent._build_system_prompt(context)

    assert "DiagnosisAgent" in prompt
    assert "ANALYZE SYMPTOMS" in prompt
    assert "GENERATE HYPOTHESES" in prompt
    assert "ASSESS URGENCY" in prompt


def test_diagnosis_agent_output_schema():
    """Test that output schema is correctly defined."""
    agent = DiagnosisAgent()
    schema = agent._get_output_schema()

    assert schema["type"] == "object"
    assert "symptom_analysis" in schema["properties"]
    assert "hypotheses" in schema["properties"]
    assert "urgency_level" in schema["properties"]
    assert "red_flags" in schema["properties"]
