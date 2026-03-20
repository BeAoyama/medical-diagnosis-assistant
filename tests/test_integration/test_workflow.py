"""Integration tests for the full diagnosis workflow."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.orchestrator import DiagnosisOrchestrator
from src.models.patient_info import PatientInfo, SeverityLevel


@pytest.mark.asyncio
async def test_orchestrator_initialization():
    """Test that orchestrator initializes all agents."""
    orchestrator = DiagnosisOrchestrator()

    assert orchestrator.diagnosis_agent is not None
    assert orchestrator.retrieval_agent is not None
    assert orchestrator.reflection_agent is not None
    assert orchestrator.decision_agent is not None


def test_orchestrator_workflow_summary():
    """Test workflow summary."""
    orchestrator = DiagnosisOrchestrator()
    summary = orchestrator.get_workflow_summary()

    assert "DiagnosisAgent" in summary
    assert "RetrievalAgent" in summary
    assert "ReflectionAgent" in summary
    assert "DecisionAgent" in summary


@pytest.mark.asyncio
@patch("src.agents.diagnosis_agent.get_claude_client")
@patch("src.agents.retrieval_agent.get_claude_client")
@patch("src.agents.reflection_agent.get_claude_client")
@patch("src.agents.decision_agent.get_claude_client")
async def test_full_workflow_with_mocks(
    mock_decision_client, mock_reflection_client, mock_retrieval_client, mock_diagnosis_client
):
    """Test full workflow with mocked Claude clients."""

    # Setup mocks for diagnosis agent
    mock_diagnosis = MagicMock()
    mock_diagnosis.generate_structured.return_value = {
        "symptom_analysis": "Patient has respiratory symptoms",
        "hypotheses": [
            {
                "disease_name": "Common Cold",
                "confidence": 0.8,
                "matching_symptoms": ["fever", "cough"],
                "missing_symptoms": [],
                "reasoning": "Matches typical cold presentation",
                "severity": "mild",
            }
        ],
        "urgency_level": "consultation",
        "red_flags": [],
        "recommended_next_steps": ["Rest and fluids"],
    }
    mock_diagnosis_client.return_value = mock_diagnosis

    # Setup mocks for retrieval agent
    mock_retrieval = MagicMock()
    mock_retrieval.generate_structured.return_value = {
        "supporting_evidence": {
            "Common Cold": [
                {
                    "source": "Medical Knowledge",
                    "text": "Common cold is a viral infection",
                    "relevance_score": 0.9,
                }
            ]
        },
        "symptom_disease_matches": {"fever": ["Cold", "Flu"], "cough": ["Cold", "Bronchitis"]},
        "differential_diagnosis_considerations": ["Influenza", "COVID-19"],
    }
    mock_retrieval_client.return_value = mock_retrieval

    # Setup mocks for reflection agent
    mock_reflection = MagicMock()
    mock_reflection.generate_structured.return_value = {
        "diagnosis_valid": True,
        "confidence_adjustments": {},
        "potential_hallucinations": [],
        "missing_information": ["Duration of fever"],
        "recommended_tests": [],
        "concerns": [],
        "overall_confidence": 0.75,
    }
    mock_reflection_client.return_value = mock_reflection

    # Setup mocks for decision agent
    mock_decision = MagicMock()
    mock_decision.generate_structured.return_value = {
        "primary_diagnosis": "Common Cold",
        "differential_diagnoses": ["Influenza", "COVID-19"],
        "confidence_level": "medium",
        "urgency_assessment": "consultation recommended within few days",
        "summary": "Patient likely has a common cold based on symptoms",
        "detailed_explanation": "The combination of fever and cough...",
        "treatment_recommendations": [
            {
                "category": "Symptom Relief",
                "recommendation": "Rest and increase fluid intake",
                "priority": "immediate",
                "explanation": "Helps body fight infection",
            }
        ],
        "recommended_tests": ["Consider COVID-19 test if symptoms persist"],
        "lifestyle_recommendations": ["Rest", "Hydration"],
        "warnings": ["Seek care if symptoms worsen"],
        "follow_up_recommendations": "Follow up with primary care in 3-5 days if no improvement",
    }
    mock_decision_client.return_value = mock_decision

    # Create patient info
    patient_info = PatientInfo(
        age=30,
        gender="male",
        symptoms=["fever", "cough"],
        symptom_duration="2 days",
        severity=SeverityLevel.MODERATE,
    )

    # Run orchestrator
    orchestrator = DiagnosisOrchestrator()
    report = await orchestrator.diagnose(patient_info)

    # Verify report
    assert report.primary_diagnosis == "Common Cold"
    assert len(report.differential_diagnoses) > 0
    assert len(report.treatment_recommendations) > 0


@pytest.mark.asyncio
async def test_patient_info_model_validation():
    """Test PatientInfo model validation."""
    patient = PatientInfo(
        age=25,
        gender="female",
        symptoms=["headache", "nausea"],
        symptom_duration="1 day",
        severity=SeverityLevel.MILD,
    )

    assert patient.age == 25
    assert patient.gender == "female"
    assert len(patient.symptoms) == 2
    assert patient.symptom_duration == "1 day"
    assert patient.severity == SeverityLevel.MILD

    # Test emergency detection
    assert not patient.has_emergency_symptoms()

    patient_emergency = PatientInfo(
        age=40,
        gender="male",
        symptoms=["chest pain", "shortness of breath"],
        symptom_duration="1 hour",
        severity=SeverityLevel.EMERGENCY,
    )

    assert patient_emergency.has_emergency_symptoms()


@pytest.mark.asyncio
async def test_knowledge_base_loading():
    """Test knowledge base loads correctly."""
    from src.knowledge import get_knowledge_base

    kb = get_knowledge_base()

    # Should have loaded diseases
    assert len(kb.get_all_diseases()) > 0

    # Should have loaded symptoms
    assert len(kb.get_all_symptoms()) > 0

    # Test disease lookup
    disease = kb.get_disease("Common Cold")
    assert disease is not None
    assert "symptoms" in disease

    # Test symptom-based disease search
    matches = kb.find_diseases_by_symptoms(["fever", "cough"])
    assert len(matches) > 0
