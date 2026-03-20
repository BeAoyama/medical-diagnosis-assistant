"""Pytest configuration and fixtures."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def mock_patient_info():
    """Create a mock patient info object."""
    from src.models.patient_info import PatientInfo, SeverityLevel

    return PatientInfo(
        age=35,
        gender="male",
        symptoms=["fever", "cough", "fatigue"],
        symptom_duration="3 days",
        medical_history=[],
        medications=[],
        allergies=[],
        severity=SeverityLevel.MODERATE,
    )


@pytest.fixture
def mock_claude_client():
    """Create a mock Claude client."""
    mock_client = MagicMock()
    mock_client.generate.return_value = "Mock response"
    mock_client.generate_structured.return_value = {
        "symptom_analysis": "Mock analysis",
        "hypotheses": [
            {
                "disease_name": "Common Cold",
                "confidence": 0.7,
                "matching_symptoms": ["fever", "cough"],
                "missing_symptoms": [],
                "reasoning": "Matches typical presentation",
                "severity": "mild",
            }
        ],
        "urgency_level": "consultation",
        "red_flags": [],
        "recommended_next_steps": ["Rest and fluids"],
    }
    return mock_client


@pytest.fixture
def mock_settings():
    """Create mock settings."""
    from src.config import Settings

    # Set required env var
    os.environ["ANTHROPIC_API_KEY"] = "test_key_for_testing"

    return Settings(
        anthropic_api_key="test_key",
        default_model="claude-3-5-sonnet-20241022",
        max_tokens=4096,
        temperature=0.7,
        log_level="INFO",
    )
