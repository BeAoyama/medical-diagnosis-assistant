"""Patient information data models."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SeverityLevel(str, Enum):
    """Severity level for patient symptoms."""

    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    EMERGENCY = "emergency"


class PatientInfo(BaseModel):
    """Comprehensive patient information for diagnosis."""

    age: int = Field(..., ge=0, le=150, description="Patient age in years")
    gender: str = Field(..., description="Patient gender (male/female/other)")
    symptoms: list[str] = Field(
        ..., min_length=1, description="List of current symptoms reported by patient"
    )
    symptom_duration: str = Field(
        ..., description="Duration of symptoms (e.g., '2 days', '1 week')"
    )
    medical_history: list[str] = Field(
        default_factory=list, description="Known medical conditions and past diagnoses"
    )
    medications: list[str] = Field(
        default_factory=list, description="Current medications and supplements"
    )
    allergies: list[str] = Field(
        default_factory=list, description="Known allergies (medications, food, etc.)"
    )
    family_history: list[str] = Field(
        default_factory=list, description="Relevant family medical history"
    )
    additional_notes: str = Field(
        default="", description="Any additional information or context"
    )
    severity: SeverityLevel = Field(
        default=SeverityLevel.MODERATE, description="Self-assessed severity level"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now, description="When this information was collected"
    )

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        """Normalize gender input."""
        v_lower = v.lower().strip()
        valid_genders = {"male", "female", "other", "non-binary", "prefer not to say"}
        if v_lower not in valid_genders:
            # Map common variations
            gender_map = {
                "m": "male",
                "f": "female",
                "man": "male",
                "woman": "female",
            }
            v_lower = gender_map.get(v_lower, v_lower)
        return v_lower

    def get_severity_score(self) -> int:
        """Convert severity level to numeric score (1-4)."""
        scores = {
            SeverityLevel.MILD: 1,
            SeverityLevel.MODERATE: 2,
            SeverityLevel.SEVERE: 3,
            SeverityLevel.EMERGENCY: 4,
        }
        return scores.get(self.severity, 2)

    def has_emergency_symptoms(self) -> bool:
        """Check if patient has emergency-level symptoms."""
        emergency_keywords = [
            "chest pain",
            "difficulty breathing",
            "shortness of breath",
            "severe bleeding",
            "loss of consciousness",
            "fainting",
            "slurred speech",
            "paralysis",
            "severe burn",
            "suicidal",
        ]
        symptoms_lower = " ".join(self.symptoms).lower()
        return any(keyword in symptoms_lower for keyword in emergency_keywords)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}
