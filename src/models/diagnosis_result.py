"""Diagnosis result data models."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DiseaseHypothesis(BaseModel):
    """A single disease hypothesis with confidence and evidence."""

    disease_name: str = Field(..., description="Name of the suspected disease/condition")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence level (0.0 to 1.0)"
    )
    matching_symptoms: list[str] = Field(
        ..., description="Symptoms that match this diagnosis"
    )
    missing_symptoms: list[str] = Field(
        default_factory=list, description="Expected symptoms not reported"
    )
    reasoning: str = Field(..., description="Explanation for this hypothesis")
    severity: str = Field(
        ..., description="Severity if this diagnosis is correct (mild/moderate/severe)"
    )


class DiagnosisResult(BaseModel):
    """Result from the Diagnosis Agent."""

    agent_name: str = Field(default="DiagnosisAgent", description="Name of the producing agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="When diagnosis was made")

    symptom_analysis: str = Field(..., description="Analysis of reported symptoms")
    hypotheses: list[DiseaseHypothesis] = Field(
        ..., min_length=1, description="Ordered list of disease hypotheses"
    )
    urgency_level: str = Field(
        ..., description="Urgency level (immediate/urgent/consultation/routine)"
    )
    red_flags: list[str] = Field(
        default_factory=list, description="Any concerning symptoms requiring attention"
    )
    recommended_next_steps: list[str] = Field(
        ..., description="Immediate actions to consider"
    )

    def get_top_hypothesis(self) -> DiseaseHypothesis | None:
        """Get the highest confidence hypothesis."""
        if self.hypotheses:
            return max(self.hypotheses, key=lambda h: h.confidence)
        return None


class MedicalEvidence(BaseModel):
    """A piece of medical evidence from the knowledge base."""

    source: str = Field(..., description="Source of evidence (e.g., guideline name)")
    text: str = Field(..., description="Evidence text or excerpt")
    relevance_score: float = Field(
        ..., ge=0.0, le=1.0, description="Relevance to current case"
    )
    url: str | None = Field(default=None, description="Optional URL to full source")


class RetrievalResult(BaseModel):
    """Result from the Retrieval Agent."""

    agent_name: str = Field(default="RetrievalAgent", description="Name of the producing agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="When retrieval was done")

    supporting_evidence: dict[str, list[MedicalEvidence]] = Field(
        ..., description="Evidence supporting each hypothesis"
    )
    symptom_disease_matches: dict[str, list[str]] = Field(
        ..., description="Symptom to possible disease mappings"
    )
    differential_diagnosis_considerations: list[str] = Field(
        ..., description="Alternative diagnoses to consider"
    )
    clinical_guidelines: list[MedicalEvidence] = Field(
        ..., description="Relevant clinical guideline excerpts"
    )


class ReflectionResult(BaseModel):
    """Result from the Reflection Agent."""

    agent_name: str = Field(default="ReflectionAgent", description="Name of the producing agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="When reflection was done")

    diagnosis_valid: bool = Field(..., description="Whether diagnosis appears valid")
    confidence_adjustments: dict[str, float] = Field(
        ..., description="Adjusted confidence scores for hypotheses"
    )
    potential_hallucinations: list[str] = Field(
        default_factory=list, description="Possible hallucinated information"
    )
    missing_information: list[str] = Field(
        ..., description="Important information that is missing"
    )
    recommended_tests: list[str] = Field(
        ..., description="Tests that could confirm/refute diagnosis"
    )
    concerns: list[str] = Field(
        default_factory=list, description="Any concerns about the diagnosis"
    )
    overall_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Overall confidence in the diagnosis"
    )


class TreatmentRecommendation(BaseModel):
    """A treatment or management recommendation."""

    category: str = Field(..., description="Category (medication/lifestyle/referral/etc)")
    recommendation: str = Field(..., description="Specific recommendation")
    priority: str = Field(..., description="Priority (immediate/short-term/long-term)")
    explanation: str = Field(..., description="Why this is recommended")


class DiagnosisReport(BaseModel):
    """Final diagnosis report from the Decision Agent."""

    agent_name: str = Field(default="DecisionAgent", description="Name of the producing agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="When report was generated")

    primary_diagnosis: str = Field(..., description="Most likely diagnosis")
    differential_diagnoses: list[str] = Field(
        ..., description="Alternative diagnoses to consider"
    )
    confidence_level: str = Field(..., description="Overall confidence (low/medium/high)")
    urgency_assessment: str = Field(..., description="How urgently patient should seek care")

    summary: str = Field(..., description="Brief summary of findings")
    detailed_explanation: str = Field(..., description="Detailed explanation of diagnosis")

    treatment_recommendations: list[TreatmentRecommendation] = Field(
        ..., description="Recommended treatments and management"
    )
    recommended_tests: list[str] = Field(..., description="Suggested diagnostic tests")
    lifestyle_recommendations: list[str] = Field(
        ..., description="Lifestyle changes to consider"
    )

    warnings: list[str] = Field(
        default_factory=list, description="Important warnings and contraindications"
    )
    follow_up_recommendations: str = Field(..., description="When and how to follow up")

    def format_for_display(self) -> str:
        """Format the report for CLI display."""
        sections = [
            "=" * 60,
            "MEDICAL DIAGNOSIS REPORT",
            "=" * 60,
            "",
            f"Generated: {self.timestamp.strftime('%Y-%m-%d %H:%M')}",
            "",
            "⚠️  DISCLAIMER: This report is for informational purposes only.",
            "It is NOT a substitute for professional medical advice, diagnosis,",
            "or treatment. Always consult a qualified healthcare provider.",
            "",
            "=" * 60,
            "",
            "PRIMARY DIAGNOSIS",
            "-" * 60,
            f"{self.primary_diagnosis}",
            f"Confidence: {self.confidence_level}",
            f"Urgency: {self.urgency_assessment}",
            "",
            "=" * 60,
            "",
            "SUMMARY",
            "-" * 60,
            self.summary,
            "",
            "=" * 60,
            "",
            "DETAILED EXPLANATION",
            "-" * 60,
            self.detailed_explanation,
            "",
            "=" * 60,
            "",
            "TREATMENT RECOMMENDATIONS",
            "-" * 60,
        ]

        for rec in self.treatment_recommendations:
            sections.append(f"\n[{rec.priority.upper()}] {rec.category}")
            sections.append(f"  {rec.recommendation}")
            sections.append(f"  Reason: {rec.explanation}")

        sections.extend([
            "",
            "=" * 60,
            "",
            "RECOMMENDED TESTS",
            "-" * 60,
        ])

        for test in self.recommended_tests:
            sections.append(f"  • {test}")

        sections.extend([
            "",
            "=" * 60,
            "",
            "LIFESTYLE RECOMMENDATIONS",
            "-" * 60,
        ])

        for rec in self.lifestyle_recommendations:
            sections.append(f"  • {rec}")

        if self.warnings:
            sections.extend([
                "",
                "=" * 60,
                "",
                "⚠️  WARNINGS",
                "-" * 60,
            ])
            for warning in self.warnings:
                sections.append(f"  ⚠️  {warning}")

        sections.extend([
            "",
            "=" * 60,
            "",
            "FOLLOW-UP",
            "-" * 60,
            self.follow_up_recommendations,
            "",
            "=" * 60,
        ])

        return "\n".join(sections)
