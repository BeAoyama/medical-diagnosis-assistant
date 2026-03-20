"""Diagnosis Agent for initial symptom analysis and hypothesis generation."""

import json
from datetime import datetime
from typing import Any

from anthropic.types import MessageParam

from ..models.agent_message import AgentMessage, MessageType
from ..models.diagnosis_result import DiagnosisResult, DiseaseHypothesis
from ..models.patient_info import PatientInfo, SeverityLevel
from .base_agent import SequentialAgent


class DiagnosisAgent(SequentialAgent):
    """Agent responsible for initial diagnosis and hypothesis generation."""

    def __init__(self) -> None:
        """Initialize the Diagnosis Agent."""
        super().__init__("DiagnosisAgent")
        self.required_input_types = [MessageType.PATIENT_INFO]
        self.output_type = MessageType.DIAGNOSIS_RESULT

    def _get_specific_instructions(self, context: dict[str, Any]) -> str:
        """Get agent-specific instructions."""
        return """Your specific task is to:

1. ANALYZE SYMPTOMS:
   - Identify the key symptoms from the patient information
   - Consider symptom patterns and combinations
   - Note any unusual or concerning features

2. GENERATE HYPOTHESES:
   - Create 3-5 likely diagnoses based on symptoms
   - For each hypothesis, provide:
     * Disease name
     * Confidence level (0.0 to 1.0)
     * Which symptoms match
     * Which expected symptoms are missing
     * Reasoning for this hypothesis
     * Severity if this diagnosis is correct

3. ASSESS URGENCY:
   - Determine overall urgency level:
     * EMERGENCY: Seek immediate emergency care
     * URGENT: See a doctor within hours
     * CONSULTATION: See a doctor within days
     * ROUTINE: Schedule appointment when convenient

4. IDENTIFY RED FLAGS:
   - List any symptoms or patterns that are concerning
   - Note any symptoms that require immediate attention

5. RECOMMEND NEXT STEPS:
   - Immediate actions to consider
   - What information would be helpful to gather

Be thorough but focus on the most likely diagnoses first."""

    async def process(self, message: AgentMessage) -> AgentMessage:
        """
        Process patient information and generate initial diagnosis.

        Args:
            message: Message containing patient information

        Returns:
            Message with diagnosis result
        """
        try:
            patient_info = PatientInfo.model_validate(message.payload)
            context = {"patient_info": patient_info.model_dump()}

            # Check for emergency symptoms first
            if patient_info.has_emergency_symptoms() or patient_info.severity == SeverityLevel.EMERGENCY:
                return self._handle_emergency_case(message, patient_info, context)

            # Build prompt for diagnosis
            user_prompt = self._build_diagnosis_prompt(patient_info)

            system_prompt = self._build_system_prompt(context)
            messages = self._create_user_messages(user_prompt)

            # Get structured response from Claude
            output_schema = self._get_output_schema()
            response = self.claude_client.generate_structured(
                system_prompt=system_prompt,
                messages=messages,
                output_schema=output_schema,
            )

            # Build hypotheses
            hypotheses = [
                DiseaseHypothesis(**h) for h in response.get("hypotheses", [])
            ]

            diagnosis_result = DiagnosisResult(
                symptom_analysis=response.get("symptom_analysis", ""),
                hypotheses=hypotheses,
                urgency_level=response.get("urgency_level", "consultation"),
                red_flags=response.get("red_flags", []),
                recommended_next_steps=response.get("recommended_next_steps", []),
            )

            return self._create_response_message(
                message, MessageType.DIAGNOSIS_RESULT, diagnosis_result.model_dump()
            )

        except Exception as e:
            return self._create_error_message(message, f"Diagnosis failed: {str(e)}")

    def _handle_emergency_case(
        self, message: AgentMessage, patient_info: PatientInfo, context: dict[str, Any]
    ) -> AgentMessage:
        """Handle emergency cases with immediate routing."""
        emergency_hypothesis = DiseaseHypothesis(
            disease_name="Potential Medical Emergency",
            confidence=0.8,
            matching_symptoms=patient_info.symptoms,
            missing_symptoms=[],
            reasoning="Emergency symptoms detected - requires immediate medical evaluation",
            severity="emergency",
        )

        diagnosis_result = DiagnosisResult(
            symptom_analysis="Emergency symptoms present",
            hypotheses=[emergency_hypothesis],
            urgency_level="immediate",
            red_flags=patient_info.symptoms,
            recommended_next_steps=[
                "CALL EMERGENCY SERVICES (911 in US) IMMEDIATELY",
                "Do not drive yourself - have someone else drive or call ambulance",
                "Follow emergency dispatcher instructions",
                "Unlock front door for emergency responders",
            ],
        )

        return self._create_response_message(
            message, MessageType.DIAGNOSIS_RESULT, diagnosis_result.model_dump()
        )

    def _build_diagnosis_prompt(self, patient_info: PatientInfo) -> str:
        """Build the user prompt for diagnosis."""
        prompt = f"""Please analyze the following patient information and provide a diagnosis:

PATIENT INFORMATION:
-------------------
Age: {patient_info.age} years
Gender: {patient_info.gender}
Self-assessed severity: {patient_info.severity.value}

SYMPTOMS:
---------
{chr(10).join(f'- {s}' for s in patient_info.symptoms)}

Duration of symptoms: {patient_info.symptom_duration}

MEDICAL HISTORY:
---------------
{chr(10).join(f'- {h}' for h in patient_info.medical_history) if patient_info.medical_history else 'None reported'}

CURRENT MEDICATIONS:
-------------------
{chr(10).join(f'- {m}' for m in patient_info.medications) if patient_info.medications else 'None reported'}

ALLERGIES:
---------
{chr(10).join(f'- {a}' for a in patient_info.allergies) if patient_info.allergies else 'None reported'}

FAMILY HISTORY:
--------------
{chr(10).join(f'- {fh}' for fh in patient_info.family_history) if patient_info.family_history else 'None reported'}

ADDITIONAL NOTES:
----------------
{patient_info.additional_notes if patient_info.additional_notes else 'None'}

Please provide your analysis as a structured JSON response following the schema provided."""
        return prompt

    def _get_output_schema(self) -> dict[str, Any]:
        """Get the JSON schema for structured output."""
        return {
            "type": "object",
            "properties": {
                "symptom_analysis": {
                    "type": "string",
                    "description": "Detailed analysis of the reported symptoms"
                },
                "hypotheses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "disease_name": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                            "matching_symptoms": {"type": "array", "items": {"type": "string"}},
                            "missing_symptoms": {"type": "array", "items": {"type": "string"}},
                            "reasoning": {"type": "string"},
                            "severity": {"type": "string"}
                        },
                        "required": ["disease_name", "confidence", "matching_symptoms", "reasoning", "severity"]
                    }
                },
                "urgency_level": {
                    "type": "string",
                    "enum": ["immediate", "urgent", "consultation", "routine"]
                },
                "red_flags": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "recommended_next_steps": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            },
            "required": ["symptom_analysis", "hypotheses", "urgency_level", "red_flags", "recommended_next_steps"]
        }
