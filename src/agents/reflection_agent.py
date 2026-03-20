"""Reflection Agent for validating diagnosis and detecting hallucinations."""

from typing import Any

from anthropic.types import MessageParam

from ..models.agent_message import AgentMessage, MessageType
from ..models.diagnosis_result import DiagnosisResult, ReflectionResult, RetrievalResult
from .base_agent import SequentialAgent


class ReflectionAgent(SequentialAgent):
    """Agent responsible for validating diagnosis and detecting potential issues."""

    def __init__(self) -> None:
        """Initialize the Reflection Agent."""
        super().__init__("ReflectionAgent")
        self.required_input_types = [MessageType.REFLECTION_REQUEST]
        self.output_type = MessageType.REFLECTION_RESULT

    def _get_specific_instructions(self, context: dict[str, Any]) -> str:
        """Get agent-specific instructions."""
        return """Your specific task is to:

1. VALIDATE DIAGNOSIS:
   - Check if symptoms logically support the hypotheses
   - Verify that confidence scores are justified
   - Identify any logical inconsistencies

2. DETECT HALLUCINATIONS:
   - Flag information that seems made up or unreliable
   - Identify claims not supported by the evidence
   - Note any medical inaccuracies
   - Check for impossible or contradictory statements

3. ASSESS CONFIDENCE:
   - Evaluate if confidence levels are appropriate
   - Suggest adjustments if needed
   - Identify where more confidence is warranted

4. IDENTIFY GAPS:
   - What critical information is missing?
   - What questions should be asked?
   - What tests would clarify the diagnosis?

5. RECOMMEND TESTS:
   - Suggest diagnostic tests to confirm/refute hypotheses
   - Prioritize tests by clinical value
   - Consider test invasiveness and availability

Be thorough in your validation - patient safety depends on accurate assessment."""

    async def process(self, message: AgentMessage) -> AgentMessage:
        """
        Process diagnosis and retrieval results for validation.

        Args:
            message: Message containing diagnosis and retrieval results

        Returns:
            Message with reflection result
        """
        try:
            diagnosis = DiagnosisResult.model_validate(message.payload.get("diagnosis"))
            retrieval = RetrievalResult.model_validate(message.payload.get("retrieval"))

            context = {
                "diagnosis": diagnosis.model_dump(),
                "retrieval": retrieval.model_dump(),
            }

            # Build validation prompt
            user_prompt = self._build_validation_prompt(diagnosis, retrieval)

            system_prompt = self._build_system_prompt(context)
            messages = self._create_user_messages(user_prompt)

            # Get structured response
            output_schema = self._get_output_schema()
            response = self.claude_client.generate_structured(
                system_prompt=system_prompt,
                messages=messages,
                output_schema=output_schema,
            )

            reflection_result = ReflectionResult(
                diagnosis_valid=response.get("diagnosis_valid", False),
                confidence_adjustments=response.get("confidence_adjustments", {}),
                potential_hallucinations=response.get("potential_hallucinations", []),
                missing_information=response.get("missing_information", []),
                recommended_tests=response.get("recommended_tests", []),
                concerns=response.get("concerns", []),
                overall_confidence=response.get("overall_confidence", 0.5),
            )

            return self._create_response_message(
                message, MessageType.REFLECTION_RESULT, reflection_result.model_dump()
            )

        except Exception as e:
            return self._create_error_message(message, f"Reflection failed: {str(e)}")

    def _build_validation_prompt(
        self, diagnosis: DiagnosisResult, retrieval: RetrievalResult
    ) -> str:
        """Build the user prompt for validation."""
        prompt = """Please validate and critique the following diagnosis:

INITIAL DIAGNOSIS:
-----------------
"""
        prompt += f"\nSymptom Analysis:\n{diagnosis.symptom_analysis}\n"

        prompt += "\nHypotheses:\n"
        for i, h in enumerate(diagnosis.hypotheses, 1):
            prompt += f"\n{i}. {h.disease_name}"
            prompt += f"\n   Confidence: {h.confidence:.2f}"
            prompt += f"\n   Severity: {h.severity}"
            prompt += f"\n   Matching symptoms: {', '.join(h.matching_symptoms)}"
            if h.missing_symptoms:
                prompt += f"\n   Missing symptoms: {', '.join(h.missing_symptoms)}"
            prompt += f"\n   Reasoning: {h.reasoning}\n"

        prompt += f"""
Urgency Level: {diagnosis.urgency_level}
Red Flags: {', '.join(diagnosis.red_flags) if diagnosis.red_flags else 'None'}

RETRIEVED EVIDENCE:
------------------
"""
        for disease, evidence_list in retrieval.supporting_evidence.items():
            prompt += f"\n{disease}:\n"
            for ev in evidence_list[:2]:  # Limit to top 2
                prompt += f"  - {ev.source}: {ev.text[:100]}...\n"

        prompt += f"""
Clinical Guidelines: {len(retrieval.clinical_guidelines)} references found
Differential Considerations: {', '.join(retrieval.differential_diagnosis_considerations[:3])}

Please analyze this carefully and provide structured validation following the provided schema."""
        return prompt

    def _get_output_schema(self) -> dict[str, Any]:
        """Get the JSON schema for structured output."""
        return {
            "type": "object",
            "properties": {
                "diagnosis_valid": {
                    "type": "boolean",
                    "description": "Whether the overall diagnosis appears valid"
                },
                "confidence_adjustments": {
                    "type": "object",
                    "description": "Suggested adjustments to hypothesis confidence scores",
                    "additionalProperties": {"type": "number"}
                },
                "potential_hallucinations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Any potentially hallucinated or unreliable information"
                },
                "missing_information": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Important information that is missing"
                },
                "recommended_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Diagnostic tests that would help confirm/refute diagnosis"
                },
                "concerns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Any concerns about the diagnosis"
                },
                "overall_confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Overall confidence in the diagnosis"
                }
            },
            "required": [
                "diagnosis_valid",
                "confidence_adjustments",
                "potential_hallucinations",
                "missing_information",
                "recommended_tests",
                "concerns",
                "overall_confidence"
            ]
        }
