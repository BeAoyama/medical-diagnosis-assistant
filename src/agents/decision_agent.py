"""Decision Agent for final diagnosis and treatment recommendations."""

from typing import Any

from anthropic.types import MessageParam

from ..models.agent_message import AgentMessage, MessageType
from ..models.diagnosis_result import (
    DiagnosisReport,
    DiagnosisResult,
    ReflectionResult,
    RetrievalResult,
    TreatmentRecommendation,
)
from .base_agent import SequentialAgent


class DecisionAgent(SequentialAgent):
    """Agent responsible for final diagnosis and treatment recommendations."""

    def __init__(self) -> None:
        """Initialize the Decision Agent."""
        super().__init__("DecisionAgent")
        self.required_input_types = [MessageType.DECISION_REQUEST]
        self.output_type = MessageType.DECISION_RESULT

    def _get_specific_instructions(self, context: dict[str, Any]) -> str:
        """Get agent-specific instructions."""
        return """Your specific task is to:

1. SYNTHESIZE FINDINGS:
   - Combine insights from all previous agents
   - Weigh evidence appropriately
   - Consider validation feedback from reflection
   - Integrate retrieved evidence

2. DETERMINE FINAL DIAGNOSIS:
   - Select the most likely primary diagnosis
   - List appropriate differential diagnoses
   - Assess overall confidence level
   - Determine urgency for medical consultation

3. CREATE TREATMENT PLAN:
   - Recommend immediate/short-term actions
   - Suggest diagnostic tests
   - Provide lifestyle recommendations
   - Note any contraindications or warnings

4. PROVIDE CLEAR SUMMARY:
   - Explain findings in patient-friendly terms
   - Give detailed clinical explanation
   - Include all important warnings
   - Specify follow-up recommendations

Your output should be clear, actionable, and always prioritize patient safety.
Include appropriate disclaimers about the limitations of this system."""

    async def process(self, message: AgentMessage) -> AgentMessage:
        """
        Process all previous results and generate final diagnosis report.

        Args:
            message: Message containing diagnosis, retrieval, and reflection results

        Returns:
            Message with final diagnosis report
        """
        try:
            diagnosis = DiagnosisResult.model_validate(message.payload.get("diagnosis"))
            retrieval = RetrievalResult.model_validate(message.payload.get("retrieval"))
            reflection = ReflectionResult.model_validate(message.payload.get("reflection"))

            context = {
                "diagnosis": diagnosis.model_dump(),
                "retrieval": retrieval.model_dump(),
                "reflection": reflection.model_dump(),
            }

            # Build decision prompt
            user_prompt = self._build_decision_prompt(diagnosis, retrieval, reflection)

            system_prompt = self._build_system_prompt(context)
            messages = self._create_user_messages(user_prompt)

            # Get structured response
            output_schema = self._get_output_schema()
            response = self.claude_client.generate_structured(
                system_prompt=system_prompt,
                messages=messages,
                output_schema=output_schema,
            )

            # Parse treatment recommendations
            treatment_recommendations = [
                TreatmentRecommendation(**tr)
                for tr in response.get("treatment_recommendations", [])
            ]

            # Build final report
            report = DiagnosisReport(
                primary_diagnosis=response.get("primary_diagnosis", "Further evaluation needed"),
                differential_diagnoses=response.get("differential_diagnoses", []),
                confidence_level=response.get("confidence_level", "medium"),
                urgency_assessment=response.get("urgency_assessment", "consultation"),
                summary=response.get("summary", ""),
                detailed_explanation=response.get("detailed_explanation", ""),
                treatment_recommendations=treatment_recommendations,
                recommended_tests=response.get("recommended_tests", []),
                lifestyle_recommendations=response.get("lifestyle_recommendations", []),
                warnings=response.get("warnings", []),
                follow_up_recommendations=response.get("follow_up_recommendations", ""),
            )

            return self._create_response_message(
                message, MessageType.DECISION_RESULT, report.model_dump()
            )

        except Exception as e:
            return self._create_error_message(message, f"Decision failed: {str(e)}")

    def _build_decision_prompt(
        self,
        diagnosis: DiagnosisResult,
        retrieval: RetrievalResult,
        reflection: ReflectionResult,
    ) -> str:
        """Build the user prompt for final decision."""
        # Get top hypothesis
        top_hypothesis = diagnosis.get_top_hypothesis()

        prompt = """Please synthesize all available information and create a final diagnosis report:

INITIAL DIAGNOSIS SUMMARY:
-------------------------
Top Hypothesis:"""
        if top_hypothesis:
            prompt += f"""
  Disease: {top_hypothesis.disease_name}
  Confidence: {top_hypothesis.confidence:.2f}
  Severity: {top_hypothesis.severity}

All Hypotheses:"""
            for h in diagnosis.hypotheses:
                prompt += f"  - {h.disease_name} (confidence: {h.confidence:.2f})\n"

        prompt += f"""
Urgency: {diagnosis.urgency_level}
Red Flags: {', '.join(diagnosis.red_flags) if diagnosis.red_flags else 'None'}

VALIDATION RESULTS:
------------------
Diagnosis Valid: {reflection.diagnosis_valid}
Overall Confidence: {reflection.overall_confidence:.2f}
Confidence Adjustments: {reflection.confidence_adjustments}

Potential Issues Identified:
{chr(10).join(f'  - {issue}' for issue in reflection.potential_hallucinations) if reflection.potential_hallucinations else '  None'}

Concerns:
{chr(10).join(f'  - {concern}' for concern in reflection.concerns) if reflection.concerns else '  None'}

Recommended Tests:
{chr(10).join(f'  - {test}' for test in reflection.recommended_tests) if reflection.recommended_tests else '  None'}

EVIDENCE SUMMARY:
----------------
Supporting evidence available for {len(retrieval.supporting_evidence)} hypotheses
{len(retrieval.clinical_guidelines)} clinical guidelines referenced

Differential Considerations:
{chr(10).join(f'  - {dd}' for dd in retrieval.differential_diagnosis_considerations[:3])}

MISSING INFORMATION:
-------------------
{chr(10).join(f'  - {info}' for info in reflection.missing_information) if reflection.missing_information else '  None'}

Please provide a comprehensive, patient-focused diagnosis report following the provided schema.
Remember to include appropriate disclaimers and prioritize patient safety."""
        return prompt

    def _get_output_schema(self) -> dict[str, Any]:
        """Get the JSON schema for structured output."""
        return {
            "type": "object",
            "properties": {
                "primary_diagnosis": {
                    "type": "string",
                    "description": "Most likely diagnosis based on all available information"
                },
                "differential_diagnoses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Alternative diagnoses to consider"
                },
                "confidence_level": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Overall confidence in the diagnosis"
                },
                "urgency_assessment": {
                    "type": "string",
                    "description": "How urgently patient should seek medical care"
                },
                "summary": {
                    "type": "string",
                    "description": "Brief, patient-friendly summary of findings"
                },
                "detailed_explanation": {
                    "type": "string",
                    "description": "Detailed clinical explanation"
                },
                "treatment_recommendations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "recommendation": {"type": "string"},
                            "priority": {"type": "string", "enum": ["immediate", "short-term", "long-term"]},
                            "explanation": {"type": "string"}
                        },
                        "required": ["category", "recommendation", "priority", "explanation"]
                    }
                },
                "recommended_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Diagnostic tests to consider"
                },
                "lifestyle_recommendations": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "warnings": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Important warnings and contraindications"
                },
                "follow_up_recommendations": {
                    "type": "string",
                    "description": "When and how to follow up"
                }
            },
            "required": [
                "primary_diagnosis",
                "differential_diagnoses",
                "confidence_level",
                "urgency_assessment",
                "summary",
                "detailed_explanation",
                "treatment_recommendations",
                "recommended_tests",
                "lifestyle_recommendations",
                "warnings",
                "follow_up_recommendations"
            ]
        }
