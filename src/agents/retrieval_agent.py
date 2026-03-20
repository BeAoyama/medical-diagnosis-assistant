"""Retrieval Agent for knowledge base queries and evidence gathering."""

import json
from typing import Any

from anthropic.types import MessageParam

from ..knowledge import get_knowledge_base
from ..models.agent_message import AgentMessage, MessageType
from ..models.diagnosis_result import DiagnosisResult, MedicalEvidence, RetrievalResult
from .base_agent import SequentialAgent


class RetrievalAgent(SequentialAgent):
    """Agent responsible for retrieving medical knowledge and evidence."""

    def __init__(self) -> None:
        """Initialize the Retrieval Agent."""
        super().__init__("RetrievalAgent")
        self.required_input_types = [MessageType.DIAGNOSIS_RESULT]
        self.output_type = MessageType.RETRIEVAL_RESULT
        self.knowledge_base = get_knowledge_base()

    def _get_specific_instructions(self, context: dict[str, Any]) -> str:
        """Get agent-specific instructions."""
        return """Your specific task is to:

1. RETRIEVE EVIDENCE:
   - Query the knowledge base for each diagnosis hypothesis
   - Find supporting evidence from medical literature
   - Identify relevant clinical guidelines

2. MATCH SYMPTOMS:
   - Map patient symptoms to known disease patterns
   - Identify which symptoms are typical vs atypical
   - Note symptom clusters that suggest specific conditions

3. PROVIDE DIFFERENTIALS:
   - Suggest alternative diagnoses with similar presentations
   - Consider "can't miss" diagnoses
   - Note conditions that should be ruled out

4. REFINE FINDINGS:
   - Assess the quality and relevance of evidence
   - Note any gaps in the knowledge base
   - Suggest areas needing more information

Focus on evidence-based information from reliable medical sources."""

    async def process(self, message: AgentMessage) -> AgentMessage:
        """
        Process diagnosis result and retrieve supporting evidence.

        Args:
            message: Message containing diagnosis result

        Returns:
            Message with retrieval result
        """
        try:
            diagnosis = DiagnosisResult.model_validate(message.payload)
            context = {"diagnosis": diagnosis.model_dump()}

            # Get patient info from metadata if available
            patient_info = context.get("patient_info", {})

            # Retrieve evidence from knowledge base
            kb_evidence = self._retrieve_from_knowledge_base(diagnosis)

            # Build structured retrieval prompt
            user_prompt = self._build_retrieval_prompt(diagnosis, kb_evidence)

            system_prompt = self._build_system_prompt(context)
            messages = self._create_user_messages(user_prompt)

            # Get structured response
            output_schema = self._get_output_schema()
            response = self.claude_client.generate_structured(
                system_prompt=system_prompt,
                messages=messages,
                output_schema=output_schema,
            )

            # Process response and build retrieval result
            supporting_evidence = self._parse_supporting_evidence(
                response.get("supporting_evidence", {})
            )

            retrieval_result = RetrievalResult(
                supporting_evidence=supporting_evidence,
                symptom_disease_matches=response.get("symptom_disease_matches", {}),
                differential_diagnosis_considerations=response.get(
                    "differential_diagnosis_considerations", []
                ),
                clinical_guidelines=self._extract_guidelines(kb_evidence),
            )

            return self._create_response_message(
                message, MessageType.RETRIEVAL_RESULT, retrieval_result.model_dump()
            )

        except Exception as e:
            return self._create_error_message(message, f"Retrieval failed: {str(e)}")

    def _retrieve_from_knowledge_base(self, diagnosis: DiagnosisResult) -> dict[str, Any]:
        """Retrieve relevant information from knowledge base."""
        symptoms = []
        for hypothesis in diagnosis.hypotheses:
            symptoms.extend(hypothesis.matching_symptoms)

        # Find matching diseases
        disease_matches = self.knowledge_base.find_diseases_by_symptoms(symptoms)

        # Get detailed info for top matches
        detailed_info = {}
        for disease_name, _ in disease_matches[:5]:
            disease_info = self.knowledge_base.get_disease(disease_name)
            if disease_info:
                detailed_info[disease_name] = disease_info

        # Search for relevant guidelines
        guidelines = []
        for hypothesis in diagnosis.hypotheses:
            cat_guidelines = self.knowledge_base.search_guidelines(hypothesis.disease_name)
            guidelines.extend(cat_guidelines)

        return {
            "disease_matches": disease_matches,
            "detailed_info": detailed_info,
            "guidelines": guidelines,
        }

    def _build_retrieval_prompt(self, diagnosis: DiagnosisResult, kb_evidence: dict[str, Any]) -> str:
        """Build the user prompt for retrieval."""
        prompt = f"""Please retrieve and organize evidence for the following diagnosis:

PRELIMINARY DIAGNOSIS:
---------------------
Symptom Analysis:
{diagnosis.symptom_analysis}

Hypotheses:
"""
        for i, h in enumerate(diagnosis.hypotheses, 1):
            prompt += f"\n{i}. {h.disease_name} (confidence: {h.confidence:.2f})"
            prompt += f"\n   Matching symptoms: {', '.join(h.matching_symptoms)}"
            prompt += f"\n   Reasoning: {h.reasoning}\n"

        prompt += f"""
Urgency Level: {diagnosis.urgency_level}

Red Flags: {', '.join(diagnosis.red_flags) if diagnosis.red_flags else 'None'}

KNOWLEDGE BASE FINDINGS:
-----------------------
"""
        if kb_evidence.get("disease_matches"):
            prompt += "\nDiseases matching reported symptoms:\n"
            for disease, count in kb_evidence["disease_matches"][:5]:
                prompt += f"  - {disease} ({count} matching symptoms)\n"

        if kb_evidence.get("detailed_info"):
            prompt += "\nDetailed disease information:\n"
            for disease_name, info in list(kb_evidence["detailed_info"].items())[:3]:
                prompt += f"\n{disease_name}:\n"
                prompt += f"  Category: {info.get('category', 'unknown')}\n"
                prompt += f"  Description: {info.get('description', 'N/A')}\n"
                prompt += f"  Typical symptoms: {', '.join(info.get('symptoms', [])[:5])}\n"

        prompt += """
Please provide structured evidence and analysis following the provided schema."""
        return prompt

    def _parse_supporting_evidence(self, raw_evidence: dict) -> dict[str, list[MedicalEvidence]]:
        """Parse supporting evidence from response."""
        evidence = {}
        for disease, items in raw_evidence.items():
            evidence[disease] = [
                MedicalEvidence(
                    source=item.get("source", "Knowledge Base"),
                    text=item.get("text", ""),
                    relevance_score=item.get("relevance_score", 0.8),
                    url=item.get("url"),
                )
                for item in items
            ]
        return evidence

    def _extract_guidelines(self, kb_evidence: dict[str, Any]) -> list[MedicalEvidence]:
        """Extract clinical guidelines from knowledge base evidence."""
        guidelines = []
        for guideline in kb_evidence.get("guidelines", []):
            guidelines.append(
                MedicalEvidence(
                    source=guideline.get("name", "Clinical Guideline"),
                    text=guideline.get("description", ""),
                    relevance_score=0.9,
                    url=guideline.get("source"),
                )
            )
        return guidelines

    def _get_output_schema(self) -> dict[str, Any]:
        """Get the JSON schema for structured output."""
        return {
            "type": "object",
            "properties": {
                "supporting_evidence": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string"},
                                "text": {"type": "string"},
                                "relevance_score": {"type": "number"},
                                "url": {"type": "string"}
                            },
                            "required": ["source", "text", "relevance_score"]
                        }
                    }
                },
                "symptom_disease_matches": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "differential_diagnosis_considerations": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            },
            "required": ["supporting_evidence", "symptom_disease_matches", "differential_diagnosis_considerations"]
        }
