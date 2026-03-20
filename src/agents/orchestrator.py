"""Orchestrator for coordinating the multi-agent diagnosis workflow."""

import asyncio
import uuid
from typing import Any

from ..models.agent_message import AgentMessage, MessageType
from ..models.diagnosis_result import DiagnosisReport
from ..models.patient_info import PatientInfo
from .base_agent import BaseAgent
from .decision_agent import DecisionAgent
from .diagnosis_agent import DiagnosisAgent
from .reflection_agent import ReflectionAgent
from .retrieval_agent import RetrievalAgent


class DiagnosisOrchestrator:
    """
    Orchestrates the multi-agent diagnosis workflow.

    The workflow follows: PatientInfo → Diagnosis → Retrieval → Reflection → Decision → Report
    """

    def __init__(self) -> None:
        """Initialize the orchestrator with all agents."""
        self.diagnosis_agent = DiagnosisAgent()
        self.retrieval_agent = RetrievalAgent()
        self.reflection_agent = ReflectionAgent()
        self.decision_agent = DecisionAgent()

    async def diagnose(self, patient_info: PatientInfo) -> DiagnosisReport:
        """
        Run the full multi-agent diagnosis workflow.

        Args:
            patient_info: Patient information to diagnose

        Returns:
            Final diagnosis report

        Raises:
            RuntimeError: If the workflow fails
        """
        correlation_id = str(uuid.uuid4())

        try:
            # Step 1: Diagnosis Agent analyzes patient info
            diagnosis_message = await self._run_diagnosis(patient_info, correlation_id)

            # Step 2: Retrieval Agent gathers evidence
            retrieval_message = await self._run_retrieval(diagnosis_message, correlation_id)

            # Step 3: Reflection Agent validates findings
            reflection_message = await self._run_reflection(
                diagnosis_message, retrieval_message, correlation_id
            )

            # Step 4: Decision Agent creates final report
            decision_message = await self._run_decision(
                diagnosis_message, retrieval_message, reflection_message, correlation_id
            )

            # Extract and return the final report
            report_data = decision_message.payload
            return DiagnosisReport.model_validate(report_data)

        except Exception as e:
            raise RuntimeError(f"Diagnosis workflow failed: {str(e)}") from e

    async def _run_diagnosis(
        self, patient_info: PatientInfo, correlation_id: str
    ) -> AgentMessage:
        """Run the Diagnosis Agent."""
        message = AgentMessage(
            message_type=MessageType.PATIENT_INFO,
            sender="Orchestrator",
            recipient="DiagnosisAgent",
            payload=patient_info.model_dump(),
            correlation_id=correlation_id,
        )

        result = await self.diagnosis_agent.process(message)

        if result.message_type == MessageType.ERROR:
            raise RuntimeError(f"Diagnosis Agent error: {result.payload.get('error')}")

        return result

    async def _run_retrieval(
        self, diagnosis_message: AgentMessage, correlation_id: str
    ) -> AgentMessage:
        """Run the Retrieval Agent."""
        # The retrieval agent expects a message from orchestrator
        message = AgentMessage(
            message_type=diagnosis_message.message_type,
            sender="Orchestrator",
            recipient="RetrievalAgent",
            payload=diagnosis_message.payload,
            correlation_id=correlation_id,
        )

        result = await self.retrieval_agent.process(message)

        if result.message_type == MessageType.ERROR:
            # Non-fatal: continue with degraded info
            print(f"Warning: Retrieval Agent error - {result.payload.get('error')}")
            # Create minimal retrieval result to continue
            from ..models.diagnosis_result import RetrievalResult, MedicalEvidence
            minimal_result = RetrievalResult(
                supporting_evidence={},
                symptom_disease_matches={},
                differential_diagnosis_considerations=[],
                clinical_guidelines=[],
            )
            result.payload = minimal_result.model_dump()
            result.message_type = MessageType.RETRIEVAL_RESULT

        return result

    async def _run_reflection(
        self,
        diagnosis_message: AgentMessage,
        retrieval_message: AgentMessage,
        correlation_id: str,
    ) -> AgentMessage:
        """Run the Reflection Agent."""
        message = AgentMessage(
            message_type=MessageType.REFLECTION_REQUEST,
            sender="Orchestrator",
            recipient="ReflectionAgent",
            payload={
                "diagnosis": diagnosis_message.payload,
                "retrieval": retrieval_message.payload,
            },
            correlation_id=correlation_id,
        )

        result = await self.reflection_agent.process(message)

        if result.message_type == MessageType.ERROR:
            # Non-fatal: continue without reflection
            print(f"Warning: Reflection Agent error - {result.payload.get('error')}")
            # Create minimal reflection result to continue
            from ..models.diagnosis_result import ReflectionResult
            minimal_result = ReflectionResult(
                diagnosis_valid=True,
                confidence_adjustments={},
                potential_hallucinations=[],
                missing_information=["Reflection unavailable"],
                recommended_tests=[],
                concerns=["Reflection validation not available"],
                overall_confidence=0.5,
            )
            result.payload = minimal_result.model_dump()
            result.message_type = MessageType.REFLECTION_RESULT

        return result

    async def _run_decision(
        self,
        diagnosis_message: AgentMessage,
        retrieval_message: AgentMessage,
        reflection_message: AgentMessage,
        correlation_id: str,
    ) -> AgentMessage:
        """Run the Decision Agent."""
        message = AgentMessage(
            message_type=MessageType.DECISION_REQUEST,
            sender="Orchestrator",
            recipient="DecisionAgent",
            payload={
                "diagnosis": diagnosis_message.payload,
                "retrieval": retrieval_message.payload,
                "reflection": reflection_message.payload,
            },
            correlation_id=correlation_id,
        )

        result = await self.decision_agent.process(message)

        if result.message_type == MessageType.ERROR:
            raise RuntimeError(f"Decision Agent error: {result.payload.get('error')}")

        return result

    def get_workflow_summary(self) -> dict[str, str]:
        """Get a summary of the workflow agents and their roles."""
        return {
            "DiagnosisAgent": "Analyzes symptoms and generates initial hypotheses",
            "RetrievalAgent": "Gathers evidence from medical knowledge base",
            "ReflectionAgent": "Validates diagnosis and detects issues",
            "DecisionAgent": "Creates final diagnosis report with recommendations",
        }
