"""Tests for all agents."""

import pytest

from src.agents.base_agent import BaseAgent, SequentialAgent
from src.agents.decision_agent import DecisionAgent
from src.agents.reflection_agent import ReflectionAgent
from src.agents.retrieval_agent import RetrievalAgent
from src.models.agent_message import MessageType


class TestBaseAgent:
    """Tests for BaseAgent."""

    def test_base_agent_is_abstract(self):
        """Test that BaseAgent cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseAgent("TestAgent")

    def test_create_response_message(self):
        """Test creating response messages."""
        from src.models.agent_message import AgentMessage, MessageType

        class TestAgent(BaseAgent):
            async def process(self, message):
                pass

            def _get_specific_instructions(self, context):
                return "Test instructions"

        agent = TestAgent("TestAgent")
        original = AgentMessage(
            message_type=MessageType.PATIENT_INFO,
            sender="Test",
            recipient="TestAgent",
            payload={},
        )

        response = agent._create_response_message(
            original, MessageType.DIAGNOSIS_RESULT, {"test": "data"}
        )

        assert response.sender == "TestAgent"
        assert response.recipient == "Test"
        assert response.message_type == MessageType.DIAGNOSIS_RESULT

    def test_create_error_message(self):
        """Test creating error messages."""
        from src.models.agent_message import AgentMessage, MessageType

        class TestAgent(BaseAgent):
            async def process(self, message):
                pass

            def _get_specific_instructions(self, context):
                return "Test instructions"

        agent = TestAgent("TestAgent")
        original = AgentMessage(
            message_type=MessageType.PATIENT_INFO,
            sender="Test",
            recipient="TestAgent",
            payload={},
        )

        error = agent._create_error_message(original, "Test error")

        assert error.message_type == MessageType.ERROR
        assert error.payload["error"] == "Test error"


class TestSequentialAgent:
    """Tests for SequentialAgent."""

    def test_sequential_agent_is_abstract(self):
        """Test that SequentialAgent cannot be instantiated directly."""
        with pytest.raises(TypeError):
            SequentialAgent("TestAgent")

    def test_sequential_agent_with_concrete_implementation(self):
        """Test SequentialAgent with a concrete implementation."""
        from src.models.agent_message import MessageType

        class ConcreteSequentialAgent(SequentialAgent):
            async def process(self, message):
                return message

            def _get_specific_instructions(self, context):
                return "Concrete instructions"

        agent = ConcreteSequentialAgent("ConcreteAgent")
        assert agent.required_input_types == []
        assert agent.output_type is None


class TestRetrievalAgent:
    """Tests for RetrievalAgent."""

    @pytest.mark.asyncio
    async def test_retrieval_agent_initialization(self):
        """Test RetrievalAgent initialization."""
        agent = RetrievalAgent()
        assert agent.name == "RetrievalAgent"
        assert MessageType.DIAGNOSIS_RESULT in agent.required_input_types
        assert agent.output_type == MessageType.RETRIEVAL_RESULT


class TestReflectionAgent:
    """Tests for ReflectionAgent."""

    @pytest.mark.asyncio
    async def test_reflection_agent_initialization(self):
        """Test ReflectionAgent initialization."""
        agent = ReflectionAgent()
        assert agent.name == "ReflectionAgent"
        assert MessageType.REFLECTION_REQUEST in agent.required_input_types
        assert agent.output_type == MessageType.REFLECTION_RESULT


class TestDecisionAgent:
    """Tests for DecisionAgent."""

    @pytest.mark.asyncio
    async def test_decision_agent_initialization(self):
        """Test DecisionAgent initialization."""
        agent = DecisionAgent()
        assert agent.name == "DecisionAgent"
        assert MessageType.DECISION_REQUEST in agent.required_input_types
        assert agent.output_type == MessageType.DECISION_RESULT
