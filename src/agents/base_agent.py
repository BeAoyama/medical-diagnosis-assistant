"""Base agent class for all medical diagnosis agents."""

import json
from abc import ABC, abstractmethod
from typing import Any

from anthropic.types import MessageParam

from ..api.claude_client import get_claude_client
from ..models.agent_message import AgentMessage, MessageType


class BaseAgent(ABC):
    """Base class for all agents in the diagnosis system."""

    def __init__(self, name: str) -> None:
        """
        Initialize the agent.

        Args:
            name: Name of this agent
        """
        self.name = name
        self.claude_client = get_claude_client()

    @abstractmethod
    async def process(self, message: AgentMessage) -> AgentMessage:
        """
        Process an incoming message and produce a response.

        Args:
            message: Incoming agent message

        Returns:
            Response agent message
        """
        pass

    def _build_system_prompt(self, context: dict[str, Any]) -> str:
        """
        Build the system prompt for this agent.

        Args:
            context: Context information for the prompt

        Returns:
            System prompt string
        """
        base_prompt = f"""You are {self.name}, a specialized medical diagnosis agent.

Your role is to provide accurate, helpful medical information while:
1. Always acknowledging the limitations of your knowledge
2. Recommending professional medical consultation when appropriate
3. Being clear about confidence levels in assessments
4. Prioritizing patient safety
5. Considering the full clinical picture

Remember:
- This system is for informational purposes only
- Always err on the side of caution
- Flag any concerning symptoms immediately
- Consider differential diagnoses
- Evidence-based reasoning is essential

{self._get_specific_instructions(context)}
"""
        return base_prompt

    @abstractmethod
    def _get_specific_instructions(self, context: dict[str, Any]) -> str:
        """
        Get agent-specific instructions for the system prompt.

        Args:
            context: Context information

        Returns:
            Agent-specific instructions
        """
        pass

    def _create_user_messages(self, content: str, history: list[MessageParam] | None = None) -> list[MessageParam]:
        """
        Create user messages for the Claude API.

        Args:
            content: Main message content
            history: Optional conversation history

        Returns:
            List of message parameters
        """
        messages: list[MessageParam] = []

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": content})
        return messages

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        """
        Parse a JSON response from Claude.

        Args:
            response: Raw response string

        Returns:
            Parsed JSON dictionary

        Raises:
            ValueError: If response cannot be parsed as JSON
        """
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                if json_end > json_start:
                    return json.loads(response[json_start:json_end].strip())
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                if json_end > json_start:
                    return json.loads(response[json_start:json_end].strip())

            raise ValueError(f"Could not parse JSON from response: {response}")

    def _create_response_message(
        self,
        original_message: AgentMessage,
        message_type: MessageType,
        payload: dict[str, Any],
    ) -> AgentMessage:
        """
        Create a response message.

        Args:
            original_message: Original message being responded to
            message_type: Type of the response message
            payload: Response payload

        Returns:
            New agent message
        """
        return AgentMessage(
            message_type=message_type,
            sender=self.name,
            recipient=original_message.sender,
            payload=payload,
            correlation_id=original_message.correlation_id,
            metadata={"timestamp": payload.get("timestamp")},
        )

    def _create_error_message(
        self,
        original_message: AgentMessage,
        error: str,
    ) -> AgentMessage:
        """
        Create an error message.

        Args:
            original_message: Original message
            error: Error description

        Returns:
            Error agent message
        """
        return AgentMessage(
            message_type=MessageType.ERROR,
            sender=self.name,
            recipient=original_message.sender,
            payload={"error": error},
            correlation_id=original_message.correlation_id,
        )


class SequentialAgent(BaseAgent):
    """Base agent for sequential processing in the diagnosis chain."""

    def __init__(self, name: str) -> None:
        """Initialize the sequential agent."""
        super().__init__(name)
        self.required_input_types: list[MessageType] = []
        self.output_type: MessageType | None = None

    def can_process(self, message: AgentMessage) -> bool:
        """
        Check if this agent can process the given message.

        Args:
            message: Message to check

        Returns:
            True if agent can process this message type
        """
        return message.message_type in self.required_input_types
