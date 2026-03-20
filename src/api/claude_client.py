"""Claude API client wrapper for consistent API interactions."""

import json
from typing import Any

from anthropic import Anthropic
from anthropic.types import MessageParam

from ..config import get_settings


class ClaudeClient:
    """Wrapper for Anthropic Claude API with consistent configuration."""

    def __init__(self) -> None:
        """Initialize the Claude client with settings."""
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.default_model
        self.max_tokens = settings.max_tokens
        self.temperature = settings.temperature

    def generate(
        self,
        system_prompt: str,
        messages: list[MessageParam],
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: type[dict] | None = None,
    ) -> str:
        """
        Generate a response from Claude.

        Args:
            system_prompt: System prompt to guide behavior
            messages: List of message objects (user/assistant)
            max_tokens: Override default max tokens
            temperature: Override default temperature
            response_format: Optional response format (not directly supported, use in prompt)

        Returns:
            Generated text response
        """
        params = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "system": system_prompt,
            "messages": messages,
        }

        response = self.client.messages.create(**params)
        return response.content[0].text

    def generate_structured(
        self,
        system_prompt: str,
        messages: list[MessageParam],
        output_schema: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Generate a structured JSON response from Claude.

        Args:
            system_prompt: System prompt
            messages: Message history
            output_schema: JSON schema for expected output
            **kwargs: Additional arguments for generate()

        Returns:
            Parsed JSON response as dictionary
        """
        # Add schema instructions to system prompt
        schema_instruction = f"""
You must respond with valid JSON that conforms to this schema:
{json.dumps(output_schema, indent=2)}

Respond ONLY with the JSON object, no additional text.
"""
        enhanced_system = system_prompt + "\n\n" + schema_instruction

        response_text = self.generate(enhanced_system, messages, **kwargs)

        # Parse and validate JSON response
        try:
            return json.loads(response_text)
        except json.JSONDecodeError as e:
            # Try to extract JSON from markdown code blocks
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                if json_end > json_start:
                    return json.loads(response_text[json_start:json_end].strip())
            elif "```" in response_text:
                json_start = response_text.find("```") + 3
                json_end = response_text.find("```", json_start)
                if json_end > json_start:
                    return json.loads(response_text[json_start:json_end].strip())

            raise ValueError(f"Failed to parse JSON response: {e}\nResponse: {response_text}") from e

    def create_message(
        self, role: str, content: str, cache_control: bool = False
    ) -> MessageParam:
        """
        Create a message parameter with optional caching.

        Args:
            role: Message role ("user" or "assistant")
            content: Message content
            cache_control: Whether to enable prompt caching

        Returns:
            Message parameter dictionary
        """
        message: dict[str, Any] = {"role": role, "content": content}

        if cache_control:
            if isinstance(message["content"], str):
                message["content"] = [
                    {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                ]
            elif isinstance(message["content"], list):
                # Add cache control to last text block
                for block in reversed(message["content"]):
                    if block.get("type") == "text":
                        block["cache_control"] = {"type": "ephemeral"}
                        break

        return message  # type: ignore[return-value]


# Global client instance
_client: ClaudeClient | None = None


def get_claude_client() -> ClaudeClient:
    """Get or create the global Claude client instance."""
    global _client
    if _client is None:
        _client = ClaudeClient()
    return _client
