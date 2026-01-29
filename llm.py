"""Python-native OpenAI structured output client.

Replaces the bash openai_json_of_schema.sh with a portable Python
implementation using the OpenAI SDK's Responses API with strict
JSON schema enforcement.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

DEFAULT_MODEL = os.environ.get("PIPELINE_LLM_MODEL", "gpt-5-nano")


class OpenAIStructuredClient:
    """Minimal client for schema-constrained LLM completions."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.client = OpenAI()
        self.model = model

    @staticmethod
    def _ensure_strict(schema: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively add additionalProperties: false and require all properties."""
        if not isinstance(schema, dict):
            return schema
        result = dict(schema)
        if "properties" in result and isinstance(result["properties"], dict):
            result.setdefault("additionalProperties", False)
            result["required"] = sorted(set(
                result.get("required", []) + list(result["properties"].keys())
            ))
            result["properties"] = {
                k: OpenAIStructuredClient._ensure_strict(v)
                for k, v in result["properties"].items()
            }
        if "items" in result and isinstance(result["items"], dict):
            result["items"] = OpenAIStructuredClient._ensure_strict(result["items"])
        return result

    def complete(
        self,
        *,
        schema: Dict[str, Any],
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Call OpenAI Responses API with strict JSON schema output.

        Parameters
        ----------
        schema : dict
            JSON Schema for the expected output.
        prompt : str
            The user message for this turn.
        system_prompt : str, optional
            System-level instructions.
        history : list of dicts, optional
            Prior conversation messages [{role, content}, ...].

        Returns
        -------
        dict
            Parsed JSON matching the schema.
        """
        strict_schema = self._ensure_strict(schema)
        schema_name = strict_schema.get("title", "structured_output")

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        response = self.client.responses.create(
            model=self.model,
            input=messages,
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": strict_schema,
                }
            },
        )

        # Find the message output (skip reasoning items which have no content)
        for item in response.output:
            if item.content:
                text = item.content[0].text
                return json.loads(text)
        raise RuntimeError("No message content in API response")
