"""Schemaon agents for the multi-agent research pipeline.

Three agents connected by shared artifact schemas:
  Researcher: topic → ResearchFindings
  Writer: ResearchFindings → Article (also handles revision with history)
  Critic: Article → Critique
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jsonschema import validate as jsonschema_validate

from llm import OpenAIStructuredClient

SCHEMA_DIR = Path(__file__).parent / "schemas"


def load_schema(name: str) -> Dict[str, Any]:
    """Load a JSON schema from the schemas directory."""
    with (SCHEMA_DIR / name).open() as f:
        return json.load(f)


@dataclass
class Schemaon:
    """Atomic, schema-bound reasoning primitive.

    Each Schemaon has a system prompt and an output schema.
    Input is passed as a JSON string in the user message.
    Output is validated against the output schema.
    Returns (result, updated_history) to support revision loops.
    """

    id: str
    system_prompt: str
    output_schema: Dict[str, Any]

    def process(
        self,
        input_data: Any,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
        """Run one Schemaon step.

        Parameters
        ----------
        input_data : dict or str
            Data to send as the user message. Dicts are JSON-serialized.
        history : list, optional
            Prior conversation turns for revision loops.

        Returns
        -------
        (result, updated_history)
            result: parsed JSON matching output_schema.
            updated_history: conversation so far, for passing back in.
        """
        prompt = (
            json.dumps(input_data, ensure_ascii=False)
            if isinstance(input_data, dict)
            else str(input_data)
        )

        client = OpenAIStructuredClient()
        result = client.complete(
            schema=self.output_schema,
            prompt=prompt,
            system_prompt=self.system_prompt,
            history=history,
        )

        jsonschema_validate(instance=result, schema=self.output_schema)

        updated_history = list(history or [])
        updated_history.append({"role": "user", "content": prompt})
        updated_history.append({"role": "assistant", "content": json.dumps(result, ensure_ascii=False)})

        return result, updated_history


# --- Agent Definitions ---

researcher = Schemaon(
    id="researcher",
    system_prompt=(
        "You are a research analyst. Given a topic and depth level, "
        "produce structured research findings. Each finding should include "
        "a factual statement, a plausible source, and a relevance score (0-1). "
        "End with a brief summary synthesizing the findings. "
        "Produce between 3 and 6 findings for 'quick' depth, "
        "5 to 10 for 'detailed', and 8 to 15 for 'comprehensive'."
    ),
    output_schema=load_schema("research_findings.json"),
)

writer = Schemaon(
    id="writer",
    system_prompt=(
        "You are a technical writer. You receive research findings (or research "
        "findings plus editorial feedback for a revision). Write a well-structured "
        "article with a clear title, multiple sections with headings and content, "
        "and an accurate word count. If you receive critique feedback in the "
        "conversation history, revise the article to address the feedback while "
        "preserving the strengths noted."
    ),
    output_schema=load_schema("article.json"),
)

critic = Schemaon(
    id="critic",
    system_prompt=(
        "You are an editorial critic. Given an article, evaluate it on three "
        "dimensions: clarity (1-10), accuracy (1-10), and engagement (1-10). "
        "Provide specific, actionable feedback as a list of suggestions. "
        "Assign an overall grade: 'excellent', 'good', 'needs_revision', or 'poor'. "
        "Be constructive but honest."
    ),
    output_schema=load_schema("critique.json"),
)
