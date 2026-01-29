"""Smoke test for OpenAI structured output client."""
import json
from pathlib import Path
from llm import OpenAIStructuredClient


def test_structured_output_returns_valid_json():
    """Call the client with the research_query schema and verify we get valid JSON back."""
    schema = json.loads((Path("schemas") / "research_query.json").read_text())
    client = OpenAIStructuredClient()
    result = client.complete(
        schema=schema,
        prompt="Generate a research query about renewable energy.",
        system_prompt="You produce JSON conforming to the given schema.",
    )
    assert isinstance(result, dict)
    assert "topic" in result
    assert "depth" in result
    assert result["depth"] in ("quick", "detailed", "comprehensive")
