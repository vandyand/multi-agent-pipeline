"""Smoke test for Schemaon agents."""
from agents import researcher, writer, critic


def test_researcher_returns_findings():
    result, history = researcher.process({"topic": "solar energy", "depth": "quick"})
    assert "findings" in result
    assert "summary" in result
    assert len(result["findings"]) >= 1
    assert len(history) >= 2  # user msg + assistant response


def test_writer_returns_article():
    findings_input = {
        "findings": [
            {"fact": "Solar panels convert sunlight to electricity", "source": "general knowledge", "relevance": 0.9}
        ],
        "summary": "Solar energy is a renewable resource."
    }
    result, history = writer.process(findings_input)
    assert "title" in result
    assert "sections" in result
    assert len(result["sections"]) >= 1


def test_critic_returns_critique():
    article_input = {
        "title": "Solar Energy",
        "sections": [{"heading": "Introduction", "content": "Solar energy is important."}],
        "word_count": 5
    }
    result, _ = critic.process(article_input)
    assert "scores" in result
    assert "feedback" in result
    assert "overall_grade" in result
