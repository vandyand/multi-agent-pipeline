# Multi-Agent Pipeline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Streamlit portfolio demo showing three AI agents (Researcher, Writer, Critic) collaborating via schema-driven structured output, with a revision loop.

**Architecture:** Three Schemaon agents connected by shared artifact schemas. Pipeline: User topic → Researcher → Writer (draft) → Critic → Writer (revision). LLM backend is Python-native OpenAI Responses API with strict JSON schemas. Streamlit frontend reveals each agent's output sequentially.

**Tech Stack:** Python 3, OpenAI SDK, Streamlit, jsonschema

---

### Task 1: Project Setup — venv, dependencies, git init

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `.env.example`

**Step 1: Create requirements.txt**

```
openai>=1.30.0
streamlit>=1.30.0
jsonschema>=4.20.0
python-dotenv>=1.0.0
```

**Step 2: Create .gitignore**

```
__pycache__/
*.pyc
.env
venv/
.streamlit/secrets.toml
```

**Step 3: Create .env.example**

```
OPENAI_API_KEY=sk-your-key-here
```

**Step 4: Set up venv and install dependencies**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```
Expected: All packages install successfully.

**Step 5: Initialize git repo**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git init && git add requirements.txt .gitignore .env.example docs/ && git commit -m "chore: project setup with dependencies and design docs"
```

---

### Task 2: Generate Vetted Schemas

**Files:**
- Create: `schemas/research_query.json`
- Create: `schemas/research_findings.json`
- Create: `schemas/article.json`
- Create: `schemas/critique.json`

Use `~/agents/openai_json_schemas/openai_gen_vetted_schema.sh` to generate all 4 artifact schemas. Each schema must pass OpenAI strict mode validation.

**Step 1: Create schemas directory**

Run: `mkdir -p /home/kingjames/multi-agent-pipeline/schemas`

**Step 2: Generate ResearchQuery schema**

Run:
```bash
cd /home/kingjames/agents && bash openai_json_schemas/openai_gen_vetted_schema.sh --fresh --verbose --message \
  "A JSON schema called ResearchQuery for a research request. Properties: topic (string, the subject to research), depth (string, enum of 'quick' or 'detailed' or 'comprehensive'). Both required." \
  > /home/kingjames/multi-agent-pipeline/schemas/research_query.json
```
Expected: Valid JSON schema written to file.

Verify: `cat /home/kingjames/multi-agent-pipeline/schemas/research_query.json | python3 -m json.tool`

**Step 3: Generate ResearchFindings schema**

Run:
```bash
cd /home/kingjames/agents && bash openai_json_schemas/openai_gen_vetted_schema.sh --fresh --verbose --message \
  "A JSON schema called ResearchFindings for research output. Properties: findings (array of objects, each with: fact (string), source (string, where this info comes from), relevance (number 0-1)), summary (string, a brief synthesis of all findings). Both required. The findings array must have at least 1 item." \
  > /home/kingjames/multi-agent-pipeline/schemas/research_findings.json
```

Verify: `cat /home/kingjames/multi-agent-pipeline/schemas/research_findings.json | python3 -m json.tool`

**Step 4: Generate Article schema**

Run:
```bash
cd /home/kingjames/agents && bash openai_json_schemas/openai_gen_vetted_schema.sh --fresh --verbose --message \
  "A JSON schema called Article for a written article. Properties: title (string), sections (array of objects, each with: heading (string) and content (string)), word_count (integer). All required. The sections array must have at least 1 item." \
  > /home/kingjames/multi-agent-pipeline/schemas/article.json
```

Verify: `cat /home/kingjames/multi-agent-pipeline/schemas/article.json | python3 -m json.tool`

**Step 5: Generate Critique schema**

Run:
```bash
cd /home/kingjames/agents && bash openai_json_schemas/openai_gen_vetted_schema.sh --fresh --verbose --message \
  "A JSON schema called Critique for editorial feedback on an article. Properties: scores (object with properties: clarity (integer 1-10), accuracy (integer 1-10), engagement (integer 1-10)), feedback (array of strings, each a specific suggestion), overall_grade (string, one of: 'excellent', 'good', 'needs_revision', 'poor'). All top-level properties required." \
  > /home/kingjames/multi-agent-pipeline/schemas/critique.json
```

Verify: `cat /home/kingjames/multi-agent-pipeline/schemas/critique.json | python3 -m json.tool`

**Step 6: Commit schemas**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git add schemas/ && git commit -m "feat: add vetted artifact schemas for pipeline agents"
```

---

### Task 3: Build LLM Backend (`llm.py`)

**Files:**
- Create: `llm.py`
- Create: `test_llm.py`

**Step 1: Write the failing test**

Create `test_llm.py`:
```python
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
```

**Step 2: Run test to verify it fails**

Run: `cd /home/kingjames/multi-agent-pipeline && source venv/bin/activate && python -m pytest test_llm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'llm'`

**Step 3: Write `llm.py`**

```python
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

        text = response.output[0].content[0].text
        return json.loads(text)
```

**Step 4: Run test to verify it passes**

Run: `cd /home/kingjames/multi-agent-pipeline && source venv/bin/activate && python -m pytest test_llm.py -v`
Expected: PASS (requires OPENAI_API_KEY in env — this is a live API test)

**Step 5: Commit**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git add llm.py test_llm.py && git commit -m "feat: add Python-native OpenAI structured output client"
```

---

### Task 4: Build Schemaon Class and Agents (`agents.py`)

**Files:**
- Create: `agents.py`
- Create: `test_agents.py`

**Step 1: Write the failing test**

Create `test_agents.py`:
```python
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
```

**Step 2: Run test to verify it fails**

Run: `cd /home/kingjames/multi-agent-pipeline && source venv/bin/activate && python -m pytest test_agents.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agents'`

**Step 3: Write `agents.py`**

```python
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
```

**Step 4: Run tests to verify they pass**

Run: `cd /home/kingjames/multi-agent-pipeline && source venv/bin/activate && python -m pytest test_agents.py -v`
Expected: All 3 tests PASS (live API calls)

**Step 5: Commit**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git add agents.py test_agents.py && git commit -m "feat: add Schemaon class and researcher/writer/critic agents"
```

---

### Task 5: Build Streamlit App (`app.py`)

**Files:**
- Create: `app.py`
- Create: `.streamlit/config.toml`

**Step 1: Create Streamlit theme config**

Create `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#4A90D9"
backgroundColor = "#0E1117"
secondaryBackgroundColor = "#1E2130"
textColor = "#FAFAFA"
```

**Step 2: Write `app.py`**

```python
"""Multi-Agent Research Pipeline — Streamlit Demo.

Three AI agents collaborate to research a topic, write an article,
critique it, and revise it. Each agent uses schema-driven structured
output for reliable, inspectable results.
"""
import json

import streamlit as st

from agents import researcher, writer, critic


def render_findings(data: dict) -> None:
    """Display research findings in a readable format."""
    for i, finding in enumerate(data["findings"], 1):
        relevance = finding.get("relevance", 0)
        st.markdown(
            f"**{i}.** {finding['fact']}  \n"
            f"*Source: {finding['source']}* | "
            f"Relevance: {'█' * int(relevance * 10)}{'░' * (10 - int(relevance * 10))} {relevance:.1f}"
        )
    st.markdown(f"**Summary:** {data['summary']}")


def render_article(data: dict) -> None:
    """Display an article with sections."""
    st.markdown(f"## {data['title']}")
    for section in data["sections"]:
        st.markdown(f"### {section['heading']}")
        st.markdown(section["content"])
    st.caption(f"Word count: {data['word_count']}")


def render_critique(data: dict) -> None:
    """Display critique scores and feedback."""
    scores = data["scores"]
    cols = st.columns(3)
    cols[0].metric("Clarity", f"{scores['clarity']}/10")
    cols[1].metric("Accuracy", f"{scores['accuracy']}/10")
    cols[2].metric("Engagement", f"{scores['engagement']}/10")

    grade_colors = {
        "excellent": "green", "good": "blue",
        "needs_revision": "orange", "poor": "red",
    }
    grade = data["overall_grade"]
    st.markdown(f"**Overall Grade:** :{grade_colors.get(grade, 'gray')}[{grade.replace('_', ' ').title()}]")

    st.markdown("**Feedback:**")
    for item in data["feedback"]:
        st.markdown(f"- {item}")


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Pipeline", page_icon="🔬", layout="wide")

    # --- Sidebar ---
    with st.sidebar:
        st.title("Architecture")
        st.markdown(
            "This demo shows **three AI agents** collaborating via "
            "**schema-driven structured output**.\n\n"
            "Each agent is a **Schemaon** — an atomic reasoning primitive "
            "with a defined output JSON schema. The output of one agent "
            "feeds directly as input to the next, with no mapping code.\n\n"
            "**Pipeline:**\n"
            "1. **Researcher** analyzes the topic\n"
            "2. **Writer** drafts an article from findings\n"
            "3. **Critic** evaluates the draft\n"
            "4. **Writer** revises based on feedback\n\n"
            "The revision loop demonstrates multi-turn agent coordination — "
            "the Writer receives the Critic's feedback via conversation "
            "history and produces an improved article using the same "
            "output schema."
        )
        st.divider()
        st.markdown("[View Source on GitHub](https://github.com/vandyand/multi-agent-pipeline)")
        st.caption("Built with OpenAI Responses API + Streamlit")

    # --- Main Content ---
    st.title("Multi-Agent Research Pipeline")
    st.markdown("Enter a topic and watch three agents collaborate to research, write, critique, and revise an article.")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input("Topic", placeholder="e.g. Benefits of reinforcement learning in trading")
    with col2:
        depth = st.selectbox("Depth", ["quick", "detailed", "comprehensive"])

    run = st.button("Run Pipeline", type="primary", disabled=not topic)

    if run and topic:
        # --- Stage 1: Researcher ---
        st.divider()
        st.subheader("🔍 Researcher")
        with st.spinner("Researching..."):
            findings, _ = researcher.process({"topic": topic, "depth": depth})
        render_findings(findings)
        with st.expander("Raw JSON"):
            st.json(findings)

        # --- Stage 2: Writer (Draft) ---
        st.divider()
        st.subheader("✍️ Writer — Draft")
        with st.spinner("Writing draft..."):
            article, writer_history = writer.process(findings)
        render_article(article)
        with st.expander("Raw JSON"):
            st.json(article)

        # --- Stage 3: Critic ---
        st.divider()
        st.subheader("🔎 Critic")
        with st.spinner("Critiquing..."):
            critique, _ = critic.process(article)
        render_critique(critique)
        with st.expander("Raw JSON"):
            st.json(critique)

        # --- Stage 4: Writer (Revision) ---
        st.divider()
        st.subheader("✍️ Writer — Revised")
        with st.spinner("Revising based on feedback..."):
            critique_prompt = json.dumps(critique, ensure_ascii=False)
            revised_article, _ = writer.process(critique_prompt, history=writer_history)
        render_article(revised_article)
        with st.expander("Raw JSON"):
            st.json(revised_article)

        # --- Done ---
        st.divider()
        st.success("Pipeline complete — 4 agent steps, 3 artifact schemas, 1 revision loop.")


if __name__ == "__main__":
    main()
```

**Step 3: Test the app locally**

Run: `cd /home/kingjames/multi-agent-pipeline && source venv/bin/activate && streamlit run app.py`
Expected: Browser opens at localhost:8501 showing the pipeline UI. Enter a topic, click Run Pipeline, and verify all 4 stages complete with formatted output.

**Step 4: Commit**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git add app.py .streamlit/ && git commit -m "feat: add Streamlit app with sequential agent pipeline UI"
```

---

### Task 6: README and Deployment Prep

**Files:**
- Create: `README.md`

**Step 1: Write README.md**

```markdown
# Multi-Agent Research Pipeline

A portfolio demo showing three AI agents collaborating via schema-driven structured output.

**[Live Demo](https://multi-agent-pipeline.streamlit.app)** (link active after Streamlit Cloud deployment)

## What It Does

Enter a topic and watch three agents work together:

1. **Researcher** — Analyzes the topic and produces structured findings with relevance scores
2. **Writer** — Drafts a multi-section article from the research findings
3. **Critic** — Evaluates the draft on clarity, accuracy, and engagement
4. **Writer (Revision)** — Revises the article based on the Critic's feedback

Each agent is a **Schemaon** — an atomic reasoning primitive with a defined JSON output schema enforced by the LLM. The output of one agent feeds directly as input to the next with no mapping code. The revision loop demonstrates multi-turn agent coordination via conversation history.

## Architecture

```
User Input (topic)
    ↓
[Researcher] → ResearchFindings schema
    ↓ (direct pass-through)
[Writer] → Article schema
    ↓ (direct pass-through)
[Critic] → Critique schema
    ↓ (appended to Writer's history)
[Writer] → Revised Article schema
```

**Key design decisions:**
- **Schema-first contracts** between agents — no glue code or custom mapping
- **Strict JSON mode** via OpenAI Responses API — guaranteed structured output
- **Conversation history** for revision loops — same output schema, richer context
- **Validated I/O** — jsonschema validation on every agent response

## Tech Stack

- **LLM:** OpenAI Responses API (gpt-5-nano) with strict JSON schema enforcement
- **Agents:** Custom Schemaon framework — schema-bound reasoning primitives
- **Frontend:** Streamlit
- **Validation:** jsonschema

## Run Locally

```bash
git clone https://github.com/vandyand/multi-agent-pipeline.git
cd multi-agent-pipeline
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your OpenAI API key
streamlit run app.py
```

## Project Structure

```
├── app.py           # Streamlit UI
├── agents.py        # Schemaon class + 3 agent definitions
├── llm.py           # OpenAI structured output client
├── schemas/         # 4 artifact schemas (vetted for strict mode)
├── test_llm.py      # LLM client smoke test
└── test_agents.py   # Agent integration tests
```
```

**Step 2: Commit**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && git add README.md && git commit -m "docs: add README with architecture docs and setup instructions"
```

---

### Task 7: Push to GitHub

**Step 1: Create remote repo and push**

Run:
```bash
cd /home/kingjames/multi-agent-pipeline && gh repo create vandyand/multi-agent-pipeline --public --source=. --push
```
Expected: Repo created and all commits pushed.

---

### Task 8: Deploy to Streamlit Cloud

**Step 1: Deployment**

This is a manual step via the Streamlit Cloud web UI:
1. Go to https://share.streamlit.io
2. Connect GitHub repo `vandyand/multi-agent-pipeline`
3. Set main file to `app.py`
4. Add secret: `OPENAI_API_KEY` = your key
5. Deploy

Alternatively, if the `streamlit` CLI supports deployment:
```bash
# Check if CLI deploy is available
streamlit --version
```

**Step 2: Verify deployment**

Visit the deployed URL and run the pipeline with a test topic to confirm all 4 stages work.

**Step 3: Update README with live URL**

Once deployed, update the live demo link in README.md with the actual Streamlit Cloud URL.
