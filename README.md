# Multi-Agent Research Pipeline

A portfolio demo showing three AI agents collaborating via schema-driven structured output.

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
