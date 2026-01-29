# Multi-Agent Pipeline — Design Document

## Purpose

Portfolio demo showing multi-agent coordination with schema-driven structured output. A Streamlit app where a user enters a topic and watches three agents (Researcher, Writer, Critic) collaborate — including a revision loop where the Writer revises based on the Critic's feedback.

Deployed to Streamlit Cloud with a live URL. Clean GitHub repo clients can browse.

## Architecture

### Pipeline Flow

```
User enters topic (string)
  → Researcher → ResearchFindings (artifact schema)
  → Writer (pass 1) → Article (artifact schema)
  → Critic → Critique (artifact schema)
  → Writer (pass 2, with message history + critique) → Revised Article
  → Display all stages to user
```

### Artifact Schemas (4 total)

Schemas serve as contracts between agents. One agent's output schema matches the next agent's expected input — no mapping code needed.

1. **ResearchQuery** — `{topic: string, depth: string}` — user input to Researcher
2. **ResearchFindings** — `{findings: [{fact, source, relevance}], summary}` — Researcher output, Writer input
3. **Article** — `{title, sections: [{heading, content}], word_count}` — Writer output, Critic input
4. **Critique** — `{scores: {clarity, accuracy, engagement}, feedback: [string], overall_grade}` — Critic output, fed back to Writer via message history

Generated using `~/agents/openai_json_schemas/openai_gen_vetted_schema.sh` to ensure compatibility with OpenAI strict JSON mode.

### Revision Loop

The Writer handles both initial drafting and revision via message history, not schema changes:

- **Pass 1:** messages = [system_prompt, ResearchFindings]  → Article
- **Pass 2:** messages = [system_prompt, ResearchFindings, Article, Critique] → Revised Article

Output schema (Article) stays the same both passes. Conversation history grows naturally.

## Project Structure

```
multi-agent-pipeline/
├── app.py                  # Streamlit entry point
├── agents.py               # Schemaon class + 3 agent definitions
├── llm.py                  # Python-native OpenAI structured output client
├── schemas/
│   ├── research_query.json
│   ├── research_findings.json
│   ├── article.json
│   └── critique.json
├── requirements.txt        # streamlit, openai, jsonschema
├── .streamlit/
│   └── config.toml         # Theme config
├── .env.example            # OPENAI_API_KEY=sk-...
├── .gitignore
└── README.md
```

## Components

### `llm.py` — OpenAI Structured Output Client

Python-native replacement for the bash `openai_json_of_schema.sh`. ~30 lines. Uses `openai` Python SDK directly.

- Calls OpenAI Responses API (`/v1/responses`) with `text.format = {type: "json_schema", strict: true, schema: ...}`
- Model: `gpt-5-nano` (configurable via env var)
- Single retry on failure
- No subprocess, no temp files — runs on Streamlit Cloud

### `agents.py` — Schemaon Class + Agent Definitions

Simplified self-contained Schemaon:

```python
@dataclass
class Schemaon:
    id: str
    system_prompt: str
    output_schema: dict

    def process(self, input_data, history=None) -> tuple[dict, list]:
        # Build messages, call LLM, validate output, return (result, updated_history)
```

Three agents defined at module level: `researcher`, `writer`, `critic`.

### `app.py` — Streamlit UI

Single-page layout:
- Text input + "Run Pipeline" button
- Four sections revealed sequentially (Researcher, Writer Draft, Critic, Writer Revised)
- Each section shows formatted output + collapsible "Raw JSON" expander
- Spinner on active agent
- Sidebar with architecture explanation

## Tech Stack

- **LLM:** OpenAI API (gpt-5-nano, Responses API with strict JSON schema)
- **Frontend:** Streamlit
- **Validation:** jsonschema
- **Deployment:** Streamlit Cloud (free tier)

## Schema Generation

All 4 artifact schemas generated via:
```bash
~/agents/openai_json_schemas/openai_gen_vetted_schema.sh --message "<description>"
```
This ensures schemas are validated against OpenAI's strict mode before any code is written.
