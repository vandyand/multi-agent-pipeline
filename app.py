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
