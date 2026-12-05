"""
app.py - Scubertech Capitals AI Agent Chatbot (Streamlit + LangGraph)

Deployable directly to Streamlit Community Cloud with `.streamlit/secrets.toml`
and runnable locally with `.env` or `.streamlit/secrets.toml`.
"""

from __future__ import annotations

import uuid
import streamlit as st

from scubertech_agent import (
    GRAPH_IMAGE_PATH,
    build_scubertech_graph,
    ensure_graph_image,
    resume_committee_decision,
    run_chat_turn,
)
from scubertech_config import (
    get_auto_approval_limit,
    get_available_providers,
    get_default_provider,
)

st.set_page_config(
    page_title="Scubertech Capitals | AI Agent",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_compiled_agent():
    """Compile and cache the LangGraph workflow + checkpointer across reruns."""
    graph = build_scubertech_graph()
    png_path, mermaid_src = ensure_graph_image(graph, GRAPH_IMAGE_PATH)
    return graph, png_path, mermaid_src


def _init_session_state():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"scuber-{uuid.uuid4().hex[:8]}"
    if "threads" not in st.session_state:
        st.session_state.threads = [st.session_state.thread_id]
    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}
    if "pending_interrupts" not in st.session_state:
        st.session_state.pending_interrupts = {}
    if "last_traces" not in st.session_state:
        st.session_state.last_traces = {}
    if "last_checks" not in st.session_state:
        st.session_state.last_checks = {}
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None
    if "groq_override" not in st.session_state:
        st.session_state.groq_override = ""
    if "deepseek_override" not in st.session_state:
        st.session_state.deepseek_override = ""


def _create_new_thread():
    new_id = f"scuber-{uuid.uuid4().hex[:8]}"
    st.session_state.threads.insert(0, new_id)
    st.session_state.thread_id = new_id


def _execute_user_prompt(
    graph,
    thread_id: str,
    prompt_text: str,
    provider: str,
    api_key_override: str,
    auto_limit_inr: int,
):
    history = st.session_state.chat_histories.setdefault(thread_id, [])
    history.append({"role": "user", "content": prompt_text})

    with st.status("Running Scubertech Capitals LangGraph workflow...", expanded=True) as status_box:
        st.write("1. Triaging intent & extracting deal parameters...")
        result = run_chat_turn(
            graph=graph,
            thread_id=thread_id,
            user_message=prompt_text,
            provider=provider,
            api_key_override=api_key_override,
            auto_limit_inr=auto_limit_inr,
        )

        traces = result.get("turn_trace", [])
        for step in traces:
            st.write(f"• {step}")

        st.session_state.last_traces[thread_id] = traces
        st.session_state.last_checks[thread_id] = result.get("checks", [])

        if "__interrupt__" in result:
            interrupt_payload = result["__interrupt__"][0].value
            st.session_state.pending_interrupts[thread_id] = interrupt_payload
            status_box.update(
                label="Paused at Investment Committee Approval Gate (Human-in-the-Loop)",
                state="complete",
                expanded=False,
            )
            history.append(
                {
                    "role": "assistant",
                    "content": (
                        f"⏸️ **Deal paused for Investment Committee review** — "
                        f"**{interrupt_payload['client_name']}** "
                        f"({interrupt_payload['facility_type']}, "
                        f"INR {interrupt_payload['amount_inr']:,}). "
                        "Please review the due-diligence findings and choose Approve or Reject below."
                    ),
                }
            )
        else:
            st.session_state.pending_interrupts.pop(thread_id, None)
            status_box.update(
                label="Workflow completed",
                state="complete",
                expanded=False,
            )
            answer = result.get("final_response", "Completed.")
            history.append({"role": "assistant", "content": answer})


def main():
    _init_session_state()
    graph, png_path, mermaid_src = get_compiled_agent()

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 🏦 Scubertech Capitals")
        st.caption("Domain: **Scubertech** · Sub-domain: **Scubertech Capitals**")
        st.divider()

        with st.expander("🔑 LLM Provider & Secrets", expanded=False):
            st.session_state.groq_override = st.text_input(
                "Session Groq Key (optional)",
                value=st.session_state.groq_override,
                type="password",
                help="Overrides GROQ_API_KEY from Streamlit secrets / .env for this browser session.",
            )
            st.session_state.deepseek_override = st.text_input(
                "Session DeepSeek Key (optional)",
                value=st.session_state.deepseek_override,
                type="password",
                help="Overrides DEEPSEEK_API_KEY from Streamlit secrets / .env for this browser session.",
            )

        available_providers = get_available_providers(
            st.session_state.groq_override,
            st.session_state.deepseek_override,
        )
        default_provider = get_default_provider(
            st.session_state.groq_override,
            st.session_state.deepseek_override,
        )

        if available_providers:
            selected_provider = st.selectbox(
                "Active LLM Provider",
                options=available_providers,
                index=available_providers.index(default_provider),
            )
            st.success(f"Connected: **{selected_provider}**")
            active_override = (
                st.session_state.groq_override
                if selected_provider == "Groq"
                else st.session_state.deepseek_override
            )
        else:
            selected_provider = "none"
            active_override = ""
            st.error(
                "No API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` in "
                "Streamlit Secrets (or enter one above)."
            )

        auto_limit_inr = st.slider(
            "Auto-Approval Limit (INR)",
            min_value=100_000,
            max_value=5_000_000,
            value=get_auto_approval_limit(),
            step=100_000,
            format="₹%d",
            help="Capital requests above this threshold pause for Investment Committee approval.",
        )

        st.divider()
        st.markdown("### 🧵 Conversation Threads")
        col_new, col_lbl = st.columns([1, 1])
        with col_new:
            if st.button("➕ New Thread", width="stretch"):
                _create_new_thread()
                st.rerun()
        with col_lbl:
            st.caption(f"Total: {len(st.session_state.threads)}")

        st.session_state.thread_id = st.selectbox(
            "Active Thread",
            options=st.session_state.threads,
            index=st.session_state.threads.index(st.session_state.thread_id),
        )

        st.divider()
        st.markdown("### ⚡ Sample Prompts")
        samples = [
            (
                "💬 General Advisory",
                "What financing solutions does Scubertech Capitals offer for growth-stage tech companies?",
            ),
            (
                "✅ Auto-Approve (≤ Limit)",
                "Process a INR 350,000 working capital facility for Kaveri Cloud Systems with low risk.",
            ),
            (
                "🛑 IC Approval (> Limit)",
                "We need INR 2,500,000 venture debt for NovaGrid Robotics to scale manufacturing.",
            ),
            (
                "📊 Portfolio Risk Audit",
                "Run a portfolio risk audit for Scubertech Mobility Holdings with medium risk exposure.",
            ),
        ]
        for label, sample_text in samples:
            if st.button(label, width="stretch"):
                st.session_state.queued_prompt = sample_text
                st.rerun()

    # -----------------------------------------------------------------------
    # Main Header & Tabs
    # -----------------------------------------------------------------------
    st.title("Scubertech Capitals — Autonomous Capital & Risk Agent")
    st.caption(
        "Powered by LangGraph: AI Triage & Routing · 3x Parallel Due Diligence · "
        "Compliance Critic Loop · Persistent Checkpointing · Human-in-the-Loop IC Gate"
    )

    tab_chat, tab_graph = st.tabs(["💬 AI Agent & Approval Desk", "🕸️ Workflow Graph & State Inspector"])

    active_thread = st.session_state.thread_id
    history = st.session_state.chat_histories.setdefault(active_thread, [])
    pending_ic = st.session_state.pending_interrupts.get(active_thread)

    # -----------------------------------------------------------------------
    # Tab 1: Chatbot + Human-in-the-Loop Desk
    # -----------------------------------------------------------------------
    with tab_chat:
        if not history:
            st.info(
                "Ask a general advisory question, submit a capital financing request, or "
                "request a portfolio risk audit. Try a **Sample Prompt** from the sidebar "
                "or type your own message below."
            )

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Execution trace & parallel checks from latest turn
        latest_trace = st.session_state.last_traces.get(active_thread, [])
        latest_checks = st.session_state.last_checks.get(active_thread, [])
        if latest_trace or latest_checks:
            with st.expander("🔍 Latest LangGraph Execution Trace & Parallel Due-Diligence Checks"):
                if latest_checks:
                    st.markdown("**Parallel Due-Diligence Outputs:**")
                    for chk in latest_checks:
                        st.markdown(f"- {chk}")
                if latest_trace:
                    st.markdown("**Node Execution Sequence:**")
                    for idx, step in enumerate(latest_trace, start=1):
                        st.markdown(f"{idx}. `{step}`")

        # Human-in-the-Loop Investment Committee Panel
        if pending_ic:
            st.divider()
            with st.container(border=True):
                st.subheader("🏛️ Investment Committee Approval Required")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Client", pending_ic["client_name"])
                m2.metric("Facility", pending_ic["facility_type"])
                m3.metric("Amount", f"INR {pending_ic['amount_inr']:,}")
                m4.metric("Risk / Critic", f"{pending_ic['risk_tier'].upper()} · {pending_ic['compliance_score']}/10")

                with st.expander("View Parallel Checks & Draft Executive Memo", expanded=True):
                    for chk in pending_ic.get("checks", []):
                        st.markdown(f"- {chk}")
                    st.markdown("---")
                    st.markdown(pending_ic.get("draft_memo", ""))

                ic_note = st.text_input(
                    "Investment Committee Note (optional)",
                    key=f"ic_note_{active_thread}",
                    placeholder="e.g., Approved subject to 1.25x receivable coverage covenant.",
                )

                b1, b2, b3 = st.columns(3)
                chosen_decision = None
                if b1.button("✅ Approve", type="primary", width="stretch"):
                    chosen_decision = "approve"
                elif b2.button("📝 Approve w/ Conditions", width="stretch"):
                    chosen_decision = "approve_with_conditions"
                elif b3.button("❌ Reject", width="stretch"):
                    chosen_decision = "reject"

                if chosen_decision:
                    if selected_provider == "none":
                        st.error("Configure GROQ_API_KEY or DEEPSEEK_API_KEY before resuming.")
                    else:
                        try:
                            resumed = resume_committee_decision(
                                graph=graph,
                                thread_id=active_thread,
                                decision=chosen_decision,
                                note=ic_note,
                                provider=selected_provider,
                                api_key_override=active_override,
                                auto_limit_inr=auto_limit_inr,
                            )
                            st.session_state.pending_interrupts.pop(active_thread, None)
                            st.session_state.last_traces[active_thread] = resumed.get("turn_trace", [])
                            history.append(
                                {
                                    "role": "assistant",
                                    "content": resumed.get("final_response", "Decision recorded."),
                                }
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Error resuming workflow: {exc}")

        # Chat input handling (including sidebar queued sample prompts)
        typed_prompt = st.chat_input(
            "Ask Scubertech Capitals AI Agent (advisory, capital request, or risk audit)...",
            disabled=(pending_ic is not None or selected_provider == "none"),
        )
        prompt_to_run = st.session_state.queued_prompt or typed_prompt
        if st.session_state.queued_prompt:
            st.session_state.queued_prompt = None

        if prompt_to_run:
            if selected_provider == "none":
                st.error("Please configure a Groq or DeepSeek API key in the sidebar or Streamlit Secrets.")
            elif pending_ic is not None:
                st.warning("Please complete the pending Investment Committee approval above first.")
            else:
                try:
                    _execute_user_prompt(
                        graph=graph,
                        thread_id=active_thread,
                        prompt_text=prompt_to_run,
                        provider=selected_provider,
                        api_key_override=active_override,
                        auto_limit_inr=auto_limit_inr,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Workflow execution error: {exc}")

    # -----------------------------------------------------------------------
    # Tab 2: Graph Diagram & State Inspector
    # -----------------------------------------------------------------------
    with tab_graph:
        col_img, col_info = st.columns([1.2, 1])
        with col_img:
            st.subheader("Compiled LangGraph Topology")
            if png_path and png_path.exists():
                st.image(
                    str(png_path),
                    caption="Scubertech Capitals Agent Graph (generated by LangGraph)",
                    width="stretch",
                )
            else:
                st.info("PNG rendering unavailable offline; showing Mermaid definition below.")
                st.code(mermaid_src, language="mermaid")

        with col_info:
            st.subheader("LangGraph Features Used")
            st.markdown(
                """
                - **AI Triage & Structured Output**: `triage_request` uses Pydantic (`IntentTriage`) to route between conversational advisory, capital requests, and portfolio risk audits.
                - **Multi-Turn Memory**: `messages` uses `add_messages` so follow-up advisory questions retain full thread context.
                - **Parallel Fan-Out / Fan-In**: `dispatch_checks` runs **KYC/AML**, **Credit & Liquidity**, and **Market & Collateral** checks simultaneously before joining at `draft_capital_memo`.
                - **Self-Correction Loop**: `review_memo` scores drafts via `MemoQualityReview`; scores `< 7` loop back to `draft_capital_memo` (capped at 2 attempts).
                - **Human-in-the-Loop (`interrupt`)**: Deals above the INR limit or flagged `high` risk pause at `committee_approval` and resume via `Command(resume=...)`.
                - **Checkpointing**: Persisted with `SqliteSaver` (and automatic `MemorySaver` fallback on ephemeral hosts).
                """
            )

            st.subheader(f"Active Thread State (`{active_thread}`)")
            try:
                snapshot = graph.get_state({"configurable": {"thread_id": active_thread}})
                values = snapshot.values or {}
                if values:
                    st.json(
                        {
                            "intent": values.get("intent"),
                            "client_name": values.get("client_name"),
                            "facility_type": values.get("facility_type"),
                            "amount_inr": values.get("amount_inr"),
                            "risk_tier": values.get("risk_tier"),
                            "compliance_score": values.get("compliance_score"),
                            "turn_rewrites": values.get("turn_rewrites"),
                            "human_decision": values.get("human_decision"),
                            "audit_log_count": len(values.get("audit_log", [])),
                        }
                    )
                    with st.expander("Mermaid Graph Definition"):
                        st.code(mermaid_src, language="mermaid")
                else:
                    st.caption("No state recorded on this thread yet. Send a message to start.")
            except Exception as exc:
                st.caption(f"State inspector unavailable: {exc}")


if __name__ == "__main__":
    main()
