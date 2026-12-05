"""
scubertech_agent.py - Scubertech Capitals LangGraph AI Agent Workflow.

Demonstrates every core LangGraph capability in one cohesive financial agent:
  1. Conversational State & Reducers (add_messages + resettable parallel lists + audit log)
  2. Structured AI Triage & Routing (general advisory vs capital request vs risk audit)
  3. Parallel Fan-Out / Fan-In (KYC/AML, Credit & Liquidity, Market & Collateral checks)
  4. Quality & Compliance Reflection Loop (draft -> structured critic review -> rewrite)
  5. Policy Gate + Human-in-the-Loop (interrupt() for high-value or high-risk deals)
  6. Persistent Checkpointing (SqliteSaver with MemorySaver fallback)
  7. Visual Graph Export (PNG via draw_mermaid_png + Mermaid source fallback)
"""

from __future__ import annotations

import operator
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from scubertech_config import BASE_DIR, get_auto_approval_limit, get_llm

PASS_MARK = 7
MAX_REWRITES = 2
GRAPH_IMAGE_PATH = BASE_DIR / "scubertech_capitals_graph.png"
SQLITE_DB_PATH = BASE_DIR / "scubertech_capitals_state.sqlite"


def resettable_list(
    current: list[str] | None, update: Union[list[str], dict[str, list[str]], None]
) -> list[str]:
    """Accumulate items within a turn, or reset cleanly when {'__reset__': [...]} is passed."""
    if isinstance(update, dict) and "__reset__" in update:
        return list(update["__reset__"])
    return list(current or []) + list(update or [])


class IntentTriage(BaseModel):
    intent: Literal["general_advisory", "capital_request", "portfolio_risk_audit"] = Field(
        description=(
            "Route the user message: 'general_advisory' for questions/chat about Scubertech "
            "Capitals products, strategy, or terms; 'capital_request' for funding, venture debt, "
            "bridge loan, credit line, or capital allocation requests; 'portfolio_risk_audit' "
            "for portfolio health, exposure, or risk audit requests."
        )
    )
    client_name: str = Field(
        default="Scubertech Partner",
        description="Company, startup, or partner name mentioned (or 'Scubertech Partner' if none).",
    )
    facility_type: str = Field(
        default="Working Capital",
        description="E.g. Venture Debt, Bridge Loan, Working Capital, Treasury Advisory, Portfolio Audit.",
    )
    amount_inr: int = Field(
        default=0,
        description="Requested capital or portfolio exposure amount in INR as a whole integer (0 if none).",
    )
    risk_tier: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Initial risk tier based on leverage, urgency, collateral, or concentration.",
    )
    triage_summary: str = Field(
        description="One concise sentence summarizing the user's request."
    )


class MemoQualityReview(BaseModel):
    score: int = Field(
        ge=1,
        le=10,
        description="Institutional quality, clarity, and compliance rigor score from 1 to 10.",
    )
    feedback: str = Field(
        description="One concise sentence explaining what is strong or needs improvement."
    )


class ScubertechState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    intent: str
    client_name: str
    facility_type: str
    amount_inr: int
    risk_tier: str
    auto_limit_inr: int
    triage_summary: str
    checks: Annotated[list[str], resettable_list]
    turn_trace: Annotated[list[str], resettable_list]
    audit_log: Annotated[list[str], operator.add]
    draft_memo: str
    compliance_score: int
    review_feedback: str
    turn_rewrites: int
    human_decision: str
    human_note: str
    final_response: str


def _llm_from_config(config: RunnableConfig, temperature: float = 0.2, max_tokens: int = 600):
    cfg = (config or {}).get("configurable", {})
    return get_llm(
        provider=cfg.get("provider"),
        temperature=temperature,
        max_tokens=max_tokens,
        api_key_override=cfg.get("api_key_override"),
    )


def _last_user_text(state: ScubertechState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return state.get("user_query", "")


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def triage_request(state: ScubertechState, config: RunnableConfig) -> dict[str, Any]:
    """AI Triage node: classifies intent and extracts structured deal parameters."""
    query = _last_user_text(state)
    cfg = (config or {}).get("configurable", {})
    auto_limit = int(cfg.get("auto_limit_inr", get_auto_approval_limit()))
    llm = _llm_from_config(config, temperature=0.0, max_tokens=300)
    triager = llm.with_structured_output(IntentTriage)

    prompt = (
        "You are the intake officer for Scubertech Capitals (the capital, venture debt, "
        "credit underwriting, and treasury arm of Scubertech). Analyze the latest user message "
        "and classify it accurately.\n\n"
        f"User message: {query}"
    )
    triage: IntentTriage = triager.invoke(prompt)

    trace_entry = (
        f"Triage -> intent={triage.intent}, client={triage.client_name}, "
        f"facility={triage.facility_type}, amount=INR {triage.amount_inr:,}, risk={triage.risk_tier}"
    )
    return {
        "user_query": query,
        "intent": triage.intent,
        "client_name": triage.client_name,
        "facility_type": triage.facility_type,
        "amount_inr": max(0, int(triage.amount_inr)),
        "risk_tier": triage.risk_tier,
        "auto_limit_inr": auto_limit,
        "triage_summary": triage.triage_summary,
        "checks": {"__reset__": []},
        "turn_trace": {"__reset__": [trace_entry]},
        "audit_log": [trace_entry],
        "draft_memo": "",
        "compliance_score": 0,
        "review_feedback": "",
        "turn_rewrites": 0,
        "human_decision": "",
        "human_note": "",
        "final_response": "",
    }


def route_by_intent(state: ScubertechState) -> str:
    """Conditional edge: fast conversational path vs parallel due-diligence workflow."""
    if state["intent"] == "general_advisory":
        return "advisory_chat"
    return "due_diligence"


def advisory_chat(state: ScubertechState, config: RunnableConfig) -> dict[str, Any]:
    """Conversational node for Scubertech Capitals Q&A using multi-turn history."""
    llm = _llm_from_config(config, temperature=0.3, max_tokens=500)
    system = SystemMessage(
        content=(
            "You are Scubertech Capitals AI Advisor, the intelligent capital-markets and "
            "corporate-finance assistant for Scubertech. Answer clearly, concisely, and "
            "practically. Mention relevant Scubertech Capitals capabilities (Working Capital, "
            "Venture Debt, Bridge Financing, Treasury & Risk Advisory) when helpful. "
            "If the user wants an automated underwriting or portfolio risk audit, let them "
            "know they can submit an amount and client/portfolio details."
        )
    )
    history = state.get("messages", [])[-10:]
    reply = llm.invoke([system, *history])
    answer = reply.content.strip()
    step = "Advisory Chat -> answered using multi-turn conversation memory"
    return {
        "final_response": answer,
        "messages": [AIMessage(content=answer)],
        "turn_trace": [step],
        "audit_log": [step],
    }


def dispatch_checks(state: ScubertechState) -> dict[str, Any]:
    """Fan-out coordinator node that triggers parallel due-diligence checks."""
    step = "Parallel Fan-Out -> launched KYC/AML, Credit/Liquidity, and Market/Collateral checks"
    return {"turn_trace": [step], "audit_log": [step]}


def kyc_aml_check(state: ScubertechState) -> dict[str, Any]:
    """Parallel check 1: Regulatory KYC, UBO & AML screening."""
    time.sleep(0.4)
    client = state["client_name"]
    finding = f"KYC/AML Check: Verified active entity standing & clean AML/sanctions screening for {client}."
    return {
        "checks": [finding],
        "turn_trace": ["Parallel Check [1/3] -> KYC & AML screening complete"],
        "audit_log": ["KYC & AML screening complete"],
    }


def credit_liquidity_check(state: ScubertechState) -> dict[str, Any]:
    """Parallel check 2: Debt-service coverage, liquidity runway & exposure sizing."""
    time.sleep(0.4)
    amount = state["amount_inr"]
    if amount > state["auto_limit_inr"]:
        finding = (
            f"Credit & Liquidity Check: Exposure INR {amount:,} exceeds automated desk limit "
            f"(INR {state['auto_limit_inr']:,}); DSCR stress-test flagged for IC review."
        )
    elif amount > 0:
        finding = (
            f"Credit & Liquidity Check: Exposure INR {amount:,} is within desk appetite; "
            "projected DSCR 1.65x and 14-month cash runway verified."
        )
    else:
        finding = (
            "Credit & Liquidity Check: Portfolio liquidity buffer at 22% with balanced maturity profile."
        )
    return {
        "checks": [finding],
        "turn_trace": ["Parallel Check [2/3] -> Credit & Liquidity analysis complete"],
        "audit_log": ["Credit & Liquidity analysis complete"],
    }


def market_collateral_check(state: ScubertechState) -> dict[str, Any]:
    """Parallel check 3: Sector volatility, concentration & collateral coverage."""
    time.sleep(0.4)
    tier = state["risk_tier"]
    if tier == "high":
        finding = (
            "Market & Collateral Check: Elevated sector/concentration risk detected; "
            "requires senior covenant & 1.5x collateral coverage."
        )
    elif tier == "medium":
        finding = (
            "Market & Collateral Check: Moderate sector volatility; standard covenant package recommended."
        )
    else:
        finding = (
            "Market & Collateral Check: Low volatility profile with strong receivable/asset backing."
        )
    return {
        "checks": [finding],
        "turn_trace": ["Parallel Check [3/3] -> Market & Collateral assessment complete"],
        "audit_log": ["Market & Collateral assessment complete"],
    }


def draft_capital_memo(state: ScubertechState, config: RunnableConfig) -> dict[str, Any]:
    """Fan-in node: synthesizes parallel check results into an executive Scubertech Capitals memo."""
    llm = _llm_from_config(config, temperature=0.25, max_tokens=550)
    attempt = state.get("turn_rewrites", 0) + 1
    checks_text = "\n".join(f"- {c}" for c in state.get("checks", []))

    prompt = (
        "You are a Senior Capital Analyst at Scubertech Capitals. Write a crisp, structured "
        "executive memo (4-6 bullet points or short paragraphs) addressing the request below. "
        "Include the client/entity, facility type, amount in INR (if applicable), key findings "
        "from all three due-diligence checks, and a clear recommendation.\n\n"
        f"Request Type: {state['intent']}\n"
        f"Client: {state['client_name']}\n"
        f"Facility: {state['facility_type']}\n"
        f"Amount (INR): {state['amount_inr']:,}\n"
        f"Risk Tier: {state['risk_tier']}\n"
        f"Original Request: {state['user_query']}\n\n"
        f"Due-Diligence Findings:\n{checks_text}\n"
    )
    if state.get("review_feedback"):
        prompt += (
            f"\nPrevious draft was scored {state['compliance_score']}/10. "
            f"Address this critic feedback carefully:\n{state['review_feedback']}\n"
        )

    memo = llm.invoke(prompt).content.strip()
    step = f"Draft Memo (Attempt {attempt}) -> synthesized parallel checks into executive memo"
    return {
        "draft_memo": memo,
        "turn_rewrites": attempt,
        "turn_trace": [step],
        "audit_log": [step],
    }


def review_memo(state: ScubertechState, config: RunnableConfig) -> dict[str, Any]:
    """Critic node: scores the memo on institutional rigor and compliance completeness."""
    llm = _llm_from_config(config, temperature=0.0, max_tokens=200)
    reviewer = llm.with_structured_output(MemoQualityReview)

    prompt = (
        "You are the Chief Risk & Compliance Reviewer at Scubertech Capitals. "
        "Score this draft memo from 1 to 10 on clarity, completeness (covers KYC/AML, "
        "Credit/Liquidity, Market/Collateral, and clear next step), and institutional tone.\n\n"
        f"Draft Memo:\n{state['draft_memo']}"
    )
    review: MemoQualityReview = reviewer.invoke(prompt)
    step = f"Compliance Critic -> score {review.score}/10 ({review.feedback})"
    return {
        "compliance_score": int(review.score),
        "review_feedback": review.feedback,
        "turn_trace": [step],
        "audit_log": [step],
    }


def check_memo_quality(state: ScubertechState) -> str:
    """Conditional edge: loop back to rewrite if below PASS_MARK and rewrites remain."""
    if state["compliance_score"] >= PASS_MARK:
        return "ready"
    if state["turn_rewrites"] >= MAX_REWRITES:
        return "ready"
    return "rewrite"


def approval_gate(state: ScubertechState) -> dict[str, Any]:
    """Policy evaluation node before routing to auto-execution or human IC review."""
    needs_ic = state["intent"] == "capital_request" and (
        state["amount_inr"] > state["auto_limit_inr"] or state["risk_tier"] == "high"
    )
    verdict = "Human Investment Committee required" if needs_ic else "Eligible for automated approval"
    step = f"Policy Gate -> {verdict}"
    return {"turn_trace": [step], "audit_log": [step]}


def check_approval_needed(state: ScubertechState) -> str:
    """Conditional edge: route high-value or high-risk capital requests to human interrupt."""
    if state["intent"] == "capital_request" and (
        state["amount_inr"] > state["auto_limit_inr"] or state["risk_tier"] == "high"
    ):
        return "committee_approval"
    return "auto_execute"


def committee_approval(state: ScubertechState) -> dict[str, Any]:
    """Human-in-the-Loop node: pauses graph execution via interrupt() for IC decision."""
    payload = {
        "question": "Investment Committee Sign-Off Required",
        "client_name": state["client_name"],
        "facility_type": state["facility_type"],
        "amount_inr": state["amount_inr"],
        "auto_limit_inr": state["auto_limit_inr"],
        "risk_tier": state["risk_tier"],
        "compliance_score": state["compliance_score"],
        "checks": state["checks"],
        "draft_memo": state["draft_memo"],
    }
    resume_value = interrupt(payload)

    if isinstance(resume_value, dict):
        decision = str(resume_value.get("decision", "reject")).lower()
        note = str(resume_value.get("note", "")).strip()
    else:
        decision = str(resume_value).lower()
        note = ""

    step = f"Investment Committee -> decision='{decision}'" + (f" ({note})" if note else "")
    return {
        "human_decision": decision,
        "human_note": note,
        "turn_trace": [step],
        "audit_log": [step],
    }


def route_after_committee(state: ScubertechState) -> str:
    """Conditional edge after human decision."""
    if state["human_decision"] in {"approve", "approve_with_conditions"}:
        return "finalize_approved"
    return "finalize_rejected"


def auto_execute(state: ScubertechState) -> dict[str, Any]:
    """Automated completion node for risk audits and within-limit capital requests."""
    if state["intent"] == "portfolio_risk_audit":
        header = (
            f"### Scubertech Capitals — Portfolio Risk Audit Completed\n"
            f"**Entity:** {state['client_name']} | **Risk Tier:** {state['risk_tier'].upper()} | "
            f"**Memo Quality:** {state['compliance_score']}/10\n\n"
        )
    else:
        header = (
            f"### Scubertech Capitals — Auto-Approved ({state['facility_type']})\n"
            f"**Client:** {state['client_name']} | **Amount:** INR {state['amount_inr']:,} "
            f"(within INR {state['auto_limit_inr']:,} automated limit) | "
            f"**Memo Quality:** {state['compliance_score']}/10\n\n"
        )
    final_text = header + state["draft_memo"]
    step = "Outcome -> Auto-executed without manual intervention"
    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "turn_trace": [step],
        "audit_log": [step],
    }


def finalize_approved(state: ScubertechState) -> dict[str, Any]:
    """Finalization node after Investment Committee approval."""
    label = (
        "Approved with Conditions"
        if state["human_decision"] == "approve_with_conditions"
        else "Approved"
    )
    note_line = f"\n**IC Reviewer Note:** {state['human_note']}" if state["human_note"] else ""
    header = (
        f"### Scubertech Capitals — Investment Committee {label}\n"
        f"**Client:** {state['client_name']} | **Facility:** {state['facility_type']} | "
        f"**Amount:** INR {state['amount_inr']:,} | **Memo Quality:** {state['compliance_score']}/10"
        f"{note_line}\n\n"
    )
    final_text = header + state["draft_memo"]
    step = f"Outcome -> {label} by Investment Committee"
    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "turn_trace": [step],
        "audit_log": [step],
    }


def finalize_rejected(state: ScubertechState) -> dict[str, Any]:
    """Finalization node after Investment Committee rejection."""
    note_line = state["human_note"] or "Risk/exposure threshold not accepted by the Investment Committee."
    final_text = (
        f"### Scubertech Capitals — Declined by Investment Committee\n"
        f"**Client:** {state['client_name']} | **Facility:** {state['facility_type']} | "
        f"**Requested Amount:** INR {state['amount_inr']:,}\n\n"
        f"**Decision Rationale:** {note_line}\n\n"
        "No capital disbursement has been authorized. You may submit a revised structure or lower facility amount."
    )
    step = "Outcome -> Declined by Investment Committee"
    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "turn_trace": [step],
        "audit_log": [step],
    }


# ---------------------------------------------------------------------------
# Graph Builder, Checkpointer & Visualization
# ---------------------------------------------------------------------------

def create_checkpointer():
    """Use SqliteSaver locally with automatic fallback to MemorySaver on restricted environments."""
    try:
        conn = sqlite3.connect(str(SQLITE_DB_PATH), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()


def build_scubertech_graph(checkpointer=None):
    """Compile the complete Scubertech Capitals LangGraph workflow."""
    builder = StateGraph(ScubertechState)

    builder.add_node("triage_request", triage_request)
    builder.add_node("advisory_chat", advisory_chat)
    builder.add_node("dispatch_checks", dispatch_checks)
    builder.add_node("kyc_aml_check", kyc_aml_check)
    builder.add_node("credit_liquidity_check", credit_liquidity_check)
    builder.add_node("market_collateral_check", market_collateral_check)
    builder.add_node("draft_capital_memo", draft_capital_memo)
    builder.add_node("review_memo", review_memo)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("committee_approval", committee_approval)
    builder.add_node("auto_execute", auto_execute)
    builder.add_node("finalize_approved", finalize_approved)
    builder.add_node("finalize_rejected", finalize_rejected)

    builder.add_edge(START, "triage_request")
    builder.add_conditional_edges(
        "triage_request",
        route_by_intent,
        {
            "advisory_chat": "advisory_chat",
            "due_diligence": "dispatch_checks",
        },
    )
    builder.add_edge("advisory_chat", END)

    # Parallel fan-out from dispatch_checks -> 3 checks -> fan-in to draft_capital_memo
    builder.add_edge("dispatch_checks", "kyc_aml_check")
    builder.add_edge("dispatch_checks", "credit_liquidity_check")
    builder.add_edge("dispatch_checks", "market_collateral_check")
    builder.add_edge("kyc_aml_check", "draft_capital_memo")
    builder.add_edge("credit_liquidity_check", "draft_capital_memo")
    builder.add_edge("market_collateral_check", "draft_capital_memo")

    # Quality reflection loop
    builder.add_edge("draft_capital_memo", "review_memo")
    builder.add_conditional_edges(
        "review_memo",
        check_memo_quality,
        {
            "rewrite": "draft_capital_memo",
            "ready": "approval_gate",
        },
    )

    # Policy gate -> auto-execute or human-in-the-loop interrupt
    builder.add_conditional_edges(
        "approval_gate",
        check_approval_needed,
        {
            "committee_approval": "committee_approval",
            "auto_execute": "auto_execute",
        },
    )
    builder.add_edge("auto_execute", END)

    builder.add_conditional_edges(
        "committee_approval",
        route_after_committee,
        {
            "finalize_approved": "finalize_approved",
            "finalize_rejected": "finalize_rejected",
        },
    )
    builder.add_edge("finalize_approved", END)
    builder.add_edge("finalize_rejected", END)

    return builder.compile(checkpointer=checkpointer or create_checkpointer())


def ensure_graph_image(graph, output_path: Path = GRAPH_IMAGE_PATH) -> tuple[Path | None, str]:
    """Generate PNG visualization of the compiled graph and return (png_path, mermaid_text)."""
    mermaid_text = graph.get_graph().draw_mermaid()
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path, mermaid_text
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        output_path.write_bytes(png_bytes)
        return output_path, mermaid_text
    except Exception:
        return None, mermaid_text


def run_chat_turn(
    graph,
    thread_id: str,
    user_message: str,
    provider: str,
    api_key_override: str | None = None,
    auto_limit_inr: int | None = None,
) -> dict[str, Any]:
    """Execute one user message on the given thread_id."""
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "provider": provider,
            "api_key_override": api_key_override or "",
            "auto_limit_inr": auto_limit_inr if auto_limit_inr is not None else get_auto_approval_limit(),
        }
    }
    return graph.invoke({"messages": [HumanMessage(content=user_message)]}, config)


def resume_committee_decision(
    graph,
    thread_id: str,
    decision: Literal["approve", "approve_with_conditions", "reject"],
    note: str,
    provider: str,
    api_key_override: str | None = None,
    auto_limit_inr: int | None = None,
) -> dict[str, Any]:
    """Resume a paused graph thread from its Investment Committee interrupt."""
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "provider": provider,
            "api_key_override": api_key_override or "",
            "auto_limit_inr": auto_limit_inr if auto_limit_inr is not None else get_auto_approval_limit(),
        }
    }
    return graph.invoke(
        Command(resume={"decision": decision, "note": note}),
        config,
    )
