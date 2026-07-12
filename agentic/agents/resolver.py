"""Resolver agent: handles action requests with the CultPass support
tools via a MANUAL LLM tool-calling loop (bind_tools + ToolMessage),
keeping the orchestration hand-built as the instructions require.

Escalates when an operation is blocked by policy or fails.
"""
import json

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agentic.state import TicketState
from agentic.tools.cultpass_tools import SUPPORT_TOOLS
from agentic.tools.logger import decision_logger

RESOLVER_PROMPT = """You are the UDA-Hub resolver agent performing account operations for CultPass customers.

You have tools to look up accounts, manage subscriptions (pause/cancel/reactivate) and cancel reservations.

Rules:
- ALWAYS look up the account first (get_account_details) before any operation, using the customer's user id or email from the context.
- Perform ONLY the operation the customer asked for. Confirm what you did with specifics from the tool results.
- Refunds cannot be processed automatically: acknowledge the request and state it will be handed to a human agent.
- If a tool reports the account is blocked or an operation fails, DO NOT retry more than once; explain that the case is being escalated to a human agent.
- Base every statement on tool results. Never invent account data.

Customer identity: external_user_id={external_user_id}, name={name}
Customer context (long-term memory):
{context}
"""

MAX_TOOL_ROUNDS = 4


def resolver_agent(state: TicketState, config: RunnableConfig) -> dict:
    llm = config["configurable"]["llm"]
    llm_with_tools = llm.bind_tools(SUPPORT_TOOLS)
    tools_by_name = {t.name: t for t in SUPPORT_TOOLS}

    user_info = state.get("user_info", {})
    conversation = [
        SystemMessage(content=RESOLVER_PROMPT.format(
            external_user_id=user_info.get("external_user_id", "unknown"),
            name=user_info.get("name", "unknown"),
            context=state.get("long_term_context") or "(none)")),
        HumanMessage(content=state["messages"][-1].content if state.get("messages") else ""),
    ]

    tools_used, needs_escalation = [], False
    response = llm_with_tools.invoke(conversation)

    rounds = 0
    while getattr(response, "tool_calls", None) and rounds < MAX_TOOL_ROUNDS:
        conversation.append(response)
        for call in response.tool_calls:
            tool = tools_by_name.get(call["name"])
            result = (tool.invoke(call["args"]) if tool
                      else {"success": False, "error": f"Unknown tool {call['name']}"})
            tools_used.append(call["name"])
            decision_logger.log(state["ticket_id"], "resolver_agent", "tool_usage",
                                {"tool": call["name"], "args": call["args"],
                                 "success": result.get("success", False),
                                 "error": result.get("error")})
            # Policy enforced in code, not model judgement: a blocked
            # account ALWAYS requires human handling, even if the model
            # only performed a lookup and never attempted an operation.
            if (call["name"] == "get_account_details" and result.get("success")
                    and result.get("account", {}).get("is_blocked")):
                needs_escalation = True
                decision_logger.log(state["ticket_id"], "resolver_agent", "routing",
                                    {"route": "escalation_agent",
                                     "reason": "account is blocked - policy requires human agent"})
            if result.get("requires_escalation") or (
                    call["name"] != "get_account_details" and not result.get("success")):
                needs_escalation = True
            conversation.append(ToolMessage(content=json.dumps(result, default=str),
                                            tool_call_id=call["id"]))
        response = llm_with_tools.invoke(conversation)
        rounds += 1

    wants_refund = "refund" in (state["messages"][-1].content.lower() if state.get("messages") else "")

    if needs_escalation or wants_refund:
        reason = ("refund requires human processing" if wants_refund
                  else "blocked account or failed operation - policy requires human agent")
        return {
            "next_agent": "escalation_agent",
            "tools_used": tools_used,
            "decisions": [f"resolver_agent: {reason} -> escalate"],
        }

    return {
        "messages": [AIMessage(content=response.content)],
        "resolution_status": "resolved",
        "next_agent": "memory_store",
        "tools_used": tools_used,
        "decisions": [f"resolver_agent: operation completed (tools: {tools_used or 'none'})"],
    }