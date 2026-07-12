"""Knowledge agent: RAG retrieval + confidence gate + grounded answer.

If retrieval confidence >= KNOWLEDGE_CONFIDENCE_THRESHOLD, drafts a
customer response grounded strictly in the retrieved articles.
Otherwise signals escalation (design doc decision point 2).
"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agentic.config import KNOWLEDGE_CONFIDENCE_THRESHOLD
from agentic.state import TicketState
from agentic.tools.knowledge_tools import search_knowledge_base
from agentic.tools.logger import decision_logger

GROUNDED_ANSWER_PROMPT = """You are the UDA-Hub support assistant answering a CultPass customer.

Answer the customer's question using ONLY the knowledge base articles below. Do not invent policies or features that are not in the articles. Follow any 'Suggested phrasing' the articles provide. Be warm, concise and specific. If the customer context mentions preferences or past issues, acknowledge them naturally.

Customer context (long-term memory):
{context}

Knowledge base articles:
{articles}

Customer question:
{question}
"""


def knowledge_agent(state: TicketState, config: RunnableConfig) -> dict:
    llm = config["configurable"]["llm"]
    question = state["messages"][-1].content if state.get("messages") else ""

    retrieval = search_knowledge_base(question, account_id=state["account_id"], top_k=3)
    confidence = retrieval.get("confidence", 0.0)
    articles = retrieval.get("results", [])

    decision_logger.log(state["ticket_id"], "knowledge_agent", "retrieval", {
        "confidence": confidence, "threshold": KNOWLEDGE_CONFIDENCE_THRESHOLD,
        "articles": [a["title"] for a in articles],
    })

    if not retrieval.get("success") or confidence < KNOWLEDGE_CONFIDENCE_THRESHOLD:
        return {
            "retrieved_articles": articles,
            "knowledge_confidence": confidence,
            "next_agent": "escalation_agent",
            "tools_used": ["search_knowledge_base"],
            "decisions": [f"knowledge_agent: confidence {confidence} < "
                          f"{KNOWLEDGE_CONFIDENCE_THRESHOLD} -> escalate"],
        }

    articles_text = "\n\n".join(
        f"[{a['title']}] (relevance {a['score']})\n{a['content']}" for a in articles)
    answer = llm.invoke(GROUNDED_ANSWER_PROMPT.format(
        context=state.get("long_term_context") or "(none)",
        articles=articles_text, question=question))

    return {
        "messages": [AIMessage(content=answer.content)],
        "retrieved_articles": articles,
        "knowledge_confidence": confidence,
        "resolution_status": "resolved",
        "next_agent": "memory_store",
        "tools_used": ["search_knowledge_base"],
        "decisions": [f"knowledge_agent: answered from KB (confidence {confidence})"],
    }
