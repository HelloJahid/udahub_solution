"""Knowledge retrieval over the UDA-Hub core Knowledge table (RAG).

How the RAG works (documented per instructions):
1. All knowledge articles for the ticket's account are loaded from the
   core database (Knowledge table).
2. Each article is scored against the query with lexical relevance
   scoring: token overlap between the query and the article's
   title (weight 3), tags (weight 2) and content (weight 1),
   normalised by query length - a deterministic, dependency-free
   approximation of semantic search (an embeddings vector store is the
   documented upgrade path).
3. The top-k articles are returned with their scores; the maximum
   score (capped at 1.0) is the retrieval CONFIDENCE used by the
   knowledge agent's escalation gate.
"""
import re
from typing import Any, Dict

from sqlalchemy import create_engine

from agentic.config import CORE_DB_URL, DEFAULT_ACCOUNT_ID
from agentic.tools.logger import decision_logger

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.models import udahub  # noqa: E402
from utils import get_session  # noqa: E402

_engine = None

STOPWORDS = {
    "the", "a", "an", "i", "my", "me", "to", "of", "in", "on", "for", "and",
    "or", "is", "are", "it", "how", "do", "can", "what", "with", "please",
    "you", "your", "want", "would", "like", "have", "has", "be", "this",
    "thanks", "thank", "hi", "hello", "hey", "one", "those", "these", "so",
    "if", "when", "does", "did", "was", "were", "at", "am", "should", "we",
}


def _stem(token: str) -> str:
    """Very light stemmer so morphological variants match
    (cancel/cancelling, reservation/reservations, change/changing)."""
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    if len(token) > 3 and token[-1] == token[-2]:
        token = token[:-1]
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def _get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(CORE_DB_URL, echo=False)
    return _engine


def _tokens(text: str):
    return [_stem(t) for t in re.findall(r"[a-z0-9']+", (text or "").lower())
            if t not in STOPWORDS]


def _score(query_tokens, article) -> float:
    if not query_tokens:
        return 0.0
    title = set(_tokens(article.title))
    tags = set(_tokens(article.tags or ""))
    content = set(_tokens(article.content))
    score = 0.0
    for tok in set(query_tokens):
        if tok in title:
            score += 3.0
        if tok in tags:
            score += 2.0
        if tok in content:
            score += 1.0
    # Normalise: a strong match is ~3 points per distinct query token
    # (e.g. title+tags, or title+content), capped at 1.0
    return round(min(score / (len(set(query_tokens)) * 3.0), 1.0), 3)


def search_knowledge_base(query: str, account_id: str = DEFAULT_ACCOUNT_ID, top_k: int = 3) -> Dict[str, Any]:
    """Retrieve the most relevant knowledge articles for a query.

    Returns {"success", "confidence", "results": [{article_id, title,
    content, tags, score}, ...]} sorted by relevance.
    """
    try:
        query = (query or "").strip()
        if not query:
            return {"success": False, "error": "Query must be non-empty.", "results": [], "confidence": 0.0}
        query_tokens = _tokens(query)
        with get_session(_get_engine()) as session:
            articles = session.query(udahub.Knowledge).filter_by(account_id=account_id).all()
            scored = sorted(
                ({"article_id": a.article_id, "title": a.title, "content": a.content,
                  "tags": a.tags, "score": _score(query_tokens, a)} for a in articles),
                key=lambda x: x["score"], reverse=True,
            )
        results = [s for s in scored[:top_k] if s["score"] > 0]
        confidence = results[0]["score"] if results else 0.0
        decision_logger.log("-", "tool:search_knowledge_base", "retrieval",
                            {"query": query, "confidence": confidence,
                             "top_titles": [r["title"] for r in results]})
        return {"success": True, "confidence": confidence, "results": results}
    except Exception as e:
        return {"success": False, "error": f"Knowledge search failed: {e}", "results": [], "confidence": 0.0}
