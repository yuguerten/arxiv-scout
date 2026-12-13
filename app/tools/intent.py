from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, timedelta

from app.config import get_settings
from app.models import ResearchIntent
from app.tools.context import ToolContext


def _normalise_phrase(value: str) -> str:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{1,}", value.casefold())
    return " ".join(tokens)


def extract_concept_candidates(text: str, limit: int = 8) -> list[str]:
    """Split text into normalized phrases for compatibility and fallback use."""

    if limit <= 0:
        return []
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)

    concepts: list[str] = []
    for clause in re.split(r"[.,;:!?()\n]+", text):
        phrase = _normalise_phrase(clause)
        if phrase and phrase not in concepts:
            concepts.append(phrase)
        if len(concepts) == limit:
            break
    return concepts


def extract_keyword_candidates(
    intent: str | Mapping[str, object], limit: int = 20
) -> list[str]:
    """Extract lexical terms; semantic selection is delegated to the agent."""

    if limit <= 0:
        return []

    if isinstance(intent, Mapping):
        sources: list[str] = []
        for field in ("core_concepts", "refinement_concepts", "inclusion_criteria"):
            values = intent.get(field, [])
            if isinstance(values, str):
                values = [values]
            if isinstance(values, list | tuple):
                sources.extend(value for value in values if isinstance(value, str))
        if not sources:
            sources = [
                value
                for field in ("original_question", "clarified_question")
                if isinstance(value := intent.get(field), str)
            ]
    else:
        sources = [intent]

    keywords: list[str] = []
    seen: set[str] = set()
    for source in sources:
        for concept in extract_concept_candidates(source, limit=limit):
            for word in re.findall(r"[a-z0-9]+", concept.casefold()):
                if len(word) < 3 or word in seen:
                    continue
                seen.add(word)
                keywords.append(word)
                if len(keywords) == limit:
                    return keywords
    return keywords


def set_concise_search_query(
    query: str, tool_context: ToolContext | None = None
) -> dict[str, object]:
    """Store the query selected by the query-planner agent."""

    intent = tool_context.state.get("research_intent", {}) if tool_context else {}
    if not isinstance(intent, dict):
        intent = {}

    candidate = _normalise_phrase(query)
    if candidate:
        queries = [candidate]
        used_fallback = False
    else:
        queries = build_search_queries(
            intent.get("core_concepts", []), intent.get("refinement_concepts", [])
        )
        used_fallback = True

    if tool_context is not None:
        intent["search_queries"] = queries
        if candidate:
            # Ranking and scope checks consume the same agent-selected terms as
            # retrieval, instead of trusting pre-agent lexical guesses.
            intent["core_concepts"] = [candidate]
            intent["keywords"] = extract_keyword_candidates(candidate, limit=20)
        tool_context.state["research_intent"] = intent
        tool_context.state["search_queries"] = queries

    return {
        "search_queries": queries,
        "used_fallback": used_fallback,
    }


def build_search_queries(
    core_concepts: list[str],
    refinement_concepts: list[str] | None = None,
    limit: int = 3,
) -> list[str]:
    """Build phrase-aware queries from arbitrary structured research concepts."""

    core = list(
        dict.fromkeys(
            phrase for value in core_concepts if (phrase := _normalise_phrase(value))
        )
    )
    refinements = list(
        dict.fromkeys(
            phrase
            for value in (refinement_concepts or [])
            if (phrase := _normalise_phrase(value)) and phrase not in core
        )
    )
    if not core:
        return []

    base = core[:2]

    def format_query(concepts: list[str]) -> str:
        return " AND ".join(f'"{concept}"' for concept in concepts)

    queries = [format_query(base)]
    core_tokens = {token for concept in base for token in concept.split()}
    ordered_refinements = sorted(
        enumerate(refinements),
        key=lambda item: (
            -min(len(set(item[1].split()) - core_tokens), 2),
            item[0],
            -len(item[1].split()),
        ),
    )
    for _, refinement in ordered_refinements:
        query = format_query([*base, refinement])
        if query not in queries:
            queries.append(query)
        if len(queries) == limit:
            return queries

    for concept in core:
        query = format_query([concept])
        if query not in queries:
            queries.append(query)
        if len(queries) == limit:
            return queries

        tokens = concept.split()
        if len(tokens) >= 3:
            for relaxed in (tokens[:-1], tokens[1:]):
                query = format_query([" ".join(relaxed)])
                if query not in queries:
                    queries.append(query)
                if len(queries) == limit:
                    return queries
    return queries


def _merge_concepts(texts: list[str], excluded: list[str], limit: int = 8) -> list[str]:
    excluded_keys = {_normalise_phrase(value) for value in excluded}
    concepts: list[str] = []
    for text in texts:
        concept = _normalise_phrase(text)
        if concept and concept not in excluded_keys and concept not in concepts:
            concepts.append(concept)
            excluded_keys.add(concept)
        if len(concepts) == limit:
            return concepts
    return concepts


def update_intent(
    original_question: str,
    clarification_answers: list[str],
    target_paper_count: int = 5,
    tool_context: ToolContext | None = None,
) -> dict:
    """Build a serializable research intent from the current conversation."""

    if tool_context is not None:
        captured_question = tool_context.state.get("original_question")
        captured_answers = tool_context.state.get("clarification_answers")
        if isinstance(captured_question, str) and captured_question.strip():
            # Literal Context.user_content captured by the clarifier is more
            # trustworthy than arguments reconstructed by the dispatcher LLM.
            original_question = captured_question.strip()
            if isinstance(captured_answers, list) and all(
                isinstance(answer, str) for answer in captured_answers
            ):
                clarification_answers = [
                    answer.strip() for answer in captured_answers if answer.strip()
                ]

    # Query semantics are produced by query_planner_agent from the complete
    # literal context. Do not publish lexical guesses that downstream ranking
    # could mistake for authoritative intent.
    core_concepts: list[str] = []
    refinement_concepts: list[str] = []
    keywords: list[str] = []
    clarified_question = " ".join(clarification_answers).strip() or None
    settings = get_settings()
    end_date = date.today() if settings.enforce_recent_filter else None
    start_date = (
        end_date - timedelta(days=settings.recent_days)
        if end_date is not None
        else None
    )
    intent = ResearchIntent(
        original_question=original_question,
        clarified_question=clarified_question,
        core_concepts=core_concepts,
        refinement_concepts=refinement_concepts,
        keywords=keywords,
        search_queries=[],
        target_paper_count=target_paper_count,
        start_date=start_date,
        end_date=end_date,
    )
    result = intent.model_dump(mode="json")
    if tool_context is not None:
        previous_intent = tool_context.state.get("research_intent")
        is_new_request = not isinstance(previous_intent, dict) or (
            previous_intent.get("original_question") != original_question
        )
        if is_new_request:
            # A session may contain several independent research requests. Do
            # not let papers, approvals, caches, or loop flags leak between
            # them. The dispatcher intent is the boundary for a new run.
            # ADK's State intentionally supports mapping reads and updates,
            # but not deletion. Reset values to their neutral types so this
            # works for both ADK State and the dict used by unit tests.
            tool_context.state.update(
                {
                    "candidates": [],
                    "ranked_papers": [],
                    "approved_papers": [],
                    "critic_decisions": [],
                    "arxiv_search_calls": 0,
                    "arxiv_query_cache": {},
                    "arxiv_search_exhausted": False,
                    "active_search_query": None,
                    "research_status": None,
                    "critic_status": None,
                    "researcher_status": None,
                    "synthesizer_status": None,
                    "loop_complete": False,
                    "report": None,
                }
            )
        tool_context.state["research_intent"] = result
        tool_context.state["search_queries"] = result["search_queries"]
    return result
