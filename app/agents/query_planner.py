import json

from google.adk.agents import Agent
from google.genai import types

from app.agents.model import build_llm
from app.tools.intent import set_concise_search_query


def publish_query_status(*, callback_context):
    """Publish only the validated query selected in shared state."""

    intent = callback_context.state.get("research_intent", {})
    if not isinstance(intent, dict):
        intent = {}
    status = {
        "status": "query_ready",
        "search_queries": intent.get("search_queries", []),
    }
    callback_context.state["search_queries"] = status["search_queries"]
    return types.Content(
        role="model",
        parts=[types.Part(text=json.dumps(status, separators=(",", ":")))],
    )


query_planner_agent = Agent(
    name="query_planner_agent",
    include_contents="none",
    model=build_llm(),
    instruction="""You are the search-query planner.

Read the authoritative original question and clarification answers in session
state. The structured intent is only a noisy hint from an earlier stage; do not
copy it blindly. Prepare exactly one concise plain-text query for arXiv using the
meaning of the full context. Keep the query focused on the subject, method, data,
and evaluation target; omit conversational wording, goals, dates, species lists,
and implementation narration. Prefer 4-10 terms or short phrases.

Call set_concise_search_query exactly once with the query. Do not search, rank,
summarize, add citations, or explain your choice. The tool's stored query is
authoritative.

Original question: {original_question}
Clarification answers: {clarification_answers}
Structured intent: {research_intent}""",
    tools=[set_concise_search_query],
    after_agent_callback=publish_query_status,
    output_key="query_planner_status",
)
