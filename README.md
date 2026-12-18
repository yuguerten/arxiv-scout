# arxiv-scout

Ask a research question, get a short report that cites real arXiv papers. Every
citation is checked against the paper it points to.

Built with LangGraph, LangChain, MCP, Weaviate and Langfuse.

![System design of the research agent](docs/system_design_research_agents.png)

## How it works

1. **Scope (workflow).** The agent asks up to 2 questions if yours is unclear, takes a
   quick look at the literature, and shows you a research brief to approve.
2. **Research (agents).** A supervisor splits the brief into topics. Up to 3 researcher
   agents search arXiv and OpenAlex, follow citations, read full texts and keep papers.
   At most 3 rounds.
3. **Write (workflow).** The kept papers are ranked, the report is written, then
   checked: citation numbers, quotes (by code) and claims (by a second model). A
   sentence that fails is marked ⚠.

Searching is the part where each step depends on the last result, so only that part is
done by agents. The design follows LangChain's
[Open Deep Research](https://github.com/langchain-ai/open_deep_research).

## What code enforces

- A researcher can only keep a paper a tool returned. Invented IDs are refused.
- Papers outside the asked period are refused.
- The same tool call twice is answered "already done".
- Limits per researcher: 30 tool calls, 25 model calls, 7 minutes.
- Old tool results are cleared above 12K tokens. Code adds short notes instead: calls
  made, papers seen, papers kept.
- All model calls share a token bucket (200K tokens, 40 calls per minute), so they wait
  instead of failing with a 429.

## Run it

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and a key for an
OpenAI-compatible API that also serves embeddings.

```bash
uv sync
cp .env.example .env                              # set the API address, key and models
uv run python -m app.cli                          # terminal, shows every step
uv run uvicorn --factory app.api.main:create_app  # or the web page on :8000
```

The paper tools are also an MCP server that any client can use:

```bash
claude mcp add papers -- uv run --directory /path/to/repo python -m app.mcp_server
```

## Evaluation

48 questions from 7 fields, with 138 facts a good report contains and 14 rules the
agent must respect. Reports are graded by a separate judge model.
[docs/evaluation.md](docs/evaluation.md) has the details.

```bash
uv run pytest                          # no network
uv run python -m evals.run --quick     # 8 questions, about 1 hour
```

Results on the quick set (8 questions from 4 fields, 18 Dec 2026):

| Measure | Result |
|---|---|
| Runs completed | 8 of 8 |
| Must-have facts in the report | 81% |
| Known papers in the final list | 90% |
| Known papers found by the search | 100% |
| Rules respected | 100% |
| Reports with valid citations | 100% |
| Time per question (median) | 19 min |

## Layout

| Path | Content |
|---|---|
| `app/graph/` | The agent: steps, researcher, prompts, report checks |
| `app/research/`, `app/mcp_server.py` | Paper tools and the MCP server |
| `app/tools/` | arXiv and OpenAlex clients, ranking |
| `app/storage/`, `app/indexing/` | Weaviate library, PDF indexing |
| `app/api/`, `app/cli.py` | Web page and terminal client |
| `evals/` | Questions, judge, scores |
