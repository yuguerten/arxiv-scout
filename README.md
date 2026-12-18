# Literature research agent

Ask a research question and get a short report that cites real arXiv papers.

The agent first makes sure it understands your question. It asks about the context when
it needs to, takes a quick look at the literature with your own words, and shows you a
research brief. You approve the brief or correct it. Then research agents search arXiv
and OpenAlex, follow citations, read full texts and keep the papers that answer the
brief. A last step writes the report, and guardrails compare it with the papers it cites.

Built with LangGraph, LangChain, MCP, FastAPI, Weaviate and Langfuse. It runs on your
machine, with a web page or in the terminal.

## How it works

![System design of the research agent](docs/system_design_research_agents.png)

### Workflow or agent

The LangGraph guide [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
and Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
make the same distinction. A workflow runs LLM calls and tools along paths written in
code. An agent is an LLM that chooses its next tool call in a loop and decides when to
stop. A workflow is predictable and cheap. An agent is worth its cost when the next step
depends on what the last one found.

The first version was a workflow: clarify, plan, search, grade, write, for 2 or 3
rounds. It failed on a real question (see [PROGRESS.md](PROGRESS.md)). The planner wrote
searches from the model's memory, with the wrong words, and no step could follow a lead
such as "who cites this paper?". Searching the literature is the part where each step
depends on the last result, so that part is now done by agents. The parts before and
after it stay a workflow. The design follows LangChain's
[Open Deep Research](https://github.com/langchain-ai/open_deep_research).

### Three phases

```text
1. Scope, a workflow with you
   clarify <-> ask -> scout -> brief <-> confirm

2. Research, agents
   supervise <-> research      up to 3 rounds, up to 3 researchers at once

3. Write, a workflow
   write -> check quotes -> check claims -> report
```

**1. Scope.** The run pauses for you at most three times: up to two questions, then
the brief.

| Step | What it does |
|---|---|
| clarify, ask | Asks you one short question when the field, the kind of system or the kind of answer is unclear. At most 2 questions. The run waits for your answer |
| scout | A quick search with your own words: OpenAlex and the library. It shows the field's real terms and its central papers |
| brief | Writes the research brief: topic, setting, kind of answer, key terms, anchor papers, 1 to 4 subtopics, what is out of scope, and the period. An anchor paper must be one the scout found or one you named |
| confirm | Shows the brief. Reply OK, or say what to change. After one correction the new brief is used without asking again |

**2. Research.** A supervisor and researchers, all driven by the model.

- The **supervisor** reads the brief, the summaries of finished research and the papers
  kept so far. It has two tools: `ConductResearch` gives a topic and instructions to a
  researcher, and `ResearchComplete` stops the research. It runs at most 3 rounds. Code
  stops it earlier when a round keeps fewer than 2 new papers and at least 5 are kept.
- Each **researcher** is a LangChain agent (`create_agent`) with the paper tools and two
  tools of its own: `keep_paper` (ID, relevance, reason, evidence) and `finish` (a
  summary of what it found and what it could not find). Up to 3 researchers run at once.

**3. Write.** The kept papers are ranked by one thing: how well each answers your
question. A model scores them from 0 to 100, five at a time, from the abstract and the
researcher's evidence. Papers you name in your question come first, and code checks that
the name is really in your words. If the paper you named was not kept, the run says so.
Citation counts play no part, and neither the ranking model nor the writer sees them.
When you ask for recent work, the newest of two equal papers wins. Up to 10 papers go to
the writer, or up to 13 when the next ones have the same score as the 10th, with the
evidence and the full-text passages the researchers read. The report may cite only these
papers, by number. If nothing is cited, you get the paper list instead of a report. Then
the guardrails below check it. Kept papers are saved and indexed.

### Guardrails in code

The model decides what to search. Code decides what is allowed.

- A researcher can only keep a paper that a tool returned in its own research. An
  invented or misremembered ID is refused.
- When you give a period, a paper published outside it is refused. The date is the
  first arXiv version.
- The same tool call with the same arguments gets "already done" instead of a second
  request.
- Each researcher stops after 30 tool calls, 25 model calls or 7 minutes. Once its
  conversation passes about 12,000 tokens, old tool results are replaced by a short note
  (LangChain's `ContextEditingMiddleware`): only the last 3 stay, with its kept papers.
  Code then adds short notes at the end of the request: the calls already made, the
  papers kept, and the papers seen (ID, year, title), so the model does not lose track.
- All model calls share one budget per minute, a little under the API key's limits
  (`LLM_TOKENS_PER_MINUTE`, `LLM_REQUESTS_PER_MINUTE`). A call waits for the budget
  instead of being refused with a 429.
- A researcher that fails does not stop the others, and what it kept still counts.
- If the supervisor assigns nothing in the first round, code assigns the brief's
  subtopics. There is always one round of research.
- Paper text comes from strangers. It is sent to the model as escaped JSON marked as
  data, and the prompts say never to follow instructions found in it.
- The report is "complete" only with at least 5 kept papers, one of which answers the
  question directly. Otherwise it is "incomplete".

### Guardrails on the report

The writer is a LangChain agent without tools, and its guardrails are LangChain
middleware (`app/graph/guardrails.py`). They run one after the other:

| Guardrail | Kind | What it checks |
|---|---|---|
| Numbers | code | Every `[n]` is a paper of the list. The writer gets one repair, then code removes the number |
| Quotes | code | The words between quotation marks are in the cited paper. It also finds a quote credited to the wrong paper |
| Claims | second model | For each cited paper, a model reads the paper and judges every sentence that cites it: supported, contradicted or not found |

A sentence that fails the quote or claim check stays in the report, followed by ⚠. The
"Automatic checks" section at the end gives the reason. The report is not rewritten,
because a rewrite can damage citations that were right. If a check cannot run, the report
says so.

A paper that was read is checked against its full text, the others against their abstract.
The claim check is made by a model, so it can be wrong: read the paper before you rely on
a claim.

### Paper tools: the MCP server

The paper tools live in `app/research/paper_tools.py`. The MCP server `papers`
(`app/mcp_server.py`, built with FastMCP) serves them over stdio. The app starts the
server as a subprocess and keeps one session open while it runs
(`app/research/mcp_client.py`, with `langchain-mcp-adapters`).

| Tool | What it does |
|---|---|
| `search_arxiv` | Keyword search on arXiv titles and abstracts |
| `search_openalex` | Relevance-ranked search with citation counts; searches arXiv instead when the OpenAlex budget is spent |
| `lookup_titles` | Checks exact titles on arXiv |
| `citing_papers` | Papers that cite a paper, optionally about a topic |
| `references` | Papers that a paper cites |
| `search_library` | Hybrid search over the passages already stored in Weaviate |
| `read_paper` | Downloads a paper, stores its full text in Weaviate, then returns the passages that answer a question |

Any MCP client can use the same server. It reads the same `.env` as the app. It speaks
MCP on stdin and stdout, so a client starts it; you do not type in it. Its logs go to
`.data/logs/mcp.log`.

```bash
uv run python -m app.mcp_server     # what a client runs

# Claude Code
claude mcp add papers -- uv run --directory /path/to/this/repo python -m app.mcp_server
```

For a client with a JSON configuration, such as Claude Desktop:

```json
{
  "mcpServers": {
    "papers": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/this/repo", "python", "-m", "app.mcp_server"]
    }
  }
}
```

### Sources, library and traces

- **arXiv** gives keyword search, titles and PDFs. It needs no key. The server sends at
  most one request every 3.5 seconds, as arXiv asks. It remembers the papers it has seen,
  and lookups by ID that wait at the same time share one request.
- **OpenAlex** gives relevance-ranked search, citation counts, citing papers and
  references, with up to 5 requests at the same time. Only works with an arXiv version
  become candidates. `OPENALEX_API_KEY` is
  optional. Without a key you share a small daily budget with every other user without
  a key. A free key from [openalex.org/settings/api](https://openalex.org/settings/api)
  gives you a budget of your own.
- **Weaviate** is the library and the full-text store. `read_paper` cuts a paper into
  passages and stores them with their embeddings (bge-m3). Searches inside a paper and
  across the library are hybrid: words and meaning. Without Weaviate, the app and the
  MCP server each keep their own library in memory, lost when they stop.
- **Langfuse** traces each run through LangChain callbacks: every step of the graph,
  every model call, every researcher (named like `R1.2 topic`) and every tool call.
  Tracing is off when the keys are empty.

## Run it on your machine

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and an OpenAI API key,
or the key of any OpenAI-compatible API. It must also serve an embedding model, or you can
set a second API for embeddings.
The default models are DeepSeek, with gpt-oss as the backup, and bge-m3 for embeddings.

```bash
uv sync
cp .env.example .env        # then set LLM_BASE_URL, LLM_API_KEY and the models
uv run uvicorn --factory app.api.main:create_app
```

Open http://localhost:8000.

### Watch every step in the terminal

```bash
uv run python -m app.cli
```

Type a question at the `You ❯` prompt. Under it, the terminal draws the run like a
Langfuse trace: each step of the graph (clarify, scout, brief, supervise, research,
write), each model call (model, tokens, time) and each tool call, as
`● search_openalex "query" → 8 papers   1.2s`. Researchers run in parallel, so each
of their lines starts with the researcher's label, such as `[R1.2]`, in its own color;
`✓ keep <id> (direct)` marks a paper it kept and `■ finished` its end. After each step
comes what it decided: the papers of the first look, the research brief, the topics
given to the researchers, then per researcher why it stopped, its tool calls and the
papers it kept.

When the agent asks a question, answer at the prompt. When it shows the research
brief, reply `OK` to start or write what to change. The report follows, with the
totals and a link to the Langfuse session; it is also saved in `.data/reports/`.

`/details` shows the full prompt and answer of every model call, `/quit` leaves.
`uv run python -m app.cli "a question"` asks one question and exits. It needs
`LIBRARY_BACKEND=weaviate` and the Langfuse keys in `.env`. Logs go to
`.data/logs/cli.log`, and those of the MCP server `papers` to `.data/logs/mcp.log`.

By default everything stays in memory or in `.data/`. To keep the library between
restarts, start Weaviate and set `LIBRARY_BACKEND=weaviate` in `.env`:

```bash
docker compose up -d
```

## Where the data goes

| What | Where |
|---|---|
| State of each run | Memory, lost when the app stops |
| PDFs and paper details | `.data/papers/` |
| Reports and logs | `.data/reports/` and `.data/logs/` |
| Library and full texts | Weaviate (Docker or Weaviate Cloud), or memory |
| Traces | Langfuse, when its keys are set |

`.env` holds your keys and `.data/` the papers. Git ignores both. `.env` chooses the
library, the indexing of kept papers and the tracing, and `app/factory.py` connects
the parts.

To reach the web API from other machines, set `APP_ENV=production` and a secret
`API_AUTH_TOKEN`. Without the token the API refuses to start.

## Tests and evaluation

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run python -m evals.run --quick
```

Tests need no network. The evaluation calls the real LLM, arXiv and OpenAlex, and the
Codex command line to grade the reports (`--judge api` uses your LLM API instead). It has 48
questions from 7 fields, with 138 facts that good reports contain, and 14 rules that the
agent must respect. The agent never sees the questions.
[docs/evaluation.md](docs/evaluation.md) explains the questions and the scores.

### Results on the quick set

8 questions, each asked once (`--quick`). It is a quick check, not a final score: with
so few questions, a score can be off by about 25 points either way.

| | No limits | + token bucket, context editing | + notes |
|---|---|---|---|
| Date | 17 Dec 2026 | 18 Dec 2026 | 18 Dec 2026 |
| Must-have facts in the report | 81% | 57% | **81%** |
| Known papers in the final list | 80% | 82% | **90%** |
| Rules respected | 100% | 99% | **100%** |
| Researchers that crashed | 0 | 3 | **0** |
| Tokens sent to the model | 15.7M | 6.8M | **5.5M** |
| Time per question (median) | 20 min | 16 min | 19 min |

The middle run hit a bug: researchers stopped after 22 model calls because of LangGraph's
step limit. It is fixed in the last run, together with the notes.
Before the token bucket, a run of 6 questions had 13 model calls refused for rate
limits even after retries; since then, none.

## Where things are

| Path | Content |
|---|---|
| `app/graph/` | The agent: state, steps, researcher, prompts, report guardrails |
| `app/research/` | Paper tools and the MCP client |
| `app/mcp_server.py` | MCP server `papers` |
| `app/tools/` | arXiv and OpenAlex clients, ranking |
| `app/storage/`, `app/indexing/` | Saved papers, Weaviate library, PDF indexing |
| `app/api/`, `app/cli.py` | Web API and page, terminal client |
| `evals/` | Evaluation questions, rules, judge, scores and gate |
| `docs/` | Evaluation guide and system design figure |
| `tests/` | Unit tests, and integration tests for Weaviate |
