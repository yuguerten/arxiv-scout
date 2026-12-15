# Literature research agent

Ask a research question and get a short report that cites real arXiv papers.

The agent asks you a question first when yours is too vague. Then it searches, checks
which papers are relevant, and searches again for what is missing. The papers it keeps
are saved and indexed, so later questions can use their full text.

Built with LangGraph, FastAPI and Weaviate. The AWS deployment is written in Terraform
and has not been run yet.

## How it works

![System design](docs/system_design_3_aws_target.png)

```text
clarify -> plan -> search -> grade -> write
              ^                |
              +---- gaps ------+   2 or 3 rounds
```

| Step | What it does |
|---|---|
| clarify | Asks at most a few questions, and waits for your answer |
| plan | Writes up to 3 new searches, and names well-known papers to look up |
| search | Calls the arXiv API and the library of saved papers. A named paper that arXiv does not have is dropped |
| grade | The LLM gives each paper a relevance score and a reason |
| write | Writes the report, then code checks that every citation number is a real paper |

The code checks citation numbers. It does not check that a paper supports the sentence
that cites it, so read the paper before you rely on a claim.

## Run it on your machine

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and a key for an LLM API that
follows the OpenAI format. The default is DeepSeek through the Albert API.

```bash
uv sync
cp .env.example .env        # then set LLM_API_KEY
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

## Local and AWS versions

The same code runs in both places. `.env` chooses each part, and `app/factory.py`
connects them.

| Need | On your machine | On AWS |
|---|---|---|
| State of each run | memory | DynamoDB |
| PDFs and paper details | `.data/` | S3 |
| Search by meaning | Weaviate in Docker, or memory | Weaviate Cloud |
| Indexing | background task | separate ECS task |

See [docs/deploy.md](docs/deploy.md) for the deployment steps and the cost.

## Tests and evaluation

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run python -m evals.run --limit 3 --allow-missing-baseline
```

Tests need no network. The evaluation calls the real LLM and arXiv.
[docs/evaluation.md](docs/evaluation.md) explains the questions and the scores.

## Where things are

| Folder | Content |
|---|---|
| `app/graph/` | The agent: steps, prompts, state |
| `app/tools/` | arXiv and Semantic Scholar APIs |
| `app/storage/`, `app/indexing/` | Saved papers, library, PDF indexing |
| `app/api/` | Web API and page |
| `evals/` | Evaluation |
| `infra/` | Terraform |
