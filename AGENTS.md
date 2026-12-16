# Repository Guidelines

## Project Structure & Module Organization

The agent is a LangGraph graph in three phases: scope (a workflow with the user), research (a supervisor and tool-calling researcher agents) and write (a workflow). Keep responsibilities separated:

- `app/graph/` — the agent: state, graph wiring (`build.py`), steps (`nodes.py`), researcher agent (`researcher.py`), prompts, citation checks and report guardrails (`guardrails.py`).
- `app/research/` — paper tools as plain async functions (`paper_tools.py`) and the MCP client that starts the server.
- `app/mcp_server.py` — MCP server `papers` (FastMCP, stdio) that serves the paper tools.
- `app/tools/` — clients for outside APIs (arXiv, OpenAlex) and ranking.
- `app/storage/`, `app/indexing/` — paper store (local or S3), Weaviate library, PDF indexing.
- `app/api/`, `app/cli.py` — web API and page, terminal client.
- `app/config.py`, `app/factory.py`, `app/ports.py` — settings, wiring, and the interfaces between them.
- `evals/` — evaluation questions, scores, report and gate.
- `infra/` — Terraform for AWS.
- `tests/` — `unit/` (no network) and `integration/`; shared fakes in `tests/fakes.py`.
- `docs/` — evaluation, deployment and system design figures.
- `.env.example` — documented configuration names without secrets.

Prefer small modules with explicit interfaces between the graph, the paper tools, storage and the API. Never name an evaluation question or paper in `app/`.

## Build, Test, and Development Commands

Use a project virtual environment and run commands from the repository root. Once the Python packaging setup is present, the expected workflow is:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
ruff check .
ruff format --check .
```

Run the local application with the project’s documented entry point (for example, `python -m src.main`). Use a local PostgreSQL instance for integration tests and keep external API credentials in environment variables.

## Coding Style & Naming Conventions

Follow PEP 8, four-space indentation, and type hints for public functions and agent/tool boundaries. Use `snake_case` for modules, functions, and variables; `PascalCase` for classes; and `UPPER_SNAKE_CASE` for constants. Ruff is the formatter and linter; format code before committing. Keep prompts and agent configuration close to the agent that owns them, and make tool inputs/outputs structured and serializable.

## Testing Guidelines

Use pytest. Name files `test_<module>.py` and tests `test_<behavior>`. Unit-test routing, filtering, ranking, critic decisions, and loop exit conditions without network access. Mark arXiv, LiteLLM, and PostgreSQL tests as integration tests and isolate them behind fixtures or mocks.

## Security & Configuration Tips

Never commit API keys, database credentials, papers, or generated vector data. Update `.env.example` when adding configuration. Validate tool responses and enforce citation/year filters before persisting or presenting results.

## Commit & Pull Request Guidelines

Use concise imperative commits, such as `Add critic ranking workflow`. Pull requests should explain the behavior changed, include tests and configuration changes, document any prompt or schema changes, and note external services required for verification.
