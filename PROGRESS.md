# Migration progress

Moving the research agent from Google ADK to LangGraph on AWS.
The design is in `docs/system_design_3_aws_target.png` and `docs/system_design_4_background.png`.

`master` keeps the old ADK version. Work happens on `migration/langgraph-aws`.

| Part | Branch | Owner | Status |
|---|---|---|---|
| Shared settings and interfaces | `migration/langgraph-aws` | Lead | Done |
| Agent: clarify, plan, search, grade, write | `feat/langgraph-agent` | AI engineer | Merged; tested with DeepSeek and the real arXiv API |
| Library: S3, Weaviate, embeddings, indexer | `feat/retrieval` | Data engineer | Merged; tested with real Albert embeddings and local Weaviate, not with the cloud |
| API, state, tracing, Docker image | `feat/api` | Backend engineer | Merged; tested with the real agent, not with real AWS |
| AWS: Terraform, CI and deploy | `feat/aws-infra` | AWS architect | Merged; checked with Terraform tests, nothing created on AWS |
| Evaluation questions and scores | `feat/evals` | Evaluation engineer | Merged; first run done, labels need your review |
| Merge and test everything together | `migration/langgraph-aws` | Lead | Works on one machine; not run on AWS |

## Before the migration (measured on `master`, 13 December 2026)

- Tests: 11 of 60 fail
- Retries: 3 rounds with 3 queries make 1 real search
- Saved papers are never searched

## First evaluation of the new agent (13 December 2026)

24 questions, DeepSeek and the real arXiv API, empty library. Nobody has reviewed the
expected papers yet, and there is no score for the old agent to compare with.

- Finished: 24 of 24, median 61 seconds
- Questions with no real answer, correctly refused: 2 of 2
- Expected papers in the final list: 10 of 119
- Expected papers found by the search but not kept: 20 of 119
- Expected papers never found: 89 of 119
- 42 of the 110 papers kept are from 2026; most expected papers are from 2023 or before
- Citation counts missing in 20 of 24 runs (Semantic Scholar rate limit)

Causes: the ranking favoured new papers, and 22 of 24 runs stopped after one round.

## After three fixes (same day, same 24 questions)

The ranking no longer favours new papers unless the user asks for recent work, DeepSeek
names well-known papers that are then checked on arXiv, and there are at least two rounds.

| | Before | After |
|---|---|---|
| Expected papers in the final list | 10 of 119 | 58 of 119 |
| Expected papers found by the search | 30 of 119 | 86 of 119 |
| Questions with no expected paper in the final list | 15 of 22 | 1 of 22 |
| Median time | 61 s | 173 s |
| Tokens, in and out | 471,000 | 1,015,000 |

Read this with care: an AI wrote the expected papers and an LLM now names famous papers,
so they tend to agree. The fixes were also chosen after reading the first results on
these same questions. Reviewed labels and new questions are needed for a fair score.

Still open: 28 expected papers were found but not kept. `tool-use` found all five and
kept none.

## Dates and citation counts (same day, after the second evaluation)

- A period in the question ("the last year", "entre 2019 et 2021") now limits the arXiv
  search, and the code rejects any paper outside it. The date is the first arXiv version.
- Semantic Scholar often refuses calls without a key. The agent now tries up to 5 times,
  and asks again in the next round for the counts still missing.
- Checked with 3 real questions: all 15 papers kept were inside the period, when there
  was one, and had a citation count. The 24 questions have not been run again.

## Cloud services (same day)

Weaviate Cloud and Langfuse Cloud both work from a laptop. One real question took 147
seconds, saved 5 papers (218 passages) in Weaviate Cloud, and every step was traced.

## 2026-12-15 — Refactor to supervised research agents

Branch `refactor/deep-research-agent`.

### Why

A real user asked: "how important is the <SEG> embedding projection to a mask
decoder?". The question is about multimodal LLMs that segment images, as in LISA. The
old workflow failed it:

- The planner wrote searches from the model's memory, with the wrong words.
- It never found LISA (2308.00692) nor "Reasoning to Attend: Try to Understand How
  <SEG> Token Works" (2412.17741), the paper that studies this exact question.
- It kept one paper and wrote a report that sounded sure of itself.

A manual test showed the missing step: `citing_papers(LISA, "SEG token")` returns
Reasoning to Attend first. The old workflow could not follow a citation like that.

### What changed

The design now follows LangChain's Open Deep Research, in three phases.

- **Scope, a workflow with the user.** Clarify the context, scout OpenAlex and the
  library with the user's own words, write a research brief (terms, anchor papers,
  subtopics, period), and let the user approve or correct it once.
- **Research, agents.** A supervisor assigns topics with `ConductResearch` or stops
  with `ResearchComplete`: up to 3 rounds, up to 3 researchers at once. Each
  researcher is a LangChain agent that chooses its own tool calls.
- **Write, a workflow.** Rank the kept papers and write the report. Code checks the
  citations, as before.
- **Paper tools as an MCP server** (`python -m app.mcp_server`): arXiv and OpenAlex
  search, title lookup, citing papers, references, library search, and full-text
  reading into Weaviate.
- **OpenAlex** replaces Semantic Scholar for citation counts, and adds relevance
  search and citation links.
- **Guardrails in code.** A researcher can only keep a paper that a tool returned and
  that is inside the period. A repeated call is refused. Tool calls, model calls and
  time are limited for each researcher.
- **Evaluation.** The runner answers the brief confirmation with "OK", and records the
  kept papers, the research tasks and the researcher tool calls. A 25th question,
  `seg-token`, uses the user's own words; the user named its two known papers. Each
  question now has a `dev` or `holdout` split.

### Not measured yet

- The evaluation has not been run on the new agent. The scores above are for the old
  workflow and say nothing about this one.
- We do not know yet whether the new agent answers `seg-token` well.
- Every question is in the `dev` split. Holdout questions still have to be written.
- Time and tokens per question are unknown. A run can now take much longer, so the
  evaluation timeout is 40 minutes.
