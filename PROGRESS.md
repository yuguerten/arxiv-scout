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

Likely causes, to fix next:

- Ranking favours new papers, and without citation counts nothing balances that.
- 22 of 24 runs stopped after one round, as soon as 5 papers were approved.
