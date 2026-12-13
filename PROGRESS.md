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
| Evaluation questions and scores | `feat/evals` | Evaluation engineer | Merged; not run on the real agent yet, labels need your review |
| Merge and test everything together | `migration/langgraph-aws` | Lead | Works on one machine; evaluation running |

## Before the migration (measured on `master`, 13 December 2026)

- Tests: 11 of 60 fail
- Retries: 3 rounds with 3 queries make 1 real search
- Saved papers are never searched
