from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or `.env`.

    Defaults run everything on one machine without any cloud account.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # LLM: OpenAI or any OpenAI-compatible API. The address and the key have no default.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = "deepseek-v4-flash-0731"
    llm_fallback_model: str | None = "gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 8192
    llm_timeout_seconds: float = 120.0
    # The model thinks before it writes the report, and both share this limit. With
    # its default effort, thinking often took all of it and no report was written. Low
    # effort needs about 2000 tokens, so the limit only stops a model that repeats
    # itself. Empty: the model's default effort.
    report_reasoning_effort: str | None = "low"
    report_max_tokens: int = 8192
    report_timeout_seconds: float = 300.0
    # At temperature 0 the report once repeated one phrase until the token limit. The
    # other steps stay at `llm_temperature`, so their answers can be repeated.
    report_temperature: float = 0.7
    # Limits of the API key, shared by every model call of the process: a call waits
    # rather than be refused. A little under what the API allows. 0 turns them off.
    llm_tokens_per_minute: int = 200_000
    llm_requests_per_minute: int = 40

    # Embeddings. The address and the key fall back to those of the LLM when empty.
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "bge-m3"
    embedding_dimensions: int = 1024

    # Paper APIs
    semantic_scholar_api_key: SecretStr | None = None
    # OpenAlex: relevance search and citations. Works without a key on a small
    # shared daily budget; a free key (openalex.org/settings/api) gives $1 a day.
    openalex_api_key: SecretStr | None = None
    openalex_api_url: str = "https://api.openalex.org"
    arxiv_api_url: str = "https://export.arxiv.org/api/query"

    # Where things are stored
    library_backend: Literal["memory", "weaviate"] = "memory"
    indexer_backend: Literal["inline", "off"] = "inline"
    data_dir: str = ".data"

    # Weaviate: http://localhost:8080 for Docker, or a Weaviate Cloud URL + key.
    weaviate_url: str = "http://localhost:8080"
    weaviate_grpc_port: int = 50051
    weaviate_api_key: SecretStr | None = None
    weaviate_collection: str = "PaperPassage"

    # Tracing is off unless both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # API. With no token the API only accepts requests when APP_ENV=local.
    app_env: Literal["local", "production"] = "local"
    api_auth_token: SecretStr | None = None
    log_level: str = "INFO"

    # Research policy
    recent_days: int = 730
    enforce_recent_filter: bool = False
    max_papers: int = 5  # kept papers needed for a "complete" report
    report_papers: int = 10  # papers for the writer, plus up to 3 with an equal score
    max_clarifying_questions: int = 2
    max_brief_revisions: int = 1

    # Research agents
    max_supervisor_rounds: int = 3
    # A round that keeps fewer new papers than this is the last one, once `max_papers`
    # are kept. 0 turns the rule off.
    min_new_kept_papers: int = 2
    max_parallel_researchers: int = 3
    researcher_max_tool_calls: int = 30
    researcher_max_reads: int = 6  # read_paper is slow: full text into Weaviate
    researcher_max_model_calls: int = 25
    researcher_timeout_seconds: float = 420.0

    # Guardrail on the report: time for the second model to check one paper
    claim_check_timeout_seconds: float = 150.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
