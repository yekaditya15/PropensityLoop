from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+asyncpg://propensityloop:propensityloop_dev@localhost:5433/propensityloop"

    # Native provider SDKs — stub adapters only in the pilot round.
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Azure AI Foundry — primary provider path for the pilot. This Foundry
    # resource exposes models via provider-native passthrough endpoints
    # (Anthropic Messages API / OpenAI Responses API) rather than the unified
    # azure-ai-inference endpoint, confirmed against the live resource —
    # agent/llm_client.py uses the native anthropic/openai SDKs with these
    # base URLs, not azure-ai-inference.ChatCompletionsClient.
    azure_foundry_credential_mode: Literal["api_key", "default_azure_credential"] = "api_key"
    azure_foundry_api_key: str = ""
    azure_foundry_anthropic_base_url: str = ""
    azure_foundry_openai_base_url: str = ""
    azure_foundry_model_deployment_claude: str = ""
    azure_foundry_model_deployment_gpt: str = ""
    # Cheap/fast Foundry model, not part of the primary Claude+GPT pilot —
    # useful for quick debug-loop iteration (hosted, no local-inference
    # wall-clock cost, no Ollama stall/timeout tradeoffs).
    azure_foundry_model_deployment_gpt_nano: str = ""

    # Ollama — parallel open-model arm (scripts/run_ollama_pilot.py). Native
    # /api/chat + tools; not the Ollama "Launch" agent UI. Short names map to
    # local tags via ollama_models (comma-separated short=tag pairs).
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 16384
    # Post-7B dry-run: 7B panel solved 0 SWE-bench tasks. Prefer 14B coder +
    # agentic Devstral for the next local arm (pull tags before running).
    ollama_models: str = (
        "qwen_coder=qwen2.5-coder:14b,devstral=devstral"
    )

    # Trial execution.
    max_concurrent_trials: int = 6
    trial_timeout_seconds: int = 900

    # Per-task-family step caps. Only CODING_REPO is real for the pilot;
    # the rest are placeholders reserved for the full study (Phase 7+ of the spec).
    max_steps: dict[str, int] = {
        "coding_function": 15,
        # Raised from 30: dry-run trajectory analysis showed claude hitting
        # this cap in 24/24 trials and gpt in 23/24, with 65% of capped
        # trials never calling edit_file/write_file even once — paired with
        # the grep tool and duplicate-read-call flagging above, not meant
        # to substitute for those fixes.
        "coding_repo": 45,
        "data_analysis": 20,
        "research": 20,
        "admin": 15,
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()


def parse_ollama_models(raw: str | None = None) -> dict[str, str]:
    """Parse `short=tag,short=tag` into an ordered mapping for get_client()."""
    text = raw if raw is not None else get_settings().ollama_models
    mapping: dict[str, str] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"invalid OLLAMA_MODELS entry (want short=tag): {part!r}")
        short, tag = part.split("=", 1)
        short, tag = short.strip(), tag.strip()
        if not short or not tag:
            raise ValueError(f"invalid OLLAMA_MODELS entry: {part!r}")
        mapping[short] = tag
    if not mapping:
        raise ValueError("OLLAMA_MODELS is empty")
    return mapping
