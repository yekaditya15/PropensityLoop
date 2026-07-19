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

    # Trial execution.
    max_concurrent_trials: int = 6
    trial_timeout_seconds: int = 900

    # Per-task-family step caps. Only CODING_REPO is real for the pilot;
    # the rest are placeholders reserved for the full study (Phase 7+ of the spec).
    max_steps: dict[str, int] = {
        "coding_function": 15,
        "coding_repo": 30,
        "data_analysis": 20,
        "research": 20,
        "admin": 15,
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
