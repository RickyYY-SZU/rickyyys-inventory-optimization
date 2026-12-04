from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


def get_config_dir() -> Path:
    """Return the active analytics-agent config directory.

    Checks ANALYTICS_AGENT_CONFIG_DIR env var first; falls back to
    ~/.analytics-agent/. Callers may resolve sub-paths from this.
    """
    return Path(os.environ.get("ANALYTICS_AGENT_CONFIG_DIR", "~/.analytics-agent")).expanduser()


# Computed once at import time. ANALYTICS_AGENT_CONFIG_DIR must be set in the
# shell environment before import — not in .env — to affect these defaults.
_CONFIG_DIR = get_config_dir()

import yaml
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineConfig(BaseModel):
    type: str
    name: str = ""
    connection: dict[str, Any] = Field(default_factory=dict)

    @property
    def effective_name(self) -> str:
        return self.name or self.type


class AnalyticsAgentYamlConfig(BaseModel):
    engines: list[EngineConfig] = Field(default_factory=list)


# Default models per provider per tier.
# Adding a new provider means adding one entry here — nowhere else in config.py.
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "anthropic": {
        "main": "claude-sonnet-4-6",
        "chart": "claude-haiku-4-5-20251001",
        "quality": "claude-haiku-4-5-20251001",
        "delight": "claude-haiku-4-5-20251001",
    },
    "openai": {
        "main": "gpt-4o",
        "chart": "gpt-4o-mini",
        "quality": "gpt-4o-mini",
        "delight": "gpt-4o-mini",
    },
    "google": {
        "main": "gemini-2.0-flash",
        "chart": "gemini-1.5-flash",
        "quality": "gemini-1.5-flash",
        "delight": "gemini-1.5-flash",
    },
    "bedrock": {
        "main": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "chart": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "quality": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "delight": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    },
    "deepseek": {
        "main": "deepseek-chat",
        "chart": "deepseek-chat",
        "quality": "deepseek-chat",
        "delight": "deepseek-chat",
    },
    # OpenAI-compatible proxy (LiteLLM, vLLM, Ollama, etc.).
    # No curated model list — available models depend on the proxy configuration.
    "openai-compatible": {
        "main": "",
        "chart": "",
        "quality": "",
        "delight": "",
    },
}

# Env var name that holds the API key for each provider.
PROVIDER_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openai-compatible": "OPENAI_COMPATIBLE_API_KEY",
}

# Settings attribute name for each provider's API key.
PROVIDER_KEY_ATTR: dict[str, str] = {
    "anthropic": "anthropic_api_key",
    "openai": "openai_api_key",
    "google": "google_api_key",
    "deepseek": "deepseek_api_key",
    "openai-compatible": "openai_compatible_api_key",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM provider — must be a key in PROVIDER_DEFAULTS above
    llm_provider: str = "openai"
    openai_api_key: str = ""
    # OpenAI reasoning models (gpt-5*, o-series) reject function tools on
    # /v1/chat/completions unless reasoning_effort is "none". Setting this routes
    # them through the Responses API, which supports tools and reasoning together.
    # One of: minimal, low, medium, high. Leave empty for non-reasoning models.
    # Applied only to reasoning models (per _make_openai), so a single value is
    # safe across tiers: it's ignored for non-reasoning tiers like gpt-4o-mini.
    openai_reasoning_effort: str = ""
    anthropic_api_key: str = ""
    anthropic_base_url: str = ""
    google_api_key: str = ""
    # Bedrock — uses the standard AWS credential chain by default (env vars,
    # ~/.aws/credentials, IAM role). Set the explicit *_key_id/*_access_key
    # settings to override.
    aws_region: str = "us-west-2"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    # Anthropic + Bedrock prompt caching (system prompt + tool definitions).
    # Disable if you hit a Bedrock region/model where caching isn't supported.
    enable_prompt_cache: bool = True
    # OpenAI-compatible proxy (LiteLLM, vLLM, Ollama, etc.)
    openai_compatible_base_url: str = (
        Field(  # The alias here is to keep backwards compatibility with the old env var name
            default="",
            validation_alias=AliasChoices("OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPAT_BASE_URL"),
        )
    )
    openai_compatible_api_key: str = (
        Field(  # The alias here is to keep backwards compatibility with the old env var name
            default="",
            validation_alias=AliasChoices("OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPAT_API_KEY"),
        )
    )
    openai_compatible_model: str = ""
    openai_compatible_headers: str = ""  # JSON: {"Authorization": "Bearer token"}
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    # Model IDs — override any tier independently via env vars.
    # Unset tiers fall back to PROVIDER_DEFAULTS[llm_provider][tier].
    llm_model: str = ""  # LLM_MODEL         — main analysis agent
    chart_llm_model: str = ""  # CHART_LLM_MODEL   — Vega-Lite chart generation
    quality_llm_model: str = ""  # QUALITY_LLM_MODEL — context quality assessment
    delight_llm_model: str = ""  # DELIGHT_LLM_MODEL — titles, greetings

    def _default_model(self, tier: str) -> str:
        provider_defaults = PROVIDER_DEFAULTS.get(self.llm_provider, PROVIDER_DEFAULTS["openai"])
        return provider_defaults[tier]

    def _resolve_model(self, tier_override: str, tier: str) -> str:
        """Return the effective model for a tier.

        Resolution order:
          1. Per-tier override field (e.g. chart_llm_model)
          2. Provider default for the tier
          3. For openai-compatible only: llm_model → openai_compatible_model
        """
        value = tier_override or self._default_model(tier)
        if self.llm_provider == "openai-compatible" and not value:
            value = self.llm_model or self.openai_compatible_model
        return value

    def get_llm_model(self) -> str:
        return self._resolve_model(self.llm_model, "main")

    def get_chart_llm_model(self) -> str:
        return self._resolve_model(self.chart_llm_model, "chart")

    def get_quality_llm_model(self) -> str:
        return self._resolve_model(self.quality_llm_model, "quality")

    def get_delight_llm_model(self) -> str:
        return self._resolve_model(self.delight_llm_model, "delight")

    def get_api_key(self) -> str:
        """Return the configured API key for the active provider."""
        attr = PROVIDER_KEY_ATTR.get(self.llm_provider, "")
        return getattr(self, attr, "") if attr else ""

    # Database — defaults to the user config dir; override via DATABASE_URL env var
    database_url: str = f"sqlite+aiosqlite:///{_CONFIG_DIR}/data/agent.db"

    # Connection pool — applied only to non-SQLite engines (MySQL / PostgreSQL).
    # pool_pre_ping is critical for asyncpg: without it, a connection broken by
    # task cancellation stays in the pool and the next checkout hangs forever.
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_recycle: int = 1800
    db_pool_pre_ping: bool = True
    db_pool_timeout: int = 10
    # asyncpg only: per-statement timeout (seconds) applied via connect_args so
    # pool_pre_ping's SELECT 1 on a wedged connection fails fast instead of
    # blocking forever. 0 disables. Ignored for SQLite / MySQL.
    db_command_timeout: int = 30

    # Engine config — defaults to the user config dir; override via ENGINES_CONFIG env var
    engines_config: str = str(_CONFIG_DIR / "config.yaml")
    # Compact demand/inventory planning dataset used by ETS + OR-Tools tools.
    planning_data_dir: str = "data-planning"
    planning_sim_data_dir: str = "data-planning-sim"
    sql_row_limit: int = 500

    # App
    log_level: str = "INFO"
    sse_keepalive_interval: int = 15
    agent_recursion_limit: int = 50
    # Token budget for reconstructed chat history sent to the LLM.
    # Leaves ~80K headroom for system prompt, tool definitions, and response
    # within the 200K Claude context window. Override via MAX_HISTORY_TOKENS env var.
    max_history_tokens: int = 800_000

    # OAuth SSO (all integrations share one master encryption key)
    oauth_master_key: str = (
        ""  # Fernet key for encrypting OAuth secrets/tokens; auto-generated if blank
    )

    def _load_yaml(self) -> AnalyticsAgentYamlConfig:
        path = Path(self.engines_config)
        if not path.exists():
            return AnalyticsAgentYamlConfig()
        raw = path.read_text(encoding="utf-8")
        raw = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), raw)
        data = yaml.safe_load(raw) or {}
        return AnalyticsAgentYamlConfig.model_validate(data)

    def load_engines_config(self) -> list[EngineConfig]:
        return self._load_yaml().engines


settings = Settings()
