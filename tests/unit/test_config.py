import textwrap

from analytics_agent.config import (
    AnalyticsAgentYamlConfig,
    EngineConfig,
    Settings,
)


def test_engine_config_defaults():
    cfg = EngineConfig(type="snowflake")
    assert cfg.type == "snowflake"
    assert cfg.name == ""
    assert cfg.connection == {}
    assert cfg.effective_name == "snowflake"


def test_engine_config_effective_name_uses_name_when_set():
    cfg = EngineConfig(type="snowflake", name="prod")
    assert cfg.effective_name == "prod"


def test_yaml_config_empty():
    cfg = AnalyticsAgentYamlConfig.model_validate({})
    assert cfg.engines == []


def test_load_yaml_missing_file(tmp_path):
    settings = Settings(
        engines_config=str(tmp_path / "nonexistent.yaml"),
        database_url="sqlite+aiosqlite:///./test.db",
    )
    assert settings.load_engines_config() == []


def test_load_engines_config_substitutes_env_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "xy12345")
    monkeypatch.setenv("SNOWFLAKE_USER", "test_user")

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        textwrap.dedent("""\
        engines:
          - type: snowflake
            name: snowflake
            connection:
              account: "${SNOWFLAKE_ACCOUNT}"
              user: "${SNOWFLAKE_USER}"
        """)
    )

    settings = Settings(
        engines_config=str(config_file), database_url="sqlite+aiosqlite:///./test.db"
    )
    engines = settings.load_engines_config()

    assert len(engines) == 1
    assert engines[0].connection["account"] == "xy12345"
    assert engines[0].connection["user"] == "test_user"


# ---------------------------------------------------------------------------
# Connection pool settings (PR #72)
# ---------------------------------------------------------------------------


def _clear_pool_env(monkeypatch):
    for var in (
        "DB_POOL_SIZE",
        "DB_MAX_OVERFLOW",
        "DB_POOL_RECYCLE",
        "DB_POOL_PRE_PING",
        "DB_POOL_TIMEOUT",
        "DB_COMMAND_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)


def test_db_pool_settings_defaults(monkeypatch):
    _clear_pool_env(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.db_pool_size == 10
    assert settings.db_max_overflow == 20
    assert settings.db_pool_recycle == 1800
    assert settings.db_pool_pre_ping is True
    assert settings.db_pool_timeout == 10
    assert settings.db_command_timeout == 30


def test_db_pool_settings_env_override(monkeypatch):
    """Ints and the bool flag coerce correctly from env-var strings."""
    _clear_pool_env(monkeypatch)
    monkeypatch.setenv("DB_POOL_SIZE", "25")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "50")
    monkeypatch.setenv("DB_POOL_RECYCLE", "900")
    monkeypatch.setenv("DB_POOL_PRE_PING", "false")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "5")
    monkeypatch.setenv("DB_COMMAND_TIMEOUT", "15")
    settings = Settings(_env_file=None)
    assert settings.db_pool_size == 25
    assert settings.db_max_overflow == 50
    assert settings.db_pool_recycle == 900
    assert settings.db_pool_pre_ping is False
    assert settings.db_pool_timeout == 5
    assert settings.db_command_timeout == 15
