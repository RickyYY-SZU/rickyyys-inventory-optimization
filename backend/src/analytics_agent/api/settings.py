from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import pathlib
import urllib.parse
from typing import Any, Literal

import orjson
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from analytics_agent.db.base import get_session
from analytics_agent.db.repository import SettingsRepo

router = APIRouter(prefix="/api/settings", tags=["settings"])


def _validate_mcp_url(url: str) -> None:
    """Raise HTTPException 400 if url targets a link-local (SSRF-risk) address."""
    if not url:
        return
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=400,
            detail=f"MCP 地址必须使用 http 或 https，当前协议为：{parsed.scheme!r}",
        )
    host = parsed.hostname or ""
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_link_local:
            raise HTTPException(
                status_code=400,
                detail=f"MCP 地址不能指向链路本地地址（当前为 {host}）",
            )
    except HTTPException:
        raise
    except Exception:
        pass  # not a bare IP (ValueError from DNS hostname) — allow


# Settings keys stored in DB
_KEY_PROMPT = "system_prompt"
_KEY_DISPLAY = "display"
_KEY_DISABLED_TOOLS = "disabled_tools"
_KEY_DISABLED_CONNECTIONS = "disabled_connections"
_KEY_DYNAMIC_CONNECTIONS = "dynamic_connections"


# --- Models ---


class ConnectionField(BaseModel):
    key: str
    label: str
    value: str
    sensitive: bool = False
    placeholder: str = ""
    # When non-empty, the frontend routes this field's value to
    # ``body.secrets[secret_key]`` instead of ``body.config[key]`` on save.
    # ``secret_key`` must appear in the engine's ``QueryEngine.secret_env_vars``.
    secret_key: str = ""


class ToolToggle(BaseModel):
    name: str
    label: str
    enabled: bool = True
    description: str = ""  # shown as hover tooltip in the UI


class OAuthStatus(BaseModel):
    available: bool = False  # OAuth app (client_id/secret) is configured
    connected: bool = False  # User has a valid token
    username: str = ""
    expires_at: str = ""
    expired: bool = False


class ConnectionStatus(BaseModel):
    name: str
    type: str
    label: str
    status: str  # "connected" | "error" | "unconfigured"
    error: str = ""
    fields: list[ConnectionField]
    tools: list[ToolToggle] = []
    oauth: OAuthStatus = OAuthStatus()
    source: str = "yaml"  # "yaml" | "ui"
    disabled: bool = False  # master toggle — connection fully off
    # Active auth method for connections that don't use the OAuth/SSO flow.
    # Lets the frontend pre-select the correct tab in the auth section.
    auth_method: str | None = None  # "privatekey" | "password" | "pat" | None


class McpConfigRequest(BaseModel):
    transport: Literal["http", "streamable_http", "sse", "stdio"] = "http"
    command: str = ""
    args: list[str] = []
    env: dict[str, str] = {}
    url: str = ""
    headers: dict[str, str] = {}


class CreateConnectionRequest(BaseModel):
    name: str
    type: str
    label: str = ""
    config: dict[str, str] = {}
    secrets: dict[str, str] | None = None
    category: str = "engine"
    mcp_config: McpConfigRequest | None = None


class UpdateConnectionRequest(BaseModel):
    """Update payload for a connection.

    ``config`` values are merged into ``integrations.config`` (or the context
    platform's config JSON). ``secrets`` keys are translated through the
    engine's own ``QueryEngine.secret_env_vars`` allow-list and written to
    ``.env`` + ``os.environ``.
    """

    config: dict[str, str] = {}
    secrets: dict[str, str] = {}


class UpdateToolsRequest(BaseModel):
    disabled_tools: list[str]
    disabled_connections: list[str] = []


class ConnectionCheckResult(BaseModel):
    name: str
    label: str
    success: bool
    message: str = ""


class ConnectionTestResponse(BaseModel):
    success: bool
    checks: list[ConnectionCheckResult] = []
    error: str = ""
    message: str = ""


class PromptContent(BaseModel):
    content: str
    is_custom: bool = False


class UpdatePromptRequest(BaseModel):
    content: str


class DisplaySettings(BaseModel):
    app_name: str = "数据分析智能体"
    logo_url: str = ""


class UpdateDisplayRequest(BaseModel):
    app_name: str = ""
    logo_url: str = ""


# --- Known tools per connection type ---

_KNOWN_TOOLS: dict[str, list[dict]] = {
    "bigquery": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "snowflake": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "hive": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "mysql": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "postgresql": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "sqlite": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "duckdb": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "sqlalchemy": [
        {"name": "list_tables", "label": "列出数据表"},
        {"name": "get_schema", "label": "查看表结构"},
        {"name": "preview_table", "label": "预览数据"},
        {"name": "execute_sql", "label": "执行 SQL"},
    ],
    "chart": [
        {"name": "create_chart", "label": "生成图表"},
    ],
    "planning": [
        {"name": "forecast_demand", "label": "需求预测（ETS）"},
        {"name": "optimize_inventory", "label": "模拟补货优化（OR-Tools）"},
        {"name": "analyze_inventory_health", "label": "真实库存健康分析"},
        {"name": "sku_demand_forecast", "label": "M5 SKU forecast (final unified route)"},
        {
            "name": "sku_inventory_plan",
            "label": "SKU replenishment (deterministic CP-SAT simulation)",
        },
        {"name": "global_sku_catalog", "label": "Global SKU model catalog"},
    ],
}


def _build_tool_toggles(
    connection_type: str,
    disabled: set[str],
) -> list[ToolToggle]:
    result = []
    for t in _KNOWN_TOOLS.get(connection_type, []):
        name = t["name"]
        is_enabled = name not in disabled
        result.append(ToolToggle(name=name, label=t["label"], enabled=is_enabled))
    return result


def _compute_engine_status(engine_type: str, conn_cfg: dict, sso_connected: bool = False) -> str:
    """Return 'connected' or 'unconfigured' for an engine connection."""
    from analytics_agent.engines.factory import _CONNECTOR_MAP

    spec = _CONNECTOR_MAP.get(engine_type)
    if spec is not None:
        return (
            "connected"
            if spec.is_configured(conn_cfg, sso_connected=sso_connected)
            else "unconfigured"
        )

    if engine_type in ("mysql", "sqlalchemy", "postgresql", "sqlite", "duckdb"):
        host = conn_cfg.get("host", "")
        database = conn_cfg.get("database", conn_cfg.get("db", ""))
        has_url = bool(conn_cfg.get("url"))
        # File-based engines need only `database`; server engines need host too.
        file_based = engine_type in ("sqlite", "duckdb")
        if has_url or (file_based and bool(database)) or (host and database):
            return "connected"

    return "unconfigured"


# --- Connection helpers ---


def _mask(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "•" * len(value)
    return value[:4] + "•" * (len(value) - 8) + value[-4:]


def _get_engine_connections(disabled: set[str]) -> list[ConnectionStatus]:
    from analytics_agent.config import settings

    conns = []
    for cfg in settings.load_engines_config():
        engine_type = cfg.type
        name = cfg.effective_name
        connection = cfg.connection

        if engine_type == "bigquery":
            from analytics_agent.engines.factory import _CONNECTOR_MAP as _CM

            project = connection.get("project", "")
            dataset = connection.get("dataset", "")
            has_creds = any(
                connection.get(k) or os.environ.get(_CM["bigquery"].env_map.get(k, ""), "")
                for k in _CM["bigquery"].credential_keys
            )
            configured = _CM["bigquery"].is_configured(connection)
            conns.append(
                ConnectionStatus(
                    name=name,
                    type="bigquery",
                    label=f"BigQuery ({name})",
                    status="connected" if configured else "unconfigured",
                    fields=[
                        ConnectionField(
                            key="project",
                            label="GCP 项目 ID",
                            value=project,
                            placeholder="my-gcp-project",
                        ),
                        ConnectionField(
                            key="dataset",
                            label="默认数据集",
                            value=dataset,
                            placeholder="my_dataset",
                        ),
                        ConnectionField(
                            key="credentials_json",
                            label="服务账号 JSON",
                            value="(configured)" if has_creds else "",
                            sensitive=True,
                            secret_key="credentials_json",
                            placeholder='{"type":"service_account",...}',
                        ),
                    ],
                    tools=_build_tool_toggles("bigquery", disabled),
                )
            )
        elif engine_type == "snowflake":
            from analytics_agent.engines.factory import _CONNECTOR_MAP as _CM

            account = connection.get("account", "")
            user = connection.get("user", "")
            warehouse = connection.get("warehouse", "")
            database = connection.get("database", "")
            schema = connection.get("schema", "")
            password = os.environ.get("SNOWFLAKE_PASSWORD", "") or connection.get("password", "")
            configured = _CM["snowflake"].is_configured(connection)
            conns.append(
                ConnectionStatus(
                    name=name,
                    type="snowflake",
                    label=f"Snowflake ({name})",
                    status="connected" if configured else "unconfigured",
                    fields=[
                        ConnectionField(
                            key="account",
                            label="账户",
                            value=account,
                            placeholder="xy12345.us-east-1",
                        ),
                        ConnectionField(
                            key="user", label="用户名", value=user, placeholder="svc_user"
                        ),
                        ConnectionField(
                            key="warehouse",
                            label="计算仓库",
                            value=warehouse,
                            placeholder="COMPUTE_WH",
                        ),
                        ConnectionField(
                            key="database",
                            label="数据库",
                            value=database,
                            placeholder="PROD",
                        ),
                        ConnectionField(
                            key="schema",
                            label="Schema",
                            value=schema,
                            placeholder="PUBLIC",
                        ),
                        ConnectionField(
                            key="password",
                            label="密码",
                            value=_mask(password),
                            sensitive=True,
                            secret_key="password",
                            placeholder="••••••••",
                        ),
                    ],
                    tools=_build_tool_toggles("snowflake", disabled),
                )
            )

    conns.append(
        ConnectionStatus(
            name="chart",
            type="chart",
            label="图表生成",
            status="connected",
            fields=[],
            tools=_build_tool_toggles("chart", disabled),
        )
    )
    conns.append(
        ConnectionStatus(
            name="planning",
            type="planning",
            label="需求预测与库存优化",
            status="connected",
            fields=[],
            tools=_build_tool_toggles("planning", disabled),
        )
    )
    return conns


async def _get_disabled_tools(repo: SettingsRepo) -> set[str]:
    raw = await repo.get(_KEY_DISABLED_TOOLS)
    if raw:
        try:
            return set(orjson.loads(raw))
        except Exception:
            pass
    return set()


async def _get_disabled_connections(repo: SettingsRepo) -> set[str]:
    raw = await repo.get(_KEY_DISABLED_CONNECTIONS)
    if raw:
        try:
            return set(orjson.loads(raw))
        except Exception:
            pass
    return set()


@router.get("/connections", response_model=list[ConnectionStatus])
async def list_connections(session: AsyncSession = Depends(get_session)):
    from analytics_agent.db.repository import CredentialRepo, IntegrationRepo

    settings_repo = SettingsRepo(session)
    integration_repo = IntegrationRepo(session)
    cred_repo = CredentialRepo(session)
    disabled = await _get_disabled_tools(settings_repo)
    disabled_connections = await _get_disabled_connections(settings_repo)

    connections: list[ConnectionStatus] = []
    # Engine connections from integrations table
    integrations = await integration_repo.list_all()
    for intg in integrations:
        cred = await cred_repo.get(intg.name)

        # Determine connection status from env vars (same logic as before)
        conn_cfg = {}
        with contextlib.suppress(Exception):
            conn_cfg = orjson.loads(intg.config)

        is_sso_connected = cred is not None and cred.auth_type == "sso_externalbrowser"

        if intg.type == "snowflake":
            account = conn_cfg.get("account", "")
            user = conn_cfg.get("user", "")
            status_str = _compute_engine_status(intg.type, conn_cfg, sso_connected=is_sso_connected)
            # Detect active auth method so the frontend can pre-select the right tab.
            if is_sso_connected:
                active_auth_method = "sso"
            elif conn_cfg.get("private_key") or os.environ.get("SNOWFLAKE_PRIVATE_KEY", ""):
                active_auth_method = "privatekey"
            elif conn_cfg.get("pat_token") or os.environ.get("SNOWFLAKE_PAT_TOKEN", ""):
                active_auth_method = "pat"
            elif conn_cfg.get("password") or os.environ.get("SNOWFLAKE_PASSWORD", ""):
                active_auth_method = "password"
            else:
                active_auth_method = None
            fields = [
                ConnectionField(
                    key="account",
                    label="Snowflake 地址 / 账户 ID",
                    value=account,
                    placeholder="https://app.snowflake.com/org/account  or  acct-12345",
                ),
                ConnectionField(key="user", label="服务用户名", value=user, placeholder="svc_user"),
                ConnectionField(
                    key="warehouse",
                    label="计算仓库",
                    value=conn_cfg.get("warehouse", ""),
                    placeholder="COMPUTE_WH",
                ),
                ConnectionField(
                    key="database",
                    label="数据库",
                    value=conn_cfg.get("database", ""),
                    placeholder="PROD",
                ),
                ConnectionField(
                    key="schema",
                    label="Schema",
                    value=conn_cfg.get("schema", ""),
                    placeholder="PUBLIC",
                ),
            ]
            if intg.source == "yaml":
                password = os.environ.get("SNOWFLAKE_PASSWORD", "") or conn_cfg.get("password", "")
                # Password field only for yaml connections (managed via env)
                fields.append(
                    ConnectionField(
                        key="password",
                        label="密码",
                        value=_mask(password),
                        sensitive=True,
                        secret_key="password",  # → body.secrets.password → SNOWFLAKE_PASSWORD
                        placeholder="••••••••",
                    )
                )
        elif intg.type == "bigquery":
            from analytics_agent.engines.factory import _CONNECTOR_MAP as _CM

            project = conn_cfg.get("project", "")
            dataset = conn_cfg.get("dataset", "")
            has_creds = any(
                conn_cfg.get(k) or os.environ.get(_CM["bigquery"].env_map.get(k, ""), "")
                for k in _CM["bigquery"].credential_keys
            )
            status_str = _compute_engine_status(intg.type, conn_cfg)
            fields = [
                ConnectionField(
                    key="project",
                    label="GCP 项目 ID",
                    value=project,
                    placeholder="my-gcp-project",
                ),
                ConnectionField(
                    key="dataset",
                    label="默认数据集",
                    value=dataset,
                    placeholder="my_dataset",
                ),
                ConnectionField(
                    key="credentials_json",
                    label="服务账号 JSON",
                    value="(configured)" if has_creds else "",
                    sensitive=True,
                    secret_key="credentials_json",
                    placeholder='{"type":"service_account",...}',
                ),
            ]
        elif intg.type in ("mysql", "sqlalchemy", "postgresql", "sqlite", "duckdb"):
            host = conn_cfg.get("host", "")
            database = conn_cfg.get("database", conn_cfg.get("db", ""))
            port = str(conn_cfg.get("port", ""))
            user = conn_cfg.get("user", conn_cfg.get("username", ""))
            has_url = bool(conn_cfg.get("url"))
            status_str = _compute_engine_status(intg.type, conn_cfg)
            if has_url:
                fields = [
                    ConnectionField(
                        key="url",
                        label="连接 URL",
                        value="(configured)",
                        sensitive=True,
                        placeholder="dialect://user:pass@host/db",
                    )
                ]
            else:
                fields = [
                    f
                    for f in [
                        ConnectionField(
                            key="host", label="主机", value=host, placeholder="localhost"
                        )
                        if host
                        else None,
                        ConnectionField(key="port", label="端口", value=port, placeholder="3306")
                        if port
                        else None,
                        ConnectionField(
                            key="database", label="数据库", value=database, placeholder="mydb"
                        )
                        if database
                        else None,
                        ConnectionField(
                            key="user", label="用户名", value=user, placeholder="username"
                        )
                        if user
                        else None,
                    ]
                    if f is not None
                ]
        else:
            from analytics_agent.engines.factory import _CONNECTOR_MAP as _CM

            spec = _CM.get(intg.type)
            status_str = _compute_engine_status(intg.type, conn_cfg)
            if spec is not None and spec.display_fields:
                fields = []
                for df in spec.display_fields:
                    raw = conn_cfg.get(df.key, "") or os.environ.get(
                        spec.env_map.get(df.key, ""), ""
                    )
                    value = ("(configured)" if raw else "") if df.sensitive else str(raw)
                    fields.append(
                        ConnectionField(
                            key=df.key,
                            label=df.label,
                            value=value,
                            sensitive=df.sensitive,
                            secret_key=df.secret_key,
                            placeholder=df.placeholder,
                        )
                    )
            else:
                fields = []

        oauth_status = (
            OAuthStatus(
                available=True,  # SSO always available for engine connections
                connected=is_sso_connected,
                username=cred.username or "" if cred else "",
                expires_at="",
                expired=False,
            )
            if intg.type == "snowflake"
            else OAuthStatus()
        )

        connections.append(
            ConnectionStatus(
                name=intg.name,
                type=intg.type,
                label=intg.label,
                status=status_str,
                fields=fields,
                tools=_build_tool_toggles(intg.type, disabled),
                oauth=oauth_status,
                source=intg.source,
                disabled=intg.name in disabled_connections,
                auth_method=active_auth_method if intg.type == "snowflake" else None,
            )
        )

    # Chart tool (virtual)
    connections.append(
        ConnectionStatus(
            name="chart",
            type="chart",
            label="图表生成",
            status="connected",
            fields=[],
            tools=_build_tool_toggles("chart", disabled),
            disabled="chart" in disabled_connections,
        )
    )
    from analytics_agent.planning.data import dataset_available

    connections.append(
        ConnectionStatus(
            name="planning",
            type="planning",
            label="需求预测与库存优化",
            status="connected" if dataset_available() else "unconfigured",
            fields=[],
            tools=_build_tool_toggles("planning", disabled),
            disabled="planning" in disabled_connections,
        )
    )

    return connections


@router.post("/connections", status_code=201)
async def create_connection(
    body: CreateConnectionRequest,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    import uuid

    from analytics_agent.db.repository import IntegrationRepo
    from analytics_agent.engines.factory import register_engine

    # Validate name
    name = body.name.strip().lower().replace(" ", "-")
    if not name or not name.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="名称只能包含字母、数字、连字符或下划线")

    if body.category != "engine":
        raise HTTPException(status_code=400, detail="仅支持添加数据源连接")
    from analytics_agent.engines.factory import _engine_cls

    engine_type = "mcp" if body.mcp_config else body.type
    if _engine_cls(engine_type) is None:
        raise HTTPException(status_code=400, detail="不支持该数据源类型")
    label = body.label or f"{body.type.capitalize()} ({name})"
    conn_cfg: dict[str, Any] = dict(body.config)
    if body.mcp_config:
        mcp_cfg = body.mcp_config.model_dump()
        if mcp_cfg.get("transport") in ("http", "sse", "streamable_http"):
            _validate_mcp_url(mcp_cfg.get("url") or "")
        conn_cfg["_mcp"] = mcp_cfg
    # SQL engine connections go to integrations table
    repo = IntegrationRepo(session)
    existing = await repo.get(name)
    if existing:
        raise HTTPException(status_code=409, detail=f"连接“{name}”已存在")

    # Normalize Snowflake account URL → account identifier before saving
    if body.type == "snowflake" and conn_cfg.get("account"):
        import re as _re

        raw = conn_cfg["account"].strip()
        # app.snowflake.com/<org>/<account>
        m = _re.search(r"app\.snowflake\.com/([^/]+)/([^/#?]+)", raw, _re.IGNORECASE)
        if m:
            conn_cfg["account"] = f"{m.group(1)}-{m.group(2)}".lower()
        else:
            m = _re.match(r"https?://([^.]+)\.snowflakecomputing\.com", raw, _re.IGNORECASE)
            if m:
                conn_cfg["account"] = m.group(1)
            else:
                # Strip protocol/trailing path, keep the first segment
                cleaned = _re.sub(r"^https?://", "", raw, flags=_re.IGNORECASE)
                conn_cfg["account"] = cleaned.split(".")[0].split("/")[0]

    integration_id = str(uuid.uuid4())
    await repo.upsert(
        id=integration_id,
        name=name,
        type=engine_type,
        label=label,
        config=orjson.dumps(conn_cfg).decode(),
        source="ui",
    )

    # If the caller supplied secrets, translate and persist them to .env now.
    if body.secrets:
        secret_env_vars = _resolve_secrets(body.type, body.secrets)
        if secret_env_vars:
            env_path = _find_env_file()
            _upsert_env_vars(env_path, secret_env_vars)
            for k, v in secret_env_vars.items():
                os.environ[k] = v

    register_engine(name, engine_type, conn_cfg)
    return {"success": True, "name": name, "message": f"连接“{name}”已创建。"}


@router.patch("/connections/{name}/tools")
async def update_connection_tools(
    name: str, body: dict, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    """Save the per-connection disabled tool list into the platform's config JSON.

    This keeps disabled_tools state inside the platform object (OO) rather than
    in a global map. The platform reads it from DB at construction time.
    """
    disabled: list[str] = body.get("disabled_tools", [])

    # Engines (future): store in integration config
    from analytics_agent.db.repository import IntegrationRepo

    repo = IntegrationRepo(session)
    intg = await repo.get(name)
    if intg:
        cfg = {}
        with contextlib.suppress(Exception):
            cfg = orjson.loads(intg.config)
        cfg["_disabled_tools"] = disabled
        intg.config = orjson.dumps(cfg).decode()
        await session.commit()
        return {"success": True, "message": f"连接“{name}”的工具设置已保存。"}

    raise HTTPException(status_code=404, detail=f"找不到连接“{name}”")


@router.patch("/connections/{name}/label")
async def rename_connection(
    name: str, body: dict, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    from analytics_agent.db.repository import IntegrationRepo

    repo = IntegrationRepo(session)
    intg = await repo.get(name)
    if not intg:
        raise HTTPException(status_code=404, detail=f"找不到连接“{name}”")
    new_label = body.get("label", "").strip()
    if not new_label:
        raise HTTPException(status_code=400, detail="显示名称不能为空")
    intg.label = new_label
    from analytics_agent.db.models import utcnow

    intg.updated_at = utcnow()
    await session.commit()
    return {"success": True, "label": new_label}


@router.delete("/connections/{name}")
async def delete_connection(
    name: str, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    from analytics_agent.db.repository import IntegrationRepo
    from analytics_agent.engines.factory import unregister_engine

    # Fall through to engine integrations
    repo = IntegrationRepo(session)
    intg = await repo.get(name)
    if not intg:
        raise HTTPException(status_code=404, detail=f"找不到连接“{name}”")
    if intg.source == "yaml":
        raise HTTPException(
            status_code=400,
            detail="不能从界面删除 config.yaml 中定义的连接，请改为从 config.yaml 中移除。",
        )

    await repo.delete(name)
    unregister_engine(name)
    return {"success": True, "message": f"连接“{name}”已删除。"}


@router.post("/connections/{name}/test", response_model=ConnectionTestResponse)
async def test_connection(
    name: str, session: AsyncSession = Depends(get_session)
) -> ConnectionTestResponse:
    try:
        from analytics_agent.engines.factory import get_engine
        from analytics_agent.engines.mcp.engine import MCPQueryEngine

        engine = get_engine(name)

        # MCP engines require async tool discovery and invocation.
        if isinstance(engine, MCPQueryEngine):
            tools = await engine.get_tools_async()
        else:
            tools = engine.get_tools()

        list_tables = next((t for t in tools if t.name == "list_tables"), None)
        if list_tables:
            result = await list_tables.ainvoke({"schema": ""})
            # MCP tools wrap result in [{type:text, text:"..."}] content blocks.
            if isinstance(result, list) and result and isinstance(result[0], dict):
                result = result[0].get("text", "")
            tables = orjson.loads(result) if isinstance(result, str) else result
            if isinstance(tables, list):
                return ConnectionTestResponse(
                    success=True, message=f"连接成功，可访问 {len(tables)} 个数据表"
                )
            if isinstance(tables, dict) and "error" in tables:
                return ConnectionTestResponse(success=False, error=tables["error"])
        return ConnectionTestResponse(success=True, message="数据源连接成功")
    except Exception as e:
        return ConnectionTestResponse(success=False, error=str(e))


@router.put("/connections/{name}")
async def update_connection(
    name: str,
    body: UpdateConnectionRequest,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    # Engine connection: body.config → integrations.config (DB),
    # body.secrets → translated via the engine's secret_env_vars allow-list
    # → .env + os.environ.  Hot-reload the engine with the merged config after
    # saving.
    from analytics_agent.db.models import utcnow
    from analytics_agent.db.repository import IntegrationRepo
    from analytics_agent.engines.factory import register_engine

    intg_repo = IntegrationRepo(session)
    intg = await intg_repo.get(name)
    if intg is None:
        raise HTTPException(status_code=404, detail=f"找不到连接“{name}”")

    intg_cfg: dict = {}
    with contextlib.suppress(Exception):
        intg_cfg = orjson.loads(intg.config)

    env_fields: dict[str, str] = {}
    config_fields: dict[str, str] = {}

    # body.config → merged into integrations.config (DB)
    # body.secrets → translated through the engine's secret_env_vars → .env
    for key, value in body.config.items():
        if value is None or value == "" or "•" in value:
            continue
        config_fields[key] = value
    env_fields = _resolve_secrets(intg.type, body.secrets)

    # Normalize Snowflake account URL → account identifier (same rules as POST)
    if intg.type == "snowflake" and config_fields.get("account"):
        config_fields["account"] = _normalize_snowflake_account(config_fields["account"])

    changed = False
    if config_fields:
        new_cfg = {**intg_cfg, **config_fields}
        intg.config = orjson.dumps(new_cfg).decode()
        # Flip source so _seed_integrations doesn't clobber this edit on next startup.
        if intg.source == "yaml":
            intg.source = "ui"
        intg.updated_at = utcnow()
        changed = True

    if env_fields:
        env_path = _find_env_file()
        _upsert_env_vars(env_path, env_fields)
        for k, v in env_fields.items():
            os.environ[k] = v
        changed = True

    if changed:
        await session.commit()

    # Hot-reload the engine with the merged config so the change takes effect
    # without a server restart.
    reload_warning = ""
    try:
        latest_cfg = orjson.loads(intg.config)
        register_engine(intg.name, intg.type, latest_cfg)
    except Exception as exc:  # noqa: BLE001 — surface the reason to the UI
        reload_warning = f" 已保存，但数据源重新加载失败（{exc}）；请重启服务后生效。"

    return {
        "success": True,
        "message": f"连接设置已保存。{reload_warning}",
    }


def _resolve_secrets(intg_type: str, secrets: dict[str, str]) -> dict[str, str]:
    """Translate friendly secret keys → env-var names via the engine class.

    Each ``QueryEngine`` subclass declares its own ``secret_env_vars`` allow-list
    (see ``analytics_agent.engines.base``). This keeps the API layer ignorant of any
    particular engine's credential fields.  Raises ``HTTPException(400)`` for
    any secret key the engine does not recognise.
    """
    from analytics_agent.engines.factory import get_secret_env_vars

    mapping = get_secret_env_vars(intg_type)

    unknown = [k for k in secrets if k not in mapping]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"{intg_type!r} 中存在未知的密钥字段：{unknown}。有效字段：{list(mapping)}",
        )

    env_vars: dict[str, str] = {}
    for k, v in secrets.items():
        if v is not None and "•" not in v:
            env_vars[mapping[k]] = v
    return env_vars


def _normalize_snowflake_account(raw: str) -> str:
    """Accept a Snowflake account URL or bare account identifier and return the id.

    Kept in sync with the POST /connections normalization so edits can't introduce a
    format the engine won't recognize.
    """
    import re as _re

    raw = raw.strip()
    m = _re.search(r"app\.snowflake\.com/([^/]+)/([^/#?]+)", raw, _re.IGNORECASE)
    if m:
        return f"{m.group(1)}-{m.group(2)}".lower()
    m = _re.match(r"https?://([^.]+)\.snowflakecomputing\.com", raw, _re.IGNORECASE)
    if m:
        return m.group(1)
    cleaned = _re.sub(r"^https?://", "", raw, flags=_re.IGNORECASE)
    return cleaned.split(".")[0].split("/")[0]


def _upsert_env_vars(path: pathlib.Path, fields: dict[str, str]) -> None:
    """Replace or append ``KEY="VALUE"`` lines in .env.

    Values are **always** double-quoted so that PEM blocks, passwords with
    special characters (#, $, spaces, backslashes) and bare words all
    round-trip correctly through both python-dotenv and ``set -a; source
    .env``.  Embedded backslashes are doubled and embedded double-quotes are
    backslash-escaped before wrapping.
    """
    import re

    if not path.exists():
        path.write_text("", encoding="utf-8")
    content = path.read_text(encoding="utf-8")

    def _format(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    for key, value in fields.items():
        # Match either KEY="...multiline..." or KEY=bare-value (single line).
        # DOTALL lets .*? span newlines inside the quoted form.
        pattern = re.compile(
            rf'^{re.escape(key)}=(?:"(?:\\.|[^"\\])*"|[^\n]*)$',
            re.MULTILINE | re.DOTALL,
        )
        new_line = f"{key}={_format(value)}"
        if pattern.search(content):

            def _replace(_m: re.Match[str], replacement: str = new_line) -> str:
                return replacement

            content = pattern.sub(_replace, content)
        else:
            content = content.rstrip("\n") + f"\n{new_line}\n"
    path.write_text(content, encoding="utf-8")


def _find_env_file() -> pathlib.Path:
    """Locate .env relative to the repo root, not a hardcoded absolute path.

    Resolution order:
    1. ANALYTICS_AGENT_ENV_FILE env var (explicit override)
    2. Repo root derived from this file's location (backend/src/analytics_agent/api/settings.py
       → parents[4] is the repo root)
    3. engines_config parent (config.yaml sibling) — cwd-based heuristic
    4. Bare ".env" fallback (cwd)
    """
    env_file_override = os.environ.get("ANALYTICS_AGENT_ENV_FILE", "")
    if env_file_override:
        return pathlib.Path(env_file_override)

    # parents[0]=api, [1]=analytics_agent, [2]=src, [3]=backend, [4]=repo root
    repo_root_candidate = pathlib.Path(__file__).resolve().parents[4] / ".env"
    if repo_root_candidate.exists():
        return repo_root_candidate

    from analytics_agent.config import settings as _settings

    # engines_config is typically "./config.yaml" — resolve relative to cwd
    candidate = pathlib.Path(_settings.engines_config).parent / ".env"
    if candidate.exists():
        return candidate
    return pathlib.Path(".env")


# --- Tool toggle endpoint ---


@router.put("/tools")
async def update_tools(
    body: UpdateToolsRequest, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    repo = SettingsRepo(session)
    await repo.set(_KEY_DISABLED_TOOLS, orjson.dumps(body.disabled_tools).decode())
    await repo.set(_KEY_DISABLED_CONNECTIONS, orjson.dumps(body.disabled_connections).decode())
    return {"success": True, "message": "工具设置已保存。"}


# --- Prompt endpoints ---


@router.get("/prompt", response_model=PromptContent)
async def get_prompt(session: AsyncSession = Depends(get_session)) -> PromptContent:
    from analytics_agent.prompts.system import get_prompt_template

    repo = SettingsRepo(session)
    custom = await repo.get(_KEY_PROMPT)
    if custom:
        return PromptContent(content=custom, is_custom=True)
    return PromptContent(content=get_prompt_template(), is_custom=False)


@router.put("/prompt")
async def update_prompt(
    body: UpdatePromptRequest, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    repo = SettingsRepo(session)
    await repo.set(_KEY_PROMPT, body.content)
    return {"success": True, "message": "自定义提示词已保存。"}


@router.delete("/prompt")
async def reset_prompt(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    repo = SettingsRepo(session)
    await repo.delete(_KEY_PROMPT)
    return {"success": True, "message": "提示词已恢复默认值。"}


# --- LLM settings endpoints ---

_KEY_LLM_CONFIG = "llm_config"


def _fernet_encrypt(value: str) -> str:
    """Encrypt a string with the configured OAUTH_MASTER_KEY; returns plaintext if key absent."""
    from analytics_agent.config import settings as cfg

    key = cfg.oauth_master_key.strip()
    if not key:
        return value
    from cryptography.fernet import Fernet

    return Fernet(key.encode()).encrypt(value.encode()).decode()


def _fernet_decrypt(value: str) -> str:
    """Decrypt a Fernet token if it looks like ciphertext; returns value as-is otherwise."""
    if not value.startswith("gAAAAA"):
        return value  # plaintext (no key was set when it was stored)
    from analytics_agent.config import settings as cfg

    key = cfg.oauth_master_key.strip()
    if not key:
        raise ValueError(
            "LLM api_key is encrypted in the DB but OAUTH_MASTER_KEY is not set. "
            "Restore the original key."
        )
    from cryptography.fernet import Fernet

    return Fernet(key.encode()).decrypt(value.encode()).decode()


def _parse_openai_compatible_headers_json(raw: str | None) -> dict[str, str]:
    if not raw or not str(raw).strip():
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in data.items():
        ks = str(k).strip()
        if not ks:
            continue
        out[ks] = "" if v is None else str(v)
    return out


def _merge_openai_compatible_headers_request(
    request_json: str | None, stored_json: str | None
) -> dict[str, str]:
    """Build headers for an openai-compatible LLM request using the UI payload plus stored secrets.

    The Model settings UI lists saved header keys but leaves values blank so secrets
    are not echoed; empty strings in the request must keep the previously stored value.
    """
    stored = _parse_openai_compatible_headers_json(stored_json)
    req = _parse_openai_compatible_headers_json(request_json)
    if not req:
        return dict(stored)
    out: dict[str, str] = {}
    for k, v in req.items():
        stripped = v.strip()
        if stripped:
            out[k] = stripped
        elif k in stored:
            out[k] = stored[k]
    return out


class LlmSettingsResponse(BaseModel):
    provider: str = "anthropic"
    model: str = ""
    has_key: bool = False
    # Bedrock only — signals that explicit AWS keys are stored. Callers use this
    # to decide whether to show a masked-placeholder in the settings UI.
    has_aws_keys: bool = False
    aws_region: str = ""
    enable_prompt_cache: bool = True
    # OpenAI-compatible proxy fields
    base_url: str = ""
    openai_compatible_model: str = ""
    has_openai_compatible_headers: bool = False
    openai_compatible_header_keys: list[str] = []  # Header keys (values omitted for security)


class UpdateLlmSettingsRequest(BaseModel):
    provider: str = "anthropic"
    api_key: str = ""
    model: str = ""
    # Bedrock-only fields. Leave blank to use the default AWS credential chain.
    aws_region: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    # Prompt caching for system prompt + tool definitions (Anthropic + Bedrock).
    enable_prompt_cache: bool = True
    # OpenAI-compatible proxy fields
    base_url: str = ""
    openai_compatible_model: str = ""
    openai_compatible_headers: str = ""  # JSON string: {"Authorization": "Bearer token"}


@router.get("/llm", response_model=LlmSettingsResponse)
async def get_llm_settings() -> LlmSettingsResponse:
    """Return current LLM config.

    The startup hook (_load_llm_config_from_db in main.py) copies any DB-stored
    key into the settings singleton, so reading the singleton is authoritative.
    """
    from analytics_agent.config import PROVIDER_KEY_ATTR
    from analytics_agent.config import settings as cfg

    provider = cfg.llm_provider
    key_attr = PROVIDER_KEY_ATTR.get(provider, "")
    has_aws_keys = bool(cfg.aws_access_key_id and cfg.aws_secret_access_key)
    has_openai_compatible_headers = bool(cfg.openai_compatible_headers)
    openai_compatible_header_keys: list[str] = []
    if has_openai_compatible_headers:
        try:
            headers = json.loads(cfg.openai_compatible_headers)
            openai_compatible_header_keys = (
                list(headers.keys()) if isinstance(headers, dict) else []
            )
        except (json.JSONDecodeError, TypeError):
            pass
    if provider == "bedrock":
        # Bedrock has no single "API key". It's considered configured if the
        # provider is explicitly selected — auth falls back to the AWS credential
        # chain (env vars, ~/.aws/credentials, IAM role) at call time.
        has_key = True
    elif provider == "openai-compatible":
        # Configured when a URL is set; key/headers are optional (some proxies use no auth).
        has_key = bool(cfg.openai_compatible_base_url)
    elif provider == "deepseek":
        has_key = bool(cfg.deepseek_api_key and cfg.deepseek_base_url)
    else:
        has_key = bool(getattr(cfg, key_attr, "")) if key_attr else False
    effective_base_url = (
        cfg.deepseek_base_url if provider == "deepseek" else cfg.openai_compatible_base_url
    )
    return LlmSettingsResponse(
        provider=provider,
        model=cfg.get_llm_model(),
        has_key=has_key,
        has_aws_keys=has_aws_keys,
        aws_region=cfg.aws_region,
        enable_prompt_cache=cfg.enable_prompt_cache,
        base_url=effective_base_url,
        openai_compatible_model=cfg.openai_compatible_model,
        has_openai_compatible_headers=has_openai_compatible_headers,
        openai_compatible_header_keys=openai_compatible_header_keys,
    )


class TestLlmKeyRequest(BaseModel):
    provider: str = "anthropic"
    api_key: str = ""
    model: str = ""
    # Bedrock-only — leave blank to use the default AWS credential chain.
    aws_region: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    # OpenAI-compatible proxy fields
    base_url: str = ""
    openai_compatible_model: str = ""
    openai_compatible_headers: str = ""  # JSON string: {"Authorization": "Bearer token"}


class TestLlmKeyResponse(BaseModel):
    ok: bool
    message: str = ""


@router.post("/llm/test", response_model=TestLlmKeyResponse)
async def test_llm_key(body: TestLlmKeyRequest) -> TestLlmKeyResponse:
    """Validate an API key by making a minimal 1-token call to the provider.

    Does NOT save anything — purely a connectivity check.
    """
    import asyncio
    import logging

    from pydantic import SecretStr

    logger = logging.getLogger(__name__)
    logger.info(f"Testing LLM provider: {body.provider}")

    def _run() -> None:
        from analytics_agent.config import PROVIDER_DEFAULTS

        defaults = PROVIDER_DEFAULTS.get(body.provider, PROVIDER_DEFAULTS["openai"])
        model = body.model or defaults["chart"]  # use cheap/fast tier for the test

        from langchain_core.language_models.chat_models import BaseChatModel

        llm: BaseChatModel
        if body.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(model_name=model, api_key=SecretStr(body.api_key), max_tokens=1)  # type: ignore[call-arg]
        elif body.provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(  # type: ignore[assignment]
                model=model, google_api_key=SecretStr(body.api_key), max_output_tokens=1
            )
        elif body.provider == "bedrock":
            from langchain_aws import ChatBedrockConverse

            # Fall back to whatever is already in settings/env when the request
            # omits a field — lets the user verify "existing" creds without
            # retyping them.
            from analytics_agent.config import settings as _cfg

            bk_kwargs: dict = {
                "model": model,
                "region_name": body.aws_region or _cfg.aws_region or "us-west-2",
                "max_tokens": 1,
            }
            akid = body.aws_access_key_id or _cfg.aws_access_key_id
            asak = body.aws_secret_access_key or _cfg.aws_secret_access_key
            tok = body.aws_session_token or _cfg.aws_session_token
            if akid and asak:
                bk_kwargs["aws_access_key_id"] = SecretStr(akid)
                bk_kwargs["aws_secret_access_key"] = SecretStr(asak)
                if tok:
                    bk_kwargs["aws_session_token"] = SecretStr(tok)
            llm = ChatBedrockConverse(**bk_kwargs)
        elif body.provider == "openai-compatible":
            from analytics_agent.agent.llm import _build_openai_compatible
            from analytics_agent.config import settings as _cfg

            url = body.base_url
            if not url:
                raise ValueError("OpenAI 兼容服务必须填写服务地址")
            # Model is optional — use whatever the user specified, fall back to a
            # generic name that most OpenAI-compatible proxies accept for tests.
            model = body.openai_compatible_model or body.model or "gpt-3.5-turbo"

            logger.info(f"Testing openai-compatible provider: url={url}, model={model}")

            headers = _merge_openai_compatible_headers_request(
                body.openai_compatible_headers, _cfg.openai_compatible_headers
            )
            if headers:
                logger.info(f"openai-compatible headers used (names only): {list(headers.keys())}")

            llm = _build_openai_compatible(
                model,
                url,
                headers,
                api_key=body.api_key or _cfg.openai_compatible_api_key,
                max_tokens=1,
            )
        elif body.provider == "deepseek":
            from analytics_agent.agent.llm import _build_openai_compatible
            from analytics_agent.config import settings as _cfg

            llm = _build_openai_compatible(
                body.model or defaults["chart"],
                body.base_url or _cfg.deepseek_base_url or "https://api.deepseek.com/v1",
                {},
                api_key=body.api_key or _cfg.deepseek_api_key,
                max_tokens=1,
            )
        else:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(  # type: ignore[assignment]
                model=model,
                max_tokens=1,
                temperature=0,
                api_key=SecretStr(body.api_key),  # type: ignore[call-arg]
            )
        llm.invoke("hi")

    _VERIFY_TIMEOUT_S = 30.0
    _VERIFY_TIMEOUT_MSG = (
        "连接验证在 30 秒后超时。模型服务可能响应较慢、无法访问，或被防火墙、代理拦截。"
        "请检查服务地址、凭据和网络后重试。"
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(_run), timeout=_VERIFY_TIMEOUT_S)
        return TestLlmKeyResponse(ok=True, message="API 密钥验证成功")
    except TimeoutError:
        return TestLlmKeyResponse(ok=False, message=_VERIFY_TIMEOUT_MSG)
    except Exception as exc:
        import logging

        logger = logging.getLogger(__name__)
        raw = str(exc)
        logger.error(f"LLM test failed for provider={body.provider}: {raw}")
        if body.provider == "openai-compatible":
            logger.error(
                f"openai-compatible provider error details: {exc.__class__.__name__}: {raw}"
            )
        if (
            "401" in raw
            or "authentication" in raw.lower()
            or "invalid" in raw.lower()
            and "key" in raw.lower()
        ):
            msg = "API 密钥无效，请检查后重试"
        elif "403" in raw:
            msg = "该 API 密钥没有所需权限"
        elif "429" in raw or "rate" in raw.lower():
            msg = "请求频率受限，密钥看起来有效，请稍后重试"
        elif "connect" in raw.lower() or "network" in raw.lower():
            msg = "无法连接模型服务商，请检查网络连接"
        else:
            msg = raw[:120].strip()
        return TestLlmKeyResponse(ok=False, message=msg)


@router.put("/llm")
async def update_llm_settings(
    body: UpdateLlmSettingsRequest,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Persist LLM config to the settings table (not .env).

    Storing in DB means the app works with zero env vars — the startup hook
    loads this row back into the singleton on every restart.
    """
    from analytics_agent.config import settings as cfg

    repo = SettingsRepo(session)

    # Merge with any existing stored record so fields not in this request are preserved.
    existing: dict[str, str] = {}
    raw = await repo.get(_KEY_LLM_CONFIG)
    if raw:
        try:
            existing = orjson.loads(raw)
        except Exception:
            pass

    new_cfg: dict[str, str] = {**existing, "provider": body.provider}
    openai_compatible_headers_merged_plain: str | None = None
    model_to_store = body.model
    if (
        body.provider == "openai-compatible"
        and not model_to_store.strip()
        and body.openai_compatible_model
    ):
        model_to_store = body.openai_compatible_model
    if model_to_store.strip():
        new_cfg["model"] = model_to_store.strip()
    if body.api_key:
        new_cfg["api_key"] = _fernet_encrypt(body.api_key)
    # Bedrock AWS fields. Region stored plaintext (non-secret); keys encrypted.
    if body.aws_region:
        new_cfg["aws_region"] = body.aws_region
    if body.aws_access_key_id:
        new_cfg["aws_access_key_id"] = _fernet_encrypt(body.aws_access_key_id)
    if body.aws_secret_access_key:
        new_cfg["aws_secret_access_key"] = _fernet_encrypt(body.aws_secret_access_key)
    if body.aws_session_token:
        new_cfg["aws_session_token"] = _fernet_encrypt(body.aws_session_token)
    # Bool — always persisted (no truthy gate; the user may want to set it false).
    new_cfg["enable_prompt_cache"] = "true" if body.enable_prompt_cache else "false"
    # OpenAI-compatible proxy fields. URL and model stored plaintext; headers encrypted.
    if body.base_url:
        new_cfg["base_url"] = body.base_url
    if body.openai_compatible_model:
        new_cfg["openai_compatible_model"] = body.openai_compatible_model
    if body.provider == "openai-compatible" and body.openai_compatible_headers.strip():
        existing_enc = existing.get("openai_compatible_headers", "") or ""
        existing_plain = _fernet_decrypt(existing_enc) if existing_enc else ""
        merged = _merge_openai_compatible_headers_request(
            body.openai_compatible_headers, existing_plain
        )
        if merged:
            openai_compatible_headers_merged_plain = json.dumps(merged)
            new_cfg["openai_compatible_headers"] = _fernet_encrypt(
                openai_compatible_headers_merged_plain
            )
        else:
            new_cfg.pop("openai_compatible_headers", None)
            openai_compatible_headers_merged_plain = ""

    await repo.set(_KEY_LLM_CONFIG, orjson.dumps(new_cfg).decode())

    # Update os.environ + singleton so llm.py picks up changes immediately
    # (no restart required after the wizard completes).
    from analytics_agent.config import PROVIDER_KEY_ATTR, PROVIDER_KEY_ENV

    os.environ["LLM_PROVIDER"] = body.provider
    cfg.llm_provider = body.provider
    if model_to_store.strip():
        os.environ["LLM_MODEL"] = model_to_store.strip()
        cfg.llm_model = model_to_store.strip()
    if body.api_key:
        env_var = PROVIDER_KEY_ENV.get(body.provider)
        attr = PROVIDER_KEY_ATTR.get(body.provider)
        if env_var:
            os.environ[env_var] = body.api_key
        if attr:
            setattr(cfg, attr, body.api_key)
    # Bedrock fields flow into both env and singleton so langchain-aws picks them up.
    if body.aws_region:
        os.environ["AWS_REGION"] = body.aws_region
        cfg.aws_region = body.aws_region
    if body.aws_access_key_id:
        os.environ["AWS_ACCESS_KEY_ID"] = body.aws_access_key_id
        cfg.aws_access_key_id = body.aws_access_key_id
    if body.aws_secret_access_key:
        os.environ["AWS_SECRET_ACCESS_KEY"] = body.aws_secret_access_key
        cfg.aws_secret_access_key = body.aws_secret_access_key
    if body.aws_session_token:
        os.environ["AWS_SESSION_TOKEN"] = body.aws_session_token
        cfg.aws_session_token = body.aws_session_token
    cfg.enable_prompt_cache = body.enable_prompt_cache
    os.environ["ENABLE_PROMPT_CACHE"] = "true" if body.enable_prompt_cache else "false"
    # OpenAI-compatible proxy fields flow into both env and singleton.
    if body.base_url:
        if body.provider == "deepseek":
            os.environ["DEEPSEEK_BASE_URL"] = body.base_url
            cfg.deepseek_base_url = body.base_url
        else:
            os.environ["OPENAI_COMPATIBLE_BASE_URL"] = body.base_url
            cfg.openai_compatible_base_url = body.base_url
    if body.openai_compatible_model:
        os.environ["OPENAI_COMPATIBLE_MODEL"] = body.openai_compatible_model
        cfg.openai_compatible_model = body.openai_compatible_model
    if openai_compatible_headers_merged_plain is not None:
        if openai_compatible_headers_merged_plain:
            os.environ["OPENAI_COMPATIBLE_HEADERS"] = openai_compatible_headers_merged_plain
            cfg.openai_compatible_headers = openai_compatible_headers_merged_plain
        else:
            os.environ.pop("OPENAI_COMPATIBLE_HEADERS", None)
            cfg.openai_compatible_headers = ""

    return {"success": True, "message": "模型设置已保存。"}


# --- Display settings endpoints ---


@router.get("/display", response_model=DisplaySettings)
async def get_display(session: AsyncSession = Depends(get_session)) -> DisplaySettings:
    repo = SettingsRepo(session)
    raw = await repo.get(_KEY_DISPLAY)
    if raw:
        try:
            data = orjson.loads(raw)
            return DisplaySettings(
                app_name=data.get("app_name", "数据分析智能体"), logo_url=data.get("logo_url", "")
            )
        except Exception:
            pass
    return DisplaySettings()


@router.put("/display")
async def update_display(
    body: UpdateDisplayRequest, session: AsyncSession = Depends(get_session)
) -> dict[str, Any]:
    repo = SettingsRepo(session)
    await repo.set(
        _KEY_DISPLAY, orjson.dumps({"app_name": body.app_name, "logo_url": body.logo_url}).decode()
    )
    return {"success": True, "message": "显示设置已保存。"}
