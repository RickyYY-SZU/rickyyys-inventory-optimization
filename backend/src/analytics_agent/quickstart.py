"""Quickstart wizard and server lifecycle management for analytics-agent."""

from __future__ import annotations

import getpass
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import click

from analytics_agent.config import get_config_dir

# ── Engine prompts ─────────────────────────────────────────────────────────────

# Each entry: list of (prompt_label, env_var_name, is_secret)
_ENGINE_FIELDS: dict[str, list[tuple[str, str, bool]]] = {
    "snowflake": [
        ("Account (e.g. xy12345.us-east-1)", "SNOWFLAKE_ACCOUNT", False),
        ("Warehouse", "SNOWFLAKE_WAREHOUSE", False),
        ("Database", "SNOWFLAKE_DATABASE", False),
        ("Schema", "SNOWFLAKE_SCHEMA", False),
        ("User", "SNOWFLAKE_USER", False),
        ("Password", "SNOWFLAKE_PASSWORD", True),
    ],
    "bigquery": [
        ("GCP Project ID", "BIGQUERY_PROJECT", False),
        ("Dataset", "BIGQUERY_DATASET", False),
        ("Path to service-account JSON key", "BIGQUERY_CREDENTIALS_FILE", False),
    ],
    "postgresql": [
        ("Host", "POSTGRES_HOST", False),
        ("Port", "POSTGRES_PORT", False),
        ("Database", "POSTGRES_DATABASE", False),
        ("User", "POSTGRES_USER", False),
        ("Password", "POSTGRES_PASSWORD", True),
    ],
    "mysql": [
        ("Host", "MYSQL_HOST", False),
        ("Port", "MYSQL_PORT", False),
        ("Database", "MYSQL_DATABASE", False),
        ("User", "MYSQL_USER", False),
        ("Password", "MYSQL_PASSWORD", True),
    ],
}

# config.yaml connection block template per engine type.
# Values reference ${ENV_VAR} substitution supported by analytics-agent.
_ENGINE_CONFIG_TEMPLATE: dict[str, dict[str, Any]] = {
    "snowflake": {
        "account": "${SNOWFLAKE_ACCOUNT}",
        "warehouse": "${SNOWFLAKE_WAREHOUSE}",
        "database": "${SNOWFLAKE_DATABASE}",
        "schema": "${SNOWFLAKE_SCHEMA}",
        "user": "${SNOWFLAKE_USER}",
        "password": "${SNOWFLAKE_PASSWORD}",
    },
    "bigquery": {
        "project": "${BIGQUERY_PROJECT}",
        "dataset": "${BIGQUERY_DATASET}",
        "credentials_file": "${BIGQUERY_CREDENTIALS_FILE}",
    },
    "postgresql": {
        "host": "${POSTGRES_HOST}",
        "port": "${POSTGRES_PORT}",
        "database": "${POSTGRES_DATABASE}",
        "user": "${POSTGRES_USER}",
        "password": "${POSTGRES_PASSWORD}",
    },
    "mysql": {
        "host": "${MYSQL_HOST}",
        "port": "${MYSQL_PORT}",
        "database": "${MYSQL_DATABASE}",
        "user": "${MYSQL_USER}",
        "password": "${MYSQL_PASSWORD}",
    },
}

# ── Helpers ────────────────────────────────────────────────────────────────────


def _prompt(label: str, default: str = "", secret: bool = False) -> str:
    if secret:
        value = getpass.getpass(f"  {label}: ")
    else:
        if default:
            value = click.prompt(f"  {label}", default=default)
        else:
            value = click.prompt(f"  {label}")
    return value.strip()


def _write_env(path: Path, updates: dict[str, str]) -> None:
    """Merge updates into an existing .env file (or create it)."""
    existing: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                existing[k.strip()] = v.strip()
    existing.update(updates)
    lines = [f"{k}={v}" for k, v in existing.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_config_yaml(path: Path, engine_type: str, engine_name: str) -> None:
    """Write (or merge) a config.yaml with one engine entry using ${VAR} refs."""
    import yaml

    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            pass

    engines: list[dict[str, Any]] = existing.get("engines", [])
    # Remove any existing entry with the same name to avoid duplicates
    engines = [e for e in engines if e.get("name") != engine_name]
    engines.append(
        {
            "type": engine_type,
            "name": engine_name,
            "connection": _ENGINE_CONFIG_TEMPLATE[engine_type],
        }
    )
    existing["engines"] = engines

    # Preserve other configuration fields
    path.write_text(
        yaml.dump(existing, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


# ── PID / server management ────────────────────────────────────────────────────


def _pid_file() -> Path:
    return get_config_dir() / "agent.pid"


def _log_file() -> Path:
    return get_config_dir() / "logs" / "agent.log"


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def read_pid() -> int | None:
    """Return the PID from the PID file, or None if absent/stale."""
    pf = _pid_file()
    if not pf.exists():
        return None
    try:
        pid = int(pf.read_text(encoding="utf-8").split(":")[0].strip())
    except ValueError:
        return None
    if _is_running(pid):
        return pid
    # Stale — clean up
    pf.unlink(missing_ok=True)
    return None


def read_port() -> int:
    """Return the port from the PID file, defaulting to 8100."""
    pf = _pid_file()
    if not pf.exists():
        return 8100
    parts = pf.read_text(encoding="utf-8").strip().split(":")
    if len(parts) == 2:
        try:
            return int(parts[1])
        except ValueError:
            pass
    return 8100


def _port_in_use(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


def start_server(port: int = 8100) -> int:
    """Launch uvicorn in the background; return the PID."""
    if _port_in_use(port):
        raise RuntimeError(
            f"Port {port} is already in use. "
            "Stop the existing process or choose a different port with --port."
        )
    config_dir = get_config_dir()
    log_dir = config_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "agent.log"

    env = os.environ.copy()
    env["ANALYTICS_AGENT_CONFIG_DIR"] = str(config_dir)

    with open(log_path, "a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "analytics_agent.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                str(port),
            ],
            stdout=log_fh,
            stderr=log_fh,
            env=env,
            start_new_session=True,
        )

    _pid_file().write_text(f"{proc.pid}:{port}", encoding="utf-8")
    return proc.pid


def stop_server() -> bool:
    """Send SIGTERM to the running server. Returns True if a process was killed."""
    pid = read_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    _pid_file().unlink(missing_ok=True)
    return True


def wait_for_server(port: int = 8100, timeout: int = 30) -> bool:
    """Poll health endpoint until ready or timeout (seconds). Returns True on success."""
    import urllib.error
    import urllib.request

    url = f"http://localhost:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False


# ── Wizard ─────────────────────────────────────────────────────────────────────


def run_wizard(port: int = 8100, reconfigure: bool = False) -> None:
    """Interactive quickstart wizard — configures and launches the agent."""
    click.echo(
        textwrap.dedent("""
        ╔══════════════════════════════════════════╗
        ║   Analytics Agent — Quickstart   ║
        ╚══════════════════════════════════════════╝
        """).strip()
    )

    # ── Prerequisites ──────────────────────────────────────────────────────
    click.echo("\n→ Checking prerequisites…")
    _check_prereqs(port)

    config_dir = get_config_dir()

    # ── Idempotency: existing config? ──────────────────────────────────────
    env_path = config_dir / ".env"
    if env_path.exists():
        _bootstrap_and_launch(config_dir, port, open_setup=reconfigure)
        return

    # ── Fresh install: create config dir, bootstrap, and let the browser
    #    wizard handle provider + API key + agent name setup.
    click.echo("\n→ Setting up config directory…")
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "data").mkdir(parents=True, exist_ok=True)
    # Touch .env so subsequent runs detect an existing config.
    if not env_path.exists():
        env_path.write_text("", encoding="utf-8")
    click.echo(f"  ✓ Config directory: {config_dir}/")

    _bootstrap_and_launch(config_dir, port)


def _check_prereqs(port: int) -> None:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 11):
        click.echo(f"  ✗ Python 3.11+ required (found {major}.{minor})", err=True)
        sys.exit(1)
    click.echo(f"  ✓ Python {major}.{minor}")

    if _port_in_use(port):
        click.echo(f"  ✗ Port {port} is already in use", err=True)
        sys.exit(1)
    click.echo(f"  ✓ Port {port} available")


def _bootstrap_and_launch(config_dir: Path, port: int, *, open_setup: bool = False) -> None:
    """Run bootstrap (migrations + seeds) then start the server."""
    import subprocess as _sp

    env = os.environ.copy()
    env["ANALYTICS_AGENT_CONFIG_DIR"] = str(config_dir)

    # Load config-dir .env into the bootstrap subprocess environment
    env_path = config_dir / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()

    result = _sp.run(
        [sys.executable, "-m", "analytics_agent.cli", "bootstrap"],
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        click.echo(result.stderr, err=True)
        sys.exit(result.returncode)
    click.echo("  ✓ Database initialised")

    click.echo("  → Starting server…")
    # Re-export env vars into current process so start_server picks them up
    os.environ.update(env)
    try:
        pid = start_server(port)
    except RuntimeError as e:
        click.echo(f"  ✗ {e}", err=True)
        sys.exit(1)

    if wait_for_server(port):
        click.echo(f"  ✓ Running at http://localhost:{port}  (PID {pid})")
        click.echo(f"  → Logs: {_log_file()}")
        url = f"http://localhost:{port}/#setup" if open_setup else f"http://localhost:{port}"
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
    else:
        click.echo(
            f"  ✗ Server did not respond within 30s — check logs: {_log_file()}",
            err=True,
        )
        sys.exit(1)
