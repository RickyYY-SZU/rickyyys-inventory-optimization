#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
uv sync
(cd frontend && pnpm install && pnpm build)
exec uv run analytics-agent quickstart "$@"
