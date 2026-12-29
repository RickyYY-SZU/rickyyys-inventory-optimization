"""Bounded DAG execution, artifact provenance and atomic per-run checkpoints."""

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Task(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    tasks: list[Task] = Field(min_length=1, max_length=12)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate(plan, allowed):
    nodes = {t.id: t for t in plan.tasks}
    if len(nodes) != len(plan.tasks):
        raise ValueError("duplicate task ID")
    for task in nodes.values():
        if task.tool not in allowed:
            raise ValueError(f"unknown or disabled tool: {task.tool}")
        if set(task.depends_on) - nodes.keys():
            raise ValueError("unknown dependency")
        if len(set(task.depends_on)) != len(task.depends_on):
            raise ValueError("duplicate dependency")
    visited: set[str] = set()
    while len(visited) < len(nodes):
        ready = {k for k, t in nodes.items() if k not in visited and set(t.depends_on) <= visited}
        if not ready:
            raise ValueError("cycle in plan")
        visited |= ready
    return nodes


def resolve(value, artifacts, allowed):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            ref = value["$ref"]
            parts = ref.split(".") if isinstance(ref, str) else []
            if not parts or parts[0] not in allowed:
                raise ValueError("reference must name declared dependency")
            result = artifacts[parts[0]]["payload"]
            for p in parts[1:]:
                result = result[int(p)] if isinstance(result, list) else result[p]
            return result
        return {k: resolve(v, artifacts, allowed) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, artifacts, allowed) for v in value]
    return value


def artifact(task, args, payload, parents):
    return {
        "task_id": task.id,
        "tool": task.tool,
        "arguments": args,
        "payload": payload,
        "parent_hashes": parents,
        "content_hash": digest([task.tool, args, payload, parents]),
    }


class Checkpoint:
    def __init__(self, directory, run_id):
        self.path = Path(directory) / f"{digest(run_id)}.json"

    def load(self):
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, name = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(canonical(state))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def decode(raw):
    if hasattr(raw, "content"):
        raw = raw.content
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("tool did not return structured JSON")
    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "text" in raw[0]:
        raw = json.loads(raw[0]["text"])
    if isinstance(raw, dict) and raw.get("error"):
        raise ValueError(canonical(raw))
    if not isinstance(raw, (list, dict)):
        raise ValueError("unsupported tool payload")
    return raw


async def execute(plan, tools, checkpoint, context, prior=None, max_parallel=3, timeout=120):
    nodes = validate(plan, tools)
    fingerprint = digest([plan.model_dump(), context])
    saved = checkpoint.load()
    artifacts: dict[str, Any] = {}
    errors: dict[str, str] = {}
    if saved.get("fingerprint") == fingerprint:
        artifacts = saved.get("artifacts", {})
        if any("corrupt artifact" in issue for issue in verify_artifacts(artifacts)):
            artifacts = {}
    checkpoint.save(
        {
            "fingerprint": fingerprint,
            "context": context,
            "plan": plan.model_dump(),
            "artifacts": artifacts,
            "errors": {},
        }
    )
    if prior:
        # Reuse only successful tasks whose definition and entire dependency ancestry match.
        old_nodes = {t.id: t.model_dump() for t in prior[0].tasks}
        pending = set(nodes)
        while pending:
            ready = [k for k in pending if not (set(nodes[k].depends_on) & pending)]
            for k in ready:
                t = nodes[k]
                old = prior[1].get(k)
                if (
                    old
                    and old_nodes.get(k) == t.model_dump()
                    and all(d in artifacts for d in t.depends_on)
                ):
                    parents = [artifacts[d]["content_hash"] for d in t.depends_on]
                    if parents == old["parent_hashes"]:
                        artifacts[k] = old
                pending.remove(k)
    semaphore = asyncio.Semaphore(max_parallel)

    async def one(t):
        async with semaphore:
            try:
                args = resolve(t.args, artifacts, set(t.depends_on))
                raw = await asyncio.wait_for(tools[t.tool](args), timeout=timeout)
                payload = decode(raw)
                return (
                    t.id,
                    artifact(
                        t, args, payload, [artifacts[d]["content_hash"] for d in t.depends_on]
                    ),
                    None,
                )
            except Exception as exc:
                return t.id, None, str(exc)

    while len(set(artifacts) | set(errors)) < len(nodes):
        remaining = [t for k, t in nodes.items() if k not in artifacts and k not in errors]
        for t in remaining:
            if set(t.depends_on) & errors.keys():
                errors[t.id] = "SKIPPED: dependency failed"
        ready = [
            t for t in remaining if t.id not in errors and set(t.depends_on) <= artifacts.keys()
        ]
        if not ready:
            if len(set(artifacts) | set(errors)) == len(nodes):
                break
            continue
        for future in asyncio.as_completed([one(t) for t in ready]):
            k, a, e = await future
            if e is not None:
                errors[k] = e
            else:
                artifacts[k] = a
            checkpoint.save(
                {
                    "fingerprint": fingerprint,
                    "context": context,
                    "plan": plan.model_dump(),
                    "artifacts": artifacts,
                    "errors": errors,
                }
            )
    checkpoint.save(
        {
            "fingerprint": fingerprint,
            "context": context,
            "plan": plan.model_dump(),
            "artifacts": artifacts,
            "errors": errors,
        }
    )
    return artifacts, errors


def verify_artifacts(artifacts):
    issues = []
    planning_versions = set()
    for k, a in artifacts.items():
        if a["content_hash"] != digest(
            [a["tool"], a["arguments"], a["payload"], a["parent_hashes"]]
        ):
            issues.append(f"{k}: corrupt artifact")
        p = a["payload"]
        if not isinstance(p, dict):
            continue
        lineage = p.get("lineage", {})
        if lineage.get("source") == "planning_csv":
            planning_versions.add((lineage.get("inventory_kind"), lineage.get("dataset_version")))
        if a["tool"] == "analyze_inventory_health" and lineage.get("inventory_kind") != "actual":
            issues.append(f"{k}: real inventory not established")
        if "columns" in p and "rows" in p and any(set(r) - set(p["columns"]) for r in p["rows"]):
            issues.append(f"{k}: SQL columns mismatch")
    if planning_versions and any(a["tool"] == "execute_sql" for a in artifacts.values()):
        issues.append(
            "SQL snapshot and planning CSV have no verified shared dataset version; results are separate, not a verified join."
        )
    if len(planning_versions) > 1:
        issues.append(
            "Planning artifacts have different scenario/version; do not combine without explicit comparison."
        )
    return issues


def evidence_report(artifacts, errors, issues):
    """No LLM-generated numerical claims: results are rendered directly from artifacts."""
    parts = ["### 已验证的任务结果" if not issues and not errors else "### 部分结果／验证警告"]
    for k, a in artifacts.items():
        p = a["payload"]
        parts.append(f"\n**{k} / {a['tool']}**（证据 `{a['content_hash'][:12]}`）")
        if isinstance(p, dict):
            scalar = {
                key: v
                for key, v in p.items()
                if isinstance(v, (str, int, float, bool)) or v is None
            }
            parts.append("```json\n" + json.dumps(scalar, ensure_ascii=False, indent=2) + "\n```")
            rows = (
                p.get("rows")
                or p.get("orders")
                or p.get("weekly_summary")
                or p.get("inventory_health")
            )
            if rows:
                parts.append(
                    "结果预览（最多 8 行）：\n```json\n"
                    + json.dumps(rows[:8], ensure_ascii=False, indent=2)
                    + "\n```"
                )
        else:
            parts.append("```json\n" + json.dumps(p[:8], ensure_ascii=False, indent=2) + "\n```")
    if errors or issues:
        parts.append("\n未通过／未完成：" + canonical({"errors": errors, "issues": issues}))
    return "\n".join(parts)


def evidence_chart(artifacts):
    """Only chart original artifact rows; select a basic encoding deterministically."""
    for a in reversed(list(artifacts.values())):
        p = a["payload"]
        if not isinstance(p, dict):
            continue
        rows = p.get("rows") or p.get("orders") or p.get("plan")
        if not rows or not isinstance(rows, list) or not isinstance(rows[0], dict):
            continue
        fields = list(rows[0])
        y = next(
            (k for k in ("order_units", "forecast_units", "count", "total") if k in fields), None
        )
        if y is None:
            y = next(
                (
                    k
                    for k in fields
                    if all(
                        isinstance(r.get(k), (float, int)) and not isinstance(r.get(k), bool)
                        for r in rows
                    )
                ),
                None,
            )
        x = next(
            (
                k
                for k in ("week_start", "week", "category", "warehouse_name")
                if k in fields and k != y
            ),
            None,
        )
        if x is None:
            x = next((k for k in fields if k != y and isinstance(rows[0].get(k), str)), None)
        if x is None or y is None:
            continue
        encoding = {
            "x": {
                "field": x,
                "type": "temporal"
                if x == "week_start"
                else ("ordinal" if x == "week" else "nominal"),
            },
            "y": {"field": y, "type": "quantitative"},
        }
        if "category" in fields and x != "category":
            encoding["color"] = {"field": "category", "type": "nominal"}
        return {
            "vega_lite_spec": {
                "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
                "data": {"values": rows[:1000]},
                "mark": "point" if x in ("week", "week_start") else "bar",
                "encoding": encoding,
                "title": f"Evidence {a['content_hash'][:12]}",
            },
            "chart_type": "point" if x in ("week", "week_start") else "bar",
            "reasoning": "Directly rendered from evidence artifact; up to 1,000 rows.",
        }
    return None
