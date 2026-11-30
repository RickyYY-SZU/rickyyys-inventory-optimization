from __future__ import annotations

from dataclasses import dataclass

import orjson


@dataclass
class QualityScore:
    score: int
    label: str
    breakdown: dict


async def compute_context_quality(messages: list) -> QualityScore:
    """Score conversation context using only locally persisted chat events."""
    user_turns = 0
    assistant_answers = 0
    tool_results = 0
    sql_results = 0
    charts = 0
    errors = 0

    for message in messages:
        event_type = getattr(message, "event_type", "")
        role = getattr(message, "role", "")
        payload = getattr(message, "payload", {})
        if isinstance(payload, str):
            try:
                payload = orjson.loads(payload)
            except Exception:
                payload = {}
        if not isinstance(payload, dict):
            payload = {}

        if role == "user" and event_type == "TEXT":
            user_turns += 1
        elif role == "assistant" and event_type == "TEXT":
            if str(payload.get("text", "")).strip():
                assistant_answers += 1
        elif event_type == "TOOL_RESULT":
            tool_results += 1
            if payload.get("is_error"):
                errors += 1
        elif event_type == "SQL":
            if payload.get("rows"):
                sql_results += 1
        elif event_type == "CHART":
            charts += 1
        elif event_type == "ERROR":
            errors += 1

    if user_turns == 0:
        return QualityScore(
            score=1,
            label="信息不足",
            breakdown={"reason": "当前还没有用户问题，暂时无法评估对话上下文。"},
        )

    score = 1
    if assistant_answers or tool_results:
        score = 2
    if user_turns >= 2 or sql_results or charts:
        score = 3
    if sql_results and assistant_answers:
        score = 4
    if user_turns >= 2 and sql_results and assistant_answers and errors == 0:
        score = 5
    if errors:
        score = max(1, score - 1)

    labels = {
        1: "信息不足",
        2: "基础",
        3: "可用",
        4: "良好",
        5: "充分",
    }
    parts = [f"{user_turns} 轮提问"]
    if sql_results:
        parts.append(f"{sql_results} 次有效查询")
    if charts:
        parts.append(f"{charts} 张图表")
    if errors:
        parts.append(f"{errors} 个执行错误")
    reason = "、".join(parts) + "。"
    if score <= 2:
        reason += "补充业务背景、指标口径和筛选条件可提升回答准确度。"
    elif score == 3:
        reason += "上下文已可用于分析，继续补充约束条件会更准确。"
    else:
        reason += "当前上下文信息较完整。"

    return QualityScore(score=score, label=labels[score], breakdown={"reason": reason})
