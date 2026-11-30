from types import SimpleNamespace

import orjson
from analytics_agent.agent.history import build_history


def _message(message_id: str, event_type: str, role: str, payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=message_id,
        event_type=event_type,
        role=role,
        payload=orjson.dumps(payload).decode(),
    )


def test_build_history_removes_legacy_datahub_context() -> None:
    stored = [
        _message("u1", "TEXT", "user", {"text": "分析销售额"}),
        _message(
            "tc1",
            "TOOL_CALL",
            "assistant",
            {"tool_name": "search_business_context", "tool_input": {}},
        ),
        _message(
            "tr1",
            "TOOL_RESULT",
            "assistant",
            {
                "tool_name": "search_business_context",
                "result": "DataHub is not configured",
                "is_error": True,
            },
        ),
        _message(
            "a1",
            "COMPLETE",
            "assistant",
            {"text": "DataHub 未配置，无法核对口径。\n销售额已完成统计。"},
        ),
        _message("u2", "TEXT", "user", {"text": "/improve-context"}),
        _message(
            "a2",
            "COMPLETE",
            "assistant",
            {"text": "DataHub 文档缺口分析"},
        ),
    ]

    history = build_history(stored, current_user_text="继续")
    rendered = "\n".join(str(message.content) for message in history)
    rendered += "\n" + "\n".join(str(getattr(message, "tool_calls", "")) for message in history)

    assert "DataHub" not in rendered
    assert "search_business_context" not in rendered
    assert "/improve-context" not in rendered
    assert "销售额已完成统计" in rendered
