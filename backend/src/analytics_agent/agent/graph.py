from __future__ import annotations

from typing import Literal

import orjson
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from analytics_agent.agent.llm import get_llm
from analytics_agent.agent.state import AgentState
from analytics_agent.config import settings
from analytics_agent.prompts.system import build_system_prompt


def get_last_sql_result(state: AgentState) -> dict | None:
    """Scan message history for the last execute_sql ToolMessage and parse its content."""
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == "execute_sql":
            try:
                if isinstance(msg.content, str):
                    return orjson.loads(msg.content)
            except Exception:
                pass
    return None


def _route_after_agent(state: AgentState) -> Literal["chart", "__end__"]:
    result = get_last_sql_result(state)
    if result and result.get("rows"):
        return "chart"
    return "__end__"


def build_graph(
    engine_name: str,
    engine=None,  # pre-resolved engine from resolver.py; if None falls back to registry
    system_prompt_override: str | None = None,
    disabled_tools: set[str] | None = None,
    disabled_connections: set[str] | None = None,
    engine_tools: list | None = None,  # pre-built for MCP data sources (bypasses QueryEngine)
):
    from analytics_agent.agent.chart_generator import chart_node
    from analytics_agent.engines.factory import get_registry

    disabled = disabled_tools or set()
    disabled_connections = disabled_connections or set()
    llm = get_llm(streaming=True)

    from analytics_agent.agent.chart_tool import create_chart
    from analytics_agent.planning.tools import get_planning_tools

    is_mcp = engine_tools is not None
    # Engine tools — MCP data sources supply pre-built tools; native engines use QueryEngine
    if engine_tools is not None:
        engine_tools = [t for t in engine_tools if t.name not in disabled]
    else:
        if engine is None:
            registry = get_registry()
            engine = registry.get(engine_name)
            if not engine:
                raise ValueError(f"Engine '{engine_name}' not found.")
        engine_tools = [t for t in engine.get_tools() if t.name not in disabled]
    chart_tools = (
        [] if "create_chart" in disabled or "chart" in disabled_connections else [create_chart]
    )
    planning_tools = (
        []
        if "planning" in disabled_connections
        else [tool for tool in get_planning_tools() if tool.name not in disabled]
    )
    all_tools = engine_tools + planning_tools + chart_tools

    if system_prompt_override:
        from datetime import date

        system_prompt = system_prompt_override.format(
            engine_name=engine_name, today=date.today().strftime("%B %d, %Y")
        )
        if planning_tools:
            system_prompt += (
                "\n\n## Planning tools\n"
                "Use forecast_demand for weekly demand forecasts and safety stock. "
                "Use optimize_inventory for replenishment quantities and integer inventory plans. "
                "Use sku_demand_forecast for a supplied M5 product ID and store ID, and "
                "sku_inventory_plan for its final-route deterministic constrained simulation. "
                "Report model selection basis and constraint verification; treat CVaR as a "
                "historical explicit mode, never the default. "
                "These tools use the prepared planning dataset and deterministic Python models; "
                "never invent forecast or optimization numbers."
            )
    else:
        system_prompt = build_system_prompt(engine_name)

    # Enable per-tool error handling so validation errors (e.g. hallucinated
    # arguments like filter= on get_entities) are returned as tool messages
    # the agent can read and recover from, rather than crashing the loop.
    for tool in all_tools:
        tool.handle_tool_error = True

    # Prompt caching for the system prompt + tool definitions. A breakpoint on
    # the last system block caches tools+system together (render order is
    # tools → system → messages). Anthropic and Bedrock use different syntaxes;
    # other providers ignore the marker entirely.
    system_for_agent: str | SystemMessage = system_prompt
    if settings.enable_prompt_cache:
        if settings.llm_provider == "anthropic":
            system_for_agent = SystemMessage(
                content=[
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            )
        elif settings.llm_provider == "bedrock":
            # Bedrock Converse uses a separate cachePoint block as a separator
            # rather than an inline cache_control field.
            system_for_agent = SystemMessage(
                content=[
                    {"text": system_prompt},
                    {"cachePoint": {"type": "default"}},
                ]
            )

    react_agent = create_agent(
        model=llm,
        tools=all_tools,
        state_schema=AgentState,
        system_prompt=system_for_agent,
    )

    graph = StateGraph(AgentState)
    graph.add_node("agent", react_agent)
    graph.add_node("chart", chart_node)
    from analytics_agent.agent.advanced_graph import is_complex, make_advanced_node

    graph.add_node("advanced", make_advanced_node(llm, all_tools, engine_name, mcp=is_mcp))
    graph.add_conditional_edges(
        START,
        lambda state: "advanced" if is_complex(state.get("user_question", "")) else "agent",
        {"advanced": "advanced", "agent": "agent"},
    )
    graph.add_edge("advanced", END)
    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"chart": "chart", "__end__": END},
    )
    graph.add_edge("chart", END)

    return graph.compile()
